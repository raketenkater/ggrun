//go:build linux

package main

import (
	"context"
	"errors"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/raketenkater/ggrun/pkg/advisor"
	"github.com/raketenkater/ggrun/pkg/backends"
	"github.com/raketenkater/ggrun/pkg/config"
	"github.com/raketenkater/ggrun/pkg/detect"
	"github.com/raketenkater/ggrun/pkg/placement"
	"github.com/raketenkater/ggrun/pkg/server"
)

const (
	reservedUUID = "GPU-00000000-1111-2222-3333-444444444444"
	otherUUID    = "GPU-55555555-6666-7777-8888-999999999999"
)

// reservedHost is a simulated machine with six AMD cards, up to two NVIDIA
// cards in a fake sysfs, and an nvidia-smi script that answers for them.
type reservedHost struct {
	root   string            // sysfs
	smi    string            // folder of the nvidia-smi script, first on PATH
	uuids  map[string]string // NVIDIA card address -> UUID, what nvidia-smi says
	server string            // AMD_LLAMA_SERVER: a script that knows the architectures of the test models
	model  func() *placement.ModelProfile
}

// newReservedHost builds the host with these NVIDIA cards. GGRUN_EXPERIMENTAL_AMD
// is off, RESERVED_GPUS names reservedUUID and AMD_LLAMA_SERVER an engine.
func newReservedHost(t *testing.T, uuids map[string]string) *reservedHost {
	t.Helper()
	goldenPlanUnsetenv(t, "GGRUN_EXPERIMENTAL_AMD")
	undo := detect.EnableAMD() // so that the test's end restores the switch
	undo()
	t.Cleanup(undo)
	h := &reservedHost{root: fakeMI50Sysfs(t, len(amdPlanLinks), true), smi: t.TempDir(), uuids: uuids, model: amdPlanDense27B}
	for _, address := range []string{synthNV0, synthNV1} {
		if _, ok := uuids[address]; !ok {
			if err := os.RemoveAll(filepath.Join(h.root, "sys", "bus", "pci", "devices", address)); err != nil {
				t.Fatal(err)
			}
		}
	}
	for k := range amdPlanLinks {
		newFakeCard(t, h.root, mi50Address(k), 110)
	}
	h.script(t, "vulkaninfo", "exit 1\n")
	h.nvidiaSMI(t, true)
	t.Setenv("PATH", h.smi+string(os.PathListSeparator)+os.Getenv("PATH"))

	h.server = filepath.Join(t.TempDir(), "llama-server")
	if err := os.WriteFile(h.server, []byte("#!/bin/sh\necho '--flag  help'\nexit 0\n\x00"+amdPlanDense27B().ModelArch+"\x00"+amdPlanMoENgram().ModelArch+"\x00\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("LLM_RESERVED_GPUS", reservedUUID)
	t.Setenv("LLM_AMD_LLAMA_SERVER", h.server)

	savedRoot, savedDisplays := amdgpuSysfsRoot, hostPCIDisplays
	t.Cleanup(func() { amdgpuSysfsRoot, hostPCIDisplays = savedRoot, savedDisplays })
	amdgpuSysfsRoot = h.root
	resetStartHooks(t)
	fakeAdmissionListing(t, mi50HIPListing(make([]int, len(amdPlanLinks))), nil)
	return h
}

func (h *reservedHost) script(t *testing.T, name, body string) {
	t.Helper()
	if err := os.WriteFile(filepath.Join(h.smi, name), []byte("#!/bin/sh\n"+body), 0o755); err != nil {
		t.Fatal(err)
	}
}

// nvidiaSMI writes an nvidia-smi that answers for the host's cards, or fails.
func (h *reservedHost) nvidiaSMI(t *testing.T, works bool) {
	t.Helper()
	if !works || len(h.uuids) == 0 {
		h.script(t, "nvidia-smi", "echo 'NVIDIA-SMI has failed'\nexit 9\n")
		return
	}
	var cards, links, uuids, memory strings.Builder
	i := 0
	for _, address := range []string{synthNV0, synthNV1} {
		if uuid, ok := h.uuids[address]; ok {
			bus := "0000" + strings.ToUpper(address)
			fmt.Fprintf(&cards, "echo '%d, %s, NVIDIA Test GPU 24G, 24576, 20, 24556, 570.00, 8.6, 10501'\n", i, bus)
			fmt.Fprintf(&links, "echo '3, 16, 3, 16'\n")
			fmt.Fprintf(&uuids, "echo '%s, %s'\n", bus, uuid)
			fmt.Fprintf(&memory, "echo '%s, 20, 24556'\n", bus)
			i++
		}
	}
	h.script(t, "nvidia-smi", "case \"$*\" in\n*index,pci.bus_id,name*)\n"+cards.String()+";;\n*pcie.link*)\n"+links.String()+
		";;\n*pci.bus_id,uuid*)\n"+uuids.String()+";;\n*pci.bus_id,memory*)\n"+memory.String()+";;\n*) echo 20 ;;\nesac\n")
}

// detect is detect.Detect on this host: the GPUs nvidia-smi reports, otherwise
// the AMD cards as vulkaninfo lists them, with a CPU and memory of the test's.
func (h *reservedHost) detect(t *testing.T) *detect.Capabilities {
	t.Helper()
	inventory := filepath.Join(h.root, "inventory.json")
	if err := os.WriteFile(inventory, []byte(goldenPlanInventories["gpu24"]), 0o600); err != nil {
		t.Fatal(err)
	}
	caps, err := planLaunchSilentInventory(inventory)
	if err != nil {
		t.Fatal(err)
	}
	found, err := detect.Detect()
	if err != nil {
		t.Fatal(err)
	}
	caps.GPUs, caps.GPUStateUnknown = found.GPUs, found.GPUStateUnknown
	if len(caps.GPUs) == 0 {
		caps.GPUs = vulkaninfoMI50Caps(len(amdPlanLinks)).GPUs
	}
	caps.RAM = detect.RAMInfo{TotalMB: 245760, FreeMB: 235520}
	return caps
}

// readers are the default selection's reads: the fake sysfs, and nvidia-smi.
func (h *reservedHost) readers(t *testing.T) detect.CardReaders {
	return detect.CardReaders{Inventory: sysfsDisplays(t, h.root, nil), UUIDs: detect.NVIDIAUUIDs}
}

// use points a plan's reads at this host.
func (h *reservedHost) use(t *testing.T, in *planInputs) {
	t.Helper()
	amdPlanHost(t, in, len(amdPlanLinks), nil, h.root)
	in.Detect = func() (*detect.Capabilities, error) { return h.detect(t), nil }
	in.ListUnderEnv = func(_ string, env []string) (string, error) {
		visible := 0
		for _, kv := range env {
			if cards, ok := strings.CutPrefix(kv, "ROCR_VISIBLE_DEVICES="); ok {
				visible = len(strings.Split(cards, ","))
			}
		}
		return mi50HIPListing(make([]int, visible)), nil
	}
	all := in.HostDisplays // with the cards' links
	in.Cards = detect.CardReaders{Inventory: all, UUIDs: detect.NVIDIAUUIDs}
	in.HostDisplays = func() []detect.PCIDisplay {
		if !detect.ExperimentalAMD() {
			return nil // as detect.HostPCIDisplays
		}
		return all()
	}
	hostPCIDisplays = in.HostDisplays
}

// reservedPlan is one dry run's plan on the host.
type reservedPlan struct {
	*launchPlan
	err    string   // the refusal, "" when it planned
	notes  string   // what was printed
	server string   // --server-bin as the backend resolution got it
	cards  []string // addresses of the AMD cards selected
}

func (h *reservedHost) plan(t *testing.T, change func(*launchRequest, *planInputs), args ...string) reservedPlan {
	t.Helper()
	model := h.model()
	req, err := parseLaunchArgs(append([]string{model.Path}, args...))
	if err != nil {
		t.Fatal(err)
	}
	be := goldenPlanBackend(t, "")
	in := goldenPlanInputs(t, t.Name(), model, be, nil)
	h.use(t, &in)
	in.AMDHost = oneLaunchAMDHost
	var got reservedPlan
	resolve := in.ResolveBackend
	in.ResolveBackend = func(req *launchRequest, m *placement.ModelProfile, caps *detect.Capabilities) *backendInfo {
		if req.ServerBinExplicit {
			got.server = req.ServerBin
		}
		return resolve(req, m, caps)
	}
	if change != nil {
		change(req, &in)
	}
	notes := planLaunchCollect(&in)
	undo := detect.EnableAMD() // a run is one process: the switch ends with it
	undo()
	plan, planErr := planLaunch(req, in)
	undo()
	for _, n := range *notes {
		got.notes += n.Text
	}
	if planErr != nil {
		got.err = planErr.Message
		return got
	}
	if plan.Refusal != nil {
		t.Fatalf("%v: refused: %+v", args, plan.Refusal)
	}
	got.launchPlan = plan
	if plan.Req.vendorSelection != nil {
		for _, d := range plan.Req.vendorSelection.Devices {
			got.cards = append(got.cards, d.Display.Address)
		}
	}
	return got
}

func allMI50Addresses() []string {
	var out []string
	for k := range amdPlanLinks {
		out = append(out, mi50Address(k))
	}
	return out
}

// Plain `ggrun <model>` on a machine with a reserved NVIDIA card and AMD cards.
func TestReservedGPUsDefaultCards(t *testing.T) {
	launchOrderTestEnv(t)
	one := map[string]string{synthNV0: reservedUUID}
	all := allMI50Addresses()
	for _, c := range []struct {
		name    string
		uuids   map[string]string
		prepare func(t *testing.T, h *reservedHost)
		args    []string
		cards   []string // AMD cards selected; nil is none
		gpus    string   // without an AMD selection: --gpus as planned
		notes   []string
		err     []string // parts of the refusal
	}{
		{name: "both vendors, the NVIDIA card reserved", uuids: one, cards: all,
			notes: []string{"[dry-run] using the AMD cards at " + strings.Join(all, ", ") + " with ", "(AMD_LLAMA_SERVER)", "RESERVED_GPUS keeps " + synthNV0 + " free"}},
		{name: "in another slot", uuids: map[string]string{synthNV1: reservedUUID}, cards: all,
			notes: []string{"keeps " + synthNV1 + " free"}},
		{name: "an AMD card reserved too", uuids: one, cards: all[1:],
			prepare: func(t *testing.T, _ *reservedHost) {
				t.Setenv("LLM_RESERVED_GPUS", reservedUUID+",pci:"+all[0])
			},
			notes: []string{"keeps " + synthNV0 + ", " + all[0] + " free"}},
		{name: "nvidia-smi fails", uuids: one, cards: all,
			prepare: func(t *testing.T, h *reservedHost) { h.nvidiaSMI(t, false) },
			notes:   []string{reservedUUID + " was not found", "the NVIDIA card at " + synthNV0 + " counts as reserved and is not used"}},
		{name: "another NVIDIA card", uuids: map[string]string{synthNV0: otherUUID}, cards: all,
			notes: []string{"the NVIDIA card at " + synthNV0 + " counts as reserved and is not used"}},
		{name: "the card is gone", cards: all, notes: []string{reservedUUID + " is not in this machine; going on without it", "using the AMD cards at "}},
		{name: "a second NVIDIA card is left", uuids: map[string]string{synthNV0: reservedUUID, synthNV1: otherUUID}, gpus: "1",
			notes: []string{"using GPU 1; RESERVED_GPUS keeps " + synthNV0 + " free"}},
		{name: "no card is left", uuids: one,
			prepare: func(t *testing.T, h *reservedHost) {
				for k := range amdPlanLinks {
					if err := os.RemoveAll(filepath.Join(h.root, "sys", "bus", "pci", "devices", mi50Address(k))); err != nil {
						t.Fatal(err)
					}
				}
			},
			err: []string{"RESERVED_GPUS leaves no GPU", synthNV0, "--gpus", "--cpu"}},
		{name: "engine not set", uuids: one, prepare: func(t *testing.T, _ *reservedHost) { t.Setenv("LLM_AMD_LLAMA_SERVER", "") },
			err: []string{"AMD_LLAMA_SERVER is not set", "--server-bin"}},
		{name: "engine missing", uuids: one, prepare: func(t *testing.T, h *reservedHost) { _ = os.Remove(h.server) },
			err: []string{"AMD_LLAMA_SERVER=", "no such file"}},
		{name: "engine not executable", uuids: one, prepare: func(t *testing.T, h *reservedHost) { _ = os.Chmod(h.server, 0o644) },
			err: []string{"AMD_LLAMA_SERVER=", "is not an executable file"}},
		{name: "engine is a folder", uuids: one, prepare: func(t *testing.T, h *reservedHost) { t.Setenv("LLM_AMD_LLAMA_SERVER", filepath.Dir(h.server)) },
			err: []string{"AMD_LLAMA_SERVER=", "is not an executable file"}},
		{name: "architecture unknown to the engine", uuids: one,
			prepare: func(t *testing.T, h *reservedHost) {
				if err := os.WriteFile(h.server, []byte("#!/bin/sh\nexit 0\n\x00gemma\x00\n"), 0o755); err != nil {
					t.Fatal(err)
				}
			},
			err: []string{"does not load model architecture", "--server-bin"}},
		{name: "architecture with a routed backend", uuids: one,
			prepare: func(t *testing.T, h *reservedHost) {
				if err := os.WriteFile(h.server, []byte("#!/bin/sh\nexit 0\n\x00gemma\x00\n"), 0o755); err != nil {
					t.Fatal(err)
				}
				fork := filepath.Join(t.TempDir(), "llama-server")
				if err := os.WriteFile(fork, []byte("x"), 0o755); err != nil {
					t.Fatal(err)
				}
				if err := backends.Upsert(backends.Backend{Tag: "fork-a", Path: fork, RouteArch: amdPlanDense27B().ModelArch}); err != nil {
					t.Fatal(err)
				}
				t.Cleanup(func() { _ = os.Remove(backends.ManifestPath()) })
			},
			err: []string{"does not load model architecture", "--backend fork-a"}},

		// Unset, or something typed: today's launch.
		{name: "no reservation", uuids: one, prepare: func(t *testing.T, _ *reservedHost) { t.Setenv("LLM_RESERVED_GPUS", "") }},
		{name: "--gpus 0", uuids: one, gpus: "0", args: []string{"--gpus", "0"}},
		{name: "--cpu", uuids: one, args: []string{"--cpu"}},
		{name: "--gpus pci: of an AMD card", uuids: one, cards: all[2:3], args: []string{"--gpus", "pci:" + all[2]},
			prepare: func(t *testing.T, _ *reservedHost) { selectorsOn(t) }},
		{name: "--gpus pci: without the opt-in", uuids: one, args: []string{"--gpus", "pci:" + all[2]},
			prepare: func(t *testing.T, _ *reservedHost) {
				selectorsOn(t)
				t.Setenv("GGRUN_EXPERIMENTAL_AMD", "")
			}, err: []string{"--gpus"}},
	} {
		t.Run(c.name, func(t *testing.T) {
			goldenPlanUnsetenv(t, "CUDA_VISIBLE_DEVICES", "GGML_VK_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL")
			goldenPlanStubLiveVRAM(t)
			h := newReservedHost(t, c.uuids)
			if c.prepare != nil {
				c.prepare(t, h)
			}
			if c.name == "--gpus pci: without the opt-in" {
				// Refused while parsing, as before.
				if _, err := parseLaunchArgs(append([]string{"m.gguf"}, c.args...)); err == nil || !strings.Contains(err.Error(), c.err[0]) {
					t.Fatalf("parsed: %v", err)
				}
				return
			}
			got := h.plan(t, nil, c.args...)
			t.Logf("%s%s", got.notes, got.err)
			if len(c.err) > 0 {
				if got.err == "" {
					t.Fatalf("planned on %v, %q", got.cards, got.notes)
				}
				for _, part := range c.err {
					if !strings.Contains(got.err, part) {
						t.Errorf("refusal %q does not say %q", got.err, part)
					}
				}
				return
			}
			if got.err != "" {
				t.Fatalf("refused: %s", got.err)
			}
			if !slices.Equal(got.cards, c.cards) {
				t.Errorf("selected AMD cards %v, want %v", got.cards, c.cards)
			}
			for _, part := range c.notes {
				if !strings.Contains(got.notes, part) {
					t.Errorf("printed %q, want %q in it", got.notes, part)
				}
			}
			byDefault := len(c.args) == 0 && c.cards != nil
			if want := map[bool]string{true: h.server}[byDefault]; got.server != want {
				t.Errorf("server binary %q, want %q", got.server, want)
			}
			if c.cards == nil && got.Req.GPUsFlag != c.gpus {
				t.Errorf("planned on --gpus %q, want %q", got.Req.GPUsFlag, c.gpus)
			}
			if c.notes == nil && strings.Contains(got.notes, "RESERVED_GPUS") {
				t.Errorf("printed %q", got.notes)
			}
			if os.Getenv("GGRUN_EXPERIMENTAL_AMD") != "" && byDefault {
				t.Error("the default selection wrote GGRUN_EXPERIMENTAL_AMD")
			}
		})
	}
}

// The default selection plans what typing the cards and the engine plans.
func TestReservedGPUsDefaultIsTheTypedLaunch(t *testing.T) {
	launchOrderTestEnv(t)
	goldenPlanStubLiveVRAM(t)
	h := newReservedHost(t, map[string]string{synthNV0: reservedUUID})
	// Choices for the other cards do not reach the AMD cards.
	t.Setenv("LLM_BACKEND", "ik_llama")
	t.Setenv("LLAMA_SERVER", filepath.Join(t.TempDir(), "llama-server"))
	byDefault := h.plan(t, nil)
	if byDefault.err != "" || byDefault.server != h.server {
		t.Fatalf("%s, server %q", byDefault.err, byDefault.server)
	}
	if be := selectBackendForModel(byDefault.Caps, byDefault.Req, byDefault.Model); be == nil || be.Path != h.server {
		t.Errorf("the backend resolution picked %+v", be)
	}
	selectorsOn(t)
	typed := h.plan(t, nil, "--gpus", "pci:"+strings.Join(allMI50Addresses(), ",pci:"), "--server-bin", h.server)
	if typed.err != "" {
		t.Fatal(typed.err)
	}
	if !slices.Equal(byDefault.ServerArgv, typed.ServerArgv) || !slices.Equal(byDefault.EnvUnset, typed.EnvUnset) ||
		byDefault.EnvPrefix != typed.EnvPrefix || fmt.Sprint(byDefault.Environment) != fmt.Sprint(typed.Environment) || byDefault.Req.GPUsFlag != typed.Req.GPUsFlag {
		t.Errorf("default:\n%q %s %v %q\ntyped:\n%q %s %v %q", byDefault.ServerArgv, byDefault.EnvPrefix, byDefault.Environment, byDefault.Req.GPUsFlag,
			typed.ServerArgv, typed.EnvPrefix, typed.Environment, typed.Req.GPUsFlag)
	}
	// A typed engine wins over AMD_LLAMA_SERVER, which may then be unset.
	t.Setenv("LLM_AMD_LLAMA_SERVER", "")
	if got := h.plan(t, nil, "--server-bin", "/opt/typed/llama-server"); got.err != "" || got.server != "/opt/typed/llama-server" || len(got.cards) != len(amdPlanLinks) {
		t.Errorf("--server-bin: %s, server %q, cards %v", got.err, got.server, got.cards)
	}
	if got := h.plan(t, nil, "--backend", "fork-a"); got.err != "" || got.server != "" || len(got.cards) != len(amdPlanLinks) || !strings.Contains(got.notes, "backend fork-a (--backend)") {
		t.Errorf("--backend: %s, server %q, cards %v, %q", got.err, got.server, got.cards, got.notes)
	}
	if got := h.plan(t, nil, "--backend", "auto"); !strings.Contains(got.err, "AMD_LLAMA_SERVER is not set") {
		t.Errorf("--backend auto names no backend: %q", got.err)
	}
}

// vulkanCards is a Vulkan loader over cards of a reservedHost: raw device k is
// the card at addresses[k], "" a CPU renderer.
type vulkanCards struct {
	fakeVulkanLoader
	addresses []string
	noInfo    bool // vulkaninfo does not run
}

func newVulkanCards(h *reservedHost, addresses ...string) *vulkanCards {
	l := &vulkanCards{fakeVulkanLoader: fakeVulkanLoader{driverLines: true}, addresses: addresses}
	for _, address := range addresses {
		switch uuid, nvidia := h.uuids[address]; {
		case address == "":
			l.devices = append(l.devices, vkCPU)
		case nvidia:
			l.devices = append(l.devices, fakeVulkanDevice{name: "NVIDIA Test GPU 24G", driver: "NVIDIA", totalMB: 24576, uuid: strings.TrimPrefix(uuid, "GPU-")})
		default:
			l.devices = append(l.devices, fakeVulkanDevice{name: mi50VulkanName, driver: "radv", totalMB: 32752, uuid: "00000000-" + address[5:7] + "00-0000-0000-000000000000"})
		}
	}
	return l
}

// summary is vulkaninfo --summary.
func (l *vulkanCards) summary() (string, error) {
	if l.noInfo {
		return "", errors.New("vulkaninfo: not found")
	}
	var b strings.Builder
	b.WriteString("Devices:\n========\n")
	for i, d := range l.devices {
		vendor, driver := "0x1002", "DRIVER_ID_MESA_RADV"
		if d.cpu {
			vendor, driver = "0x10005", "DRIVER_ID_MESA_LLVMPIPE"
		} else if strings.HasPrefix(d.name, "NVIDIA") {
			vendor, driver = "0x10de", "DRIVER_ID_NVIDIA_PROPRIETARY"
		}
		fmt.Fprintf(&b, "GPU%d:\n\tvendorID = %s\n\tdeviceName = %s\n\tdriverID = %s\n\tdeviceUUID = %s\n", i, vendor, d.name, driver, d.uuid)
	}
	return b.String(), nil
}

// opened are the cards a Vulkan build opens under a GGML_VK_VISIBLE_DEVICES
// assignment ("" for none).
func (l *vulkanCards) opened(t *testing.T, assignment string) []string {
	t.Helper()
	raw := l.defaultIndices()
	if value, ok := strings.CutPrefix(assignment, vulkanVisibleDevicesKey+"="); ok {
		var err error
		if raw, err = parseGPUIndices(value); err != nil {
			t.Fatal(err)
		}
	}
	var out []string
	for _, i := range raw {
		out = append(out, l.addresses[i])
	}
	slices.Sort(out)
	return out
}

// A Vulkan build numbers cards in its loader's order and opens every vendor's.
// When RESERVED_GPUS chose the cards of a launch it must open those cards and
// no other, or not start.
func TestReservedGPUsAreNotOpenedThroughVulkan(t *testing.T) {
	launchOrderTestEnv(t)
	amd := allMI50Addresses()
	both := map[string]string{synthNV0: reservedUUID, synthNV1: otherUUID}
	one := map[string]string{synthNV0: reservedUUID}
	amdSwapped := append([]string{"", synthNV0, amd[1], amd[0]}, amd[2:]...)
	noInfo := func(_ *testing.T, l *vulkanCards, _ *planInputs) { l.noInfo = true }
	// otherModel makes the reserved NVIDIA card another model.
	otherModel := func(_ *testing.T, l *vulkanCards, in *planInputs) {
		l.noInfo = true
		l.devices[slices.Index(l.addresses, synthNV0)].name = "NVIDIA Test GPU 12G"
		detected := in.Detect
		in.Detect = func() (*detect.Capabilities, error) {
			caps, err := detected()
			caps.GPUs[0].Name = "NVIDIA Test GPU 12G"
			return caps, err
		}
	}
	inventory := func(edit func(*detect.PCIDisplay)) func(*testing.T, *vulkanCards, *planInputs) {
		return func(_ *testing.T, l *vulkanCards, in *planInputs) {
			l.noInfo = true
			all, display := in.Cards.Inventory, in.HostDisplays
			change := func(inv []detect.PCIDisplay) []detect.PCIDisplay {
				inv = slices.Clone(inv)
				for i := range inv {
					edit(&inv[i])
				}
				return inv
			}
			in.Cards.Inventory = func() []detect.PCIDisplay { return change(all()) }
			in.HostDisplays = func() []detect.PCIDisplay { return change(display()) }
		}
	}
	for _, c := range []struct {
		name     string
		uuids    map[string]string
		reserved string
		loader   []string
		change   func(*testing.T, *vulkanCards, *planInputs)
		dialect  string // "llama" is a build whose path does not say Vulkan; "" is "vulkan"
		alsoHas  string // rows of another GPU backend in the build's listing
		args     []string
		opens    []string
		err      []string
	}{
		{name: "identical NVIDIA cards", uuids: both, reserved: reservedUUID, loader: []string{synthNV1, synthNV0, amd[0]}, opens: []string{synthNV1}},
		{name: "a CPU renderer first", uuids: both, reserved: reservedUUID, loader: []string{"", synthNV1, synthNV0}, opens: []string{synthNV1}},
		{name: "the other one reserved", uuids: both, reserved: otherUUID, loader: []string{synthNV1, synthNV0}, opens: []string{synthNV0}},
		{name: "a build whose path does not say Vulkan", uuids: both, reserved: reservedUUID, loader: []string{synthNV1, synthNV0}, dialect: "llama", opens: []string{synthNV1}},
		{name: "identical NVIDIA cards, no address", uuids: both, reserved: reservedUUID, loader: []string{synthNV0, synthNV1}, change: noInfo,
			err: []string{"RESERVED_GPUS keeps " + synthNV0 + " free", "vulkaninfo", "CUDA build", "--gpus"}},
		{name: "a CUDA build with Vulkan", uuids: both, reserved: reservedUUID, loader: []string{synthNV0, synthNV1}, dialect: "llama",
			alsoHas: "  CUDA0: NVIDIA Test GPU 24G (24576 MiB, 24000 MiB free)\n", err: []string{"through Vulkan as well", "CUDA build", "--gpus"}},
		{name: "another NVIDIA model reserved, no address", uuids: both, reserved: reservedUUID, loader: []string{"", synthNV1, synthNV0}, change: otherModel, opens: []string{synthNV1}},
		{name: "an AMD card reserved, NVIDIA left", uuids: one, reserved: "pci:" + amd[0], loader: []string{"", amd[0], synthNV0}, opens: []string{synthNV0}},
		{name: "an AMD card reserved, NVIDIA left, no address", uuids: one, reserved: "pci:" + amd[0], loader: []string{"", amd[0], synthNV0}, change: noInfo, opens: []string{synthNV0}},
		{name: "a reserved card only the inventory knows, no address", uuids: map[string]string{synthNV1: otherUUID}, reserved: "pci:0000:0d:00.0", loader: []string{synthNV1},
			change: func(_ *testing.T, l *vulkanCards, in *planInputs) {
				l.noInfo = true
				all := in.Cards.Inventory
				in.Cards.Inventory = func() []detect.PCIDisplay {
					return append(slices.Clone(all()), detect.PCIDisplay{Address: "0000:0d:00.0", Vendor: "nvidia", Driver: "nvidia"})
				}
			}, err: []string{"RESERVED_GPUS keeps 0000:0d:00.0 free"}},
		{name: "the same passed through to a virtual machine", uuids: map[string]string{synthNV1: otherUUID}, reserved: "pci:0000:0d:00.0", loader: []string{synthNV1},
			change: func(_ *testing.T, l *vulkanCards, in *planInputs) {
				l.noInfo = true
				all := in.Cards.Inventory
				in.Cards.Inventory = func() []detect.PCIDisplay {
					return append(slices.Clone(all()), detect.PCIDisplay{Address: "0000:0d:00.0", Vendor: "nvidia", Driver: "vfio-pci"})
				}
			}, opens: []string{synthNV1}},

		{name: "an identical AMD card reserved", uuids: one, reserved: reservedUUID + ",pci:" + amd[0], loader: amdSwapped, opens: amd[1:]},
		{name: "an identical AMD card reserved, no address", uuids: one, reserved: reservedUUID + ",pci:" + amd[0], loader: amdSwapped, change: noInfo,
			err: []string{"cannot tell them from a card RESERVED_GPUS keeps free", "vulkaninfo", "HIP (ROCm) build", "--gpus"}},
		{name: "an identical AMD card reserved whose memory is unknown", uuids: one, reserved: reservedUUID + ",pci:" + amd[0], loader: amdSwapped,
			change: inventory(func(d *detect.PCIDisplay) {
				if d.Address == amd[0] {
					d.VRAMTotalMB, d.DeviceID = 0, "0x7550"
				}
			}), err: []string{"cannot tell them from a card RESERVED_GPUS keeps free"}},
		{name: "another AMD model reserved, no address", uuids: one, reserved: reservedUUID + ",pci:" + amd[0], loader: append([]string{"", amd[0]}, amd[1:]...),
			change: func(t *testing.T, l *vulkanCards, in *planInputs) {
				inventory(func(d *detect.PCIDisplay) {
					if d.Address == amd[0] {
						d.VRAMTotalMB, d.DeviceID = 16368, "0x7550"
					}
				})(t, l, in)
				l.devices[1].name, l.devices[1].totalMB = "AMD Test GPU 16G (RADV TEST)", 16368
			}, opens: amd[1:]},
		{name: "every AMD card selected, no address", uuids: one, reserved: reservedUUID, loader: amdSwapped, change: noInfo, opens: amd},

		// A typed selection keeps the name match and asks for no address.
		{name: "typed", uuids: both, reserved: reservedUUID, loader: []string{synthNV1, synthNV0}, args: []string{"--gpus", "1"}, opens: []string{synthNV0},
			change: func(t *testing.T, _ *vulkanCards, in *planInputs) {
				in.VulkanPCI.VulkanInfo = func() (string, error) { t.Error("ran vulkaninfo"); return "", nil }
			}},
	} {
		t.Run(c.name, func(t *testing.T) {
			goldenPlanUnsetenv(t, "CUDA_VISIBLE_DEVICES", "GGML_VK_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL")
			goldenPlanStubLiveVRAM(t)
			keepHIPLaunch(t)
			h := newReservedHost(t, c.uuids)
			t.Setenv("LLM_RESERVED_GPUS", c.reserved)
			loader := newVulkanCards(h, c.loader...)
			var hidden []string // what the build's own listing was told to hide
			got := h.plan(t, func(_ *launchRequest, in *planInputs) {
				in.VulkanPCI = vulkanPCIListers{VulkanInfo: loader.summary, NvidiaUUIDs: detect.NVIDIAUUIDs,
					ListVulkanUnder: func(_, visible string) (string, error) { return loader.output(visible, true), nil }}
				in.ListVulkan = func(string) ([]listedDevice, error) { return loader.defaultListing(), nil }
				in.ListVulkanUnder = in.VulkanPCI.ListVulkanUnder
				in.ListUnderEnv = func(_ string, env []string) (string, error) {
					hidden = env
					return loader.output("", false) + c.alsoHas, nil
				}
				resolve := in.ResolveBackend
				in.ResolveBackend = func(req *launchRequest, m *placement.ModelProfile, caps *detect.Capabilities) *backendInfo {
					be := *resolve(req, m, caps)
					be.Dialect = c.dialect
					if be.Dialect == "" {
						be.Dialect = "vulkan"
					}
					// The launch's name match, if it ran, would list this.
					be.Path = filepath.Join(h.smi, "llama-server")
					h.script(t, "llama-server", "cat <<'END'\n"+loader.output("", false)+"END\n")
					return &be
				}
				if c.change != nil {
					c.change(t, loader, in)
				}
			}, c.args...)
			if len(c.err) > 0 {
				if got.err == "" {
					t.Fatalf("planned %q, opens %v; %s", got.EnvPrefix, loader.opened(t, got.EnvPrefix), got.notes)
				}
				for _, part := range c.err {
					if !strings.Contains(got.err, part) {
						t.Errorf("refusal %q does not say %q", got.err, part)
					}
				}
				return
			}
			if got.err != "" {
				t.Fatalf("refused: %s", got.err)
			}
			want := slices.Sorted(slices.Values(c.opens))
			if opened := loader.opened(t, got.EnvPrefix); !slices.Equal(opened, want) {
				t.Errorf("the dry run's %q opens %v, want %v", got.EnvPrefix, opened, want)
			}
			if c.dialect == "llama" && !slices.Contains(hidden, "CUDA_VISIBLE_DEVICES="+got.Req.GPUsFlag) {
				t.Error("the build was listed with the reserved card visible to CUDA")
			}
			// The launch's steps before a start, as in prepareLaunchDevices.
			applyGPUVisibility(got.Req, backendDialect(got.Backend))
			if len(c.args) == 0 {
				if !applyVulkanPCIOrder(got.Req, got.Backend, got.Caps, vulkanPCIListers{}) {
					applyVulkanDeviceOrder(got.Req, got.Backend, got.Caps)
				}
				if exported := vulkanVisibleDevicesKey + "=" + os.Getenv(vulkanVisibleDevicesKey); exported != got.EnvPrefix {
					t.Errorf("the launch exports %q, the dry run shows %q", exported, got.EnvPrefix)
				}
			}
		})
	}
}

// A HIP build that also has Vulkan opens the reserved cards beside its own.
func TestReservedGPUsRefuseAHIPBuildWithVulkan(t *testing.T) {
	launchOrderTestEnv(t)
	goldenPlanStubLiveVRAM(t)
	h := newReservedHost(t, map[string]string{synthNV0: reservedUUID})
	listing := func(_ *launchRequest, in *planInputs) {
		in.ListUnderEnv = func(string, []string) (string, error) {
			return mi50HIPListing(make([]int, len(amdPlanLinks))) + "  Vulkan0: NVIDIA Test GPU 24G (24576 MiB, 24000 MiB free)\n", nil
		}
	}
	if got := h.plan(t, listing); !strings.Contains(got.err, "through Vulkan as well") || !strings.Contains(got.err, "--gpus") {
		t.Errorf("default: %q", got.err)
	}
	selectorsOn(t)
	if got := h.plan(t, listing, "--gpus", "pci:"+strings.Join(allMI50Addresses(), ",pci:"), "--server-bin", h.server); got.err != "" {
		t.Errorf("typed: %q", got.err)
	}
}

// keys are what a launch on this host files its records under, and its plan.
// change is plan's.
func (h *reservedHost) keys(t *testing.T, change func(*launchRequest, *planInputs), args ...string) (map[string]string, reservedPlan) {
	t.Helper()
	keepHIPLaunch(t)
	goldenPlanUnsetenv(t, "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL")
	var prefix string
	got := h.plan(t, func(req *launchRequest, in *planInputs) {
		cfg, err := config.Load()
		if err != nil {
			t.Fatal(err)
		}
		req.ProfilePolicyIdentity = requestedLaunchPolicyIdentity(req, h.model()) // as cmdLaunch does
		in.AMDHost = nil
		if change != nil {
			change(req, in)
		}
		*in = launchOrderInputs(t, t.Name(), *in, req, cfg, &prefix)
	}, args...)
	if got.err != "" {
		t.Fatalf("%v: %s", args, got.err)
	}
	if len(got.cards) > 0 {
		defer detect.EnableAMD()() // stays on in a launch; h.plan switched it off
	}
	runtimeCaps, _ := runtimeGPUCapabilities(got.Caps, got.Req)
	verified := verifiedConfigScopeKey(got.Req, got.Model, got.Backend, got.Caps)
	return map[string]string{
		"policy identity": got.Req.ProfilePolicyIdentity,
		"profile scope":   launchProfileScope(got.Req, got.Model, got.Backend, runtimeCaps),
		"verified config": verified,
		"verified record": placement.VerifiedScopeKeyFor(verified, got.Strategy),
		"evidence":        scopedProbeBackendTagForStrategy(got.Req, got.Model, got.Backend, got.Strategy),
		"calibration":     calibrationScopeKey(got.Req, got.Model, got.Backend, got.Caps, got.Strategy),
		"log":             claudeLaunchLogScope(got.Req, got.Model, got.Backend, got.ServerArgv),
		"argv":            strings.Join(got.ServerArgv, " "),
		// The parts of the measured buffers' file name (probeCachePath).
		"measured buffers": fmt.Sprint(got.Strategy.ContextSize, got.Strategy.UBatchSize, got.Strategy.KVQuality, got.Strategy.KVPlacement, got.Strategy.Parallel, got.Backend.Tag, runtimeCaps.GPUs),
		"visible devices":  prefix,
	}, got
}

// compareKeys wants the default launch's keys to be the typed launch's.
func compareKeys(t *testing.T, name string, byDefault, typed map[string]string) {
	t.Helper()
	for key, want := range typed {
		if want == "" || byDefault[key] != want {
			t.Errorf("%s, %s:\n%s\ntyped:\n%s", name, key, byDefault[key], want)
		}
	}
}

// What a launch saves is found by the same launch again, however its cards were
// chosen: every key of the default selection is the typed launch's.
func TestReservedGPUsDefaultHasTheTypedLaunchsKeys(t *testing.T) {
	launchOrderTestEnv(t)
	goldenPlanStubLiveVRAM(t)
	h := newReservedHost(t, map[string]string{synthNV0: reservedUUID})
	byDefault, _ := h.keys(t, nil)
	t.Run("AMD", func(t *testing.T) {
		selectorsOn(t)
		typed, _ := h.keys(t, nil, "--gpus", "pci:"+strings.Join(allMI50Addresses(), ",pci:"), "--server-bin", h.server)
		compareKeys(t, "AMD cards", byDefault, typed)
	})
	h = newReservedHost(t, map[string]string{synthNV0: reservedUUID, synthNV1: otherUUID})
	byDefault, _ = h.keys(t, nil)
	typed, _ := h.keys(t, nil, "--gpus", "1")
	compareKeys(t, "NVIDIA cards", byDefault, typed)
	t.Setenv("LLM_RESERVED_GPUS", "")
	every, _ := h.keys(t, nil)
	if typed, _ = h.keys(t, nil, "--gpus", "1"); every["policy identity"] == typed["policy identity"] {
		t.Error("without a reservation the identity names cards")
	}
}

// The card-subset planner chooses among all the cards a reservation leaves and
// no other. Its --device names are the visible cards', and its records are the
// typed launch's.
func TestReservedGPUsWithTheCardSubsetPlanner(t *testing.T) {
	launchOrderTestEnv(t)
	goldenPlanStubLiveVRAM(t)
	amd := allMI50Addresses()
	kept, left := amd[0], amd[1:] // links x8, x4, x4, x16, x1
	saved := amdPlanLayoutResult("layer", []int{16, 8, 4, 4}, []float64{12.5, 12, 12, 12.5}, 400, 25)
	for _, c := range []struct {
		name    string
		vulkan  bool
		off     bool // GGRUN_PLANNER=general
		results []placement.LayoutResult
		device  string
		cards   []string
	}{
		{name: "HIP", device: "ROCm0,ROCm1,ROCm3", cards: []string{left[0], left[1], left[3]}},
		{name: "HIP, saved result", results: []placement.LayoutResult{saved}, device: "ROCm3,ROCm0,ROCm1,ROCm2", cards: []string{left[3], left[0], left[1], left[2]}},
		{name: "HIP, switch off", off: true},
		{name: "Vulkan", vulkan: true, device: "Vulkan0,Vulkan1,Vulkan3", cards: []string{left[0], left[1], left[3]}},
		{name: "Vulkan, switch off", vulkan: true, off: true},
	} {
		t.Run(c.name, func(t *testing.T) {
			h := newReservedHost(t, map[string]string{synthNV0: reservedUUID})
			h.model = amdPlanMoENgram
			t.Setenv("LLM_RESERVED_GPUS", reservedUUID+",pci:"+kept)
			cache := t.TempDir()
			t.Setenv("LLM_CACHE_DIR", cache)
			for _, result := range c.results {
				saveLayoutResult(t, cache, result)
			}
			if c.off {
				t.Setenv("GGRUN_PLANNER", "general")
			}
			// The loader's order is not the slots' order.
			loader := newVulkanCards(h, "", amd[5], synthNV0, amd[1], amd[0], amd[2], amd[4], amd[3])
			listing := func(_ *launchRequest, in *planInputs) {
				if c.vulkan {
					in.VulkanPCI = vulkanPCIListers{VulkanInfo: loader.summary, NvidiaUUIDs: detect.NVIDIAUUIDs,
						ListVulkanUnder: func(_, visible string) (string, error) { return loader.output(visible, true), nil }}
					in.ListVulkan = func(string) ([]listedDevice, error) { return loader.defaultListing(), nil }
					in.ListVulkanUnder = in.VulkanPCI.ListVulkanUnder
					in.ListUnderEnv = func(string, []string) (string, error) { return loader.output("", false), nil }
				}
			}
			byDefault, got := h.keys(t, listing)
			var offered []string
			for _, g := range ownCards(got.Req, got.Caps).GPUs {
				offered = append(offered, g.PCIBusID)
			}
			if !slices.Equal(got.cards, left) || !slices.Equal(offered, left) {
				t.Fatalf("selected %v, the planner got %v, want %v", got.cards, offered, left)
			}
			if device := argValue(got.ServerArgv, "--device"); device != c.device {
				t.Errorf("--device %q, want %q", device, c.device)
			}
			if on := strings.Contains(got.Strategy.LayoutNote, fmt.Sprintf("of %d cards", len(left))); on == c.off {
				t.Errorf("layout note %q", got.Strategy.LayoutNote)
			}
			// The cards the backend shows, in its numbering.
			_, value, _ := strings.Cut(byDefault["visible devices"], "=")
			value, _, _ = strings.Cut(value, " (unset ")
			var visible []string
			for _, id := range strings.Split(value, ",") {
				if raw, err := strconv.Atoi(id); c.vulkan && err == nil {
					visible = append(visible, loader.addresses[raw])
				}
				for _, d := range got.Req.vendorSelection.Devices {
					if rocm, ok := rocmDeviceID(d.Display.KFDUniqueID); !c.vulkan && ok && rocm == id {
						visible = append(visible, d.Display.Address)
					}
				}
			}
			if !slices.Equal(visible, left) {
				t.Fatalf("%s shows %v, want %v", byDefault["visible devices"], visible, left)
			}
			var used []string
			for i, dev := range got.Strategy.Devices {
				number := strings.TrimLeft(strings.Split(c.device, ",")[i], "ROCmVulkan")
				k, err := strconv.Atoi(number)
				if err != nil || visible[k] != offered[dev] {
					t.Errorf("device %d is planned for %s, --device names %s", i, offered[dev], visible[k])
				}
				used = append(used, visible[k])
			}
			if !slices.Equal(used, c.cards) {
				t.Errorf("the plan uses %v, want %v", used, c.cards)
			}
			selectorsOn(t)
			typed, _ := h.keys(t, listing, "--gpus", "pci:"+strings.Join(left, ",pci:"), "--server-bin", h.server)
			if c.vulkan {
				// A typed selection is matched by order, so it can show other
				// cards when the loader's order differs; the plan is the same.
				delete(typed, "visible devices")
			}
			compareKeys(t, c.name, byDefault, typed)
		})
	}
}

// Without the key, and with typed cards, nothing is read and nothing changes.
func TestReservedGPUsLeavesOtherLaunchesAlone(t *testing.T) {
	launchOrderTestEnv(t)
	goldenPlanStubLiveVRAM(t)
	h := newReservedHost(t, map[string]string{synthNV0: reservedUUID})
	reads := func(_ *launchRequest, in *planInputs) {
		in.Cards = detect.CardReaders{
			Inventory: func() []detect.PCIDisplay { t.Error("read the PCI inventory"); return nil },
			UUIDs:     func() (map[string]string, error) { t.Error("read the UUIDs"); return nil, nil },
		}
	}
	for _, args := range [][]string{{"--gpus", "0"}, {"--cpu"}, nil} {
		t.Setenv("LLM_RESERVED_GPUS", "")
		t.Setenv("LLM_AMD_LLAMA_SERVER", "")
		want := h.plan(t, func(_ *launchRequest, in *planInputs) { in.Cards = detect.CardReaders{} }, args...)
		if args != nil {
			t.Setenv("LLM_RESERVED_GPUS", reservedUUID)
			t.Setenv("LLM_AMD_LLAMA_SERVER", h.server)
		}
		got := h.plan(t, reads, args...)
		if want.err != "" || got.err != "" {
			t.Fatalf("%v: %q, %q", args, want.err, got.err)
		}
		if !slices.Equal(got.ServerArgv, want.ServerArgv) || fmt.Sprint(got.Environment) != fmt.Sprint(want.Environment) || got.notes != want.notes || got.server != "" {
			t.Errorf("%v:\n%q\n%q\nwant\n%q\n%q", args, got.ServerArgv, got.notes, want.ServerArgv, want.notes)
		}
	}
}

// While nvidia-smi reports nothing a number could name an AMD card.
func TestNumericGPUsNeedNvidiaSMI(t *testing.T) {
	launchOrderTestEnv(t)
	goldenPlanStubLiveVRAM(t)
	h := newReservedHost(t, map[string]string{synthNV0: reservedUUID})
	h.nvidiaSMI(t, false)
	for _, reserved := range []string{reservedUUID, ""} {
		t.Setenv("LLM_RESERVED_GPUS", reserved)
		for _, driver := range []string{"nvidia", "nouveau", ""} {
			got := h.plan(t, func(_ *launchRequest, in *planInputs) {
				all := in.Cards.Inventory
				in.Cards.Inventory = func() []detect.PCIDisplay {
					inv := slices.Clone(all())
					for i := range inv {
						if inv[i].Vendor == "nvidia" {
							inv[i].Driver = driver
						}
					}
					return inv
				}
			}, "--gpus", "0")
			refused := strings.Contains(got.err, "--gpus 0: the numbers are nvidia-smi's") && strings.Contains(got.err, synthNV0+" ("+driverOrNone(driver)+")")
			if want := reserved != "" || driver == "nvidia"; refused != want || (!want && got.err != "") {
				t.Errorf("RESERVED_GPUS=%q, driver %q: %q, want a refusal %v", reserved, driver, got.err, want)
			}
		}
	}
	vulkan := vulkaninfoMI50Caps(2)
	for _, c := range []struct {
		name    string
		gpus    string
		caps    *detect.Capabilities
		card    detect.PCIDisplay
		refused bool
	}{
		{"an NVIDIA card nvidia-smi does not report", "0,1", vulkan, detect.PCIDisplay{Address: synthNV0, Vendor: "nvidia", Driver: "nvidia"}, true},
		{"passed through to a virtual machine", "0", vulkan, detect.PCIDisplay{Address: synthNV0, Vendor: "nvidia", Driver: "vfio-pci"}, false},
		{"no NVIDIA card", "0", vulkan, detect.PCIDisplay{Address: mi50Address(0), Vendor: "amd", Driver: "amdgpu"}, false},
		{"nvidia-smi works", "0", synthTwoNVIDIA(), detect.PCIDisplay{Address: synthNV0, Vendor: "nvidia", Driver: "nvidia"}, false},
		{"nothing typed", "", vulkan, detect.PCIDisplay{Address: synthNV0, Vendor: "nvidia", Driver: "nvidia"}, false},
		{"an address typed", "pci:" + synthNV0, vulkan, detect.PCIDisplay{Address: synthNV0, Vendor: "nvidia", Driver: "nvidia"}, false},
	} {
		if err := gpuIndexError(c.gpus, "", c.caps, func() []detect.PCIDisplay { return []detect.PCIDisplay{c.card} }); (err != nil) != c.refused {
			t.Errorf("%s: %v", c.name, err)
		}
	}
}

// The launch of the default selection cannot start a backend without the
// temperature stop: the stop is installed while it plans, and a card that
// cannot be watched or is too hot ends the launch there.
func TestReservedGPUsDefaultNeedsTheTemperatureStop(t *testing.T) {
	launchOrderTestEnv(t)
	goldenPlanStubLiveVRAM(t)
	h := newReservedHost(t, map[string]string{synthNV0: reservedUUID})
	port := fmt.Sprint(oneLaunchFreePort(t))
	launch := func() reservedPlan {
		server.PreStartCheck, server.StartGuard = nil, nil
		return h.plan(t, func(req *launchRequest, in *planInputs) {
			in.Policy, in.AMDHost = planPolicy{Launch: true}, nil
			cfg, err := config.Load()
			if err != nil {
				t.Fatal(err)
			}
			in.Prepare = func(model *placement.ModelProfile, be *backendInfo, caps *detect.Capabilities) error {
				return prepareLaunchDevices(req, cfg, oneLaunchAMDHost(cfg), model, be, caps)
			}
		}, "--port", port)
	}
	if got := launch(); got.err != "" || server.StartGuard == nil || server.PreStartCheck == nil {
		t.Fatalf("%q, guard %v, check %v", got.err, server.StartGuard != nil, server.PreStartCheck != nil)
	}
	last := fakeCard{h.root, mi50Address(len(amdPlanLinks) - 1)}
	last.set(t, "temp2_input", 110000)
	if err := server.PreStartCheck(); err == nil {
		t.Error("a start with a hot card is allowed")
	}
	if got := launch(); !strings.Contains(got.err, "junction 110 C >= stop 100 C") || server.StartGuard != nil {
		t.Errorf("a hot card: %q", got.err)
	}
	last.set(t, "temp2_input", 45000)
	if err := os.Remove(filepath.Join(last.hwmon(), "temp2_crit")); err != nil {
		t.Fatal(err)
	}
	if got := launch(); !strings.Contains(got.err, "temp2_crit unreadable") || server.StartGuard != nil {
		t.Errorf("a card without a critical temperature: %q", got.err)
	}
	if got := h.plan(t, nil); !strings.Contains(got.err, "temp2_crit unreadable") {
		t.Errorf("dry run: %q", got.err)
	}
}

// Every command that reads the detected cards asks for the reservation, or is
// listed here with the reason why it need not.
func TestEveryDetectingCommandKnowsReservedGPUs(t *testing.T) {
	exempt := map[string]string{
		"dryRunPlanInputs":     "planLaunch selects the default cards",
		"cmdDaemon":            "computeServerArgs refuses before anything starts",
		"cmdBackendVerify":     "loads no layer on a GPU and hides the devices",
		"currentSupportStatus": "its helper runs on the CPU",
	}
	files, err := parser.ParseDir(token.NewFileSet(), ".", func(f os.FileInfo) bool { return !strings.HasSuffix(f.Name(), "_test.go") }, 0)
	if err != nil {
		t.Fatal(err)
	}
	seen := map[string]bool{}
	for _, file := range files["main"].Files {
		for _, decl := range file.Decls {
			fn, ok := decl.(*ast.FuncDecl)
			if !ok || fn.Body == nil {
				continue
			}
			detects, asks := false, false
			ast.Inspect(fn.Body, func(n ast.Node) bool {
				switch n := n.(type) {
				case *ast.SelectorExpr:
					if pkg, ok := n.X.(*ast.Ident); ok && pkg.Name == "detect" && n.Sel.Name == "Detect" {
						detects = true
					}
				case *ast.Ident:
					asks = asks || n.Name == "reservedGPUsUnsupported" || n.Name == "freeGPUsView" || n.Name == "launchGPUs"
				}
				return true
			})
			name := fn.Name.Name
			seen[name] = detects
			if _, listed := exempt[name]; detects && asks == listed {
				t.Errorf("%s reads the detected cards: asks for the reservation %v, listed as exempt %v", name, asks, listed)
			}
		}
	}
	for name := range exempt {
		if !seen[name] {
			t.Errorf("%s no longer reads the detected cards: take it off the list", name)
		}
	}
}

func TestReservedGPUsInOtherCommands(t *testing.T) {
	launchOrderTestEnv(t)
	h := newReservedHost(t, map[string]string{synthNV0: reservedUUID})
	caps, read := h.detect(t), h.readers(t)
	cfg := loadConfigOrExit()
	for _, c := range []struct {
		name string
		req  launchRequest
		want string
	}{
		{"nothing typed", launchRequest{}, "memory-probe does not support RESERVED_GPUS (it keeps " + synthNV0 + " free); name its cards with --gpus, or use --cpu"},
		{"--gpus 0", launchRequest{GPUsFlag: "0"}, ""},
		{"--cpu", launchRequest{CPUMode: true}, ""},
	} {
		err := reservedGPUsUnsupported("memory-probe", "", cfg, &c.req, caps, read)
		if (err == nil) != (c.want == "") || (err != nil && err.Error() != c.want) {
			t.Errorf("%s: %v", c.name, err)
		}
	}
	if err := reservedGPUsUnsupported("the daemon", "use ggrun launch", cfg, &launchRequest{}, caps, read); err == nil || !strings.HasSuffix(err.Error(), "; use ggrun launch") {
		t.Errorf("daemon: %v", err)
	}

	var view *detect.Capabilities
	var err error
	out := captureStderr(t, func() { view, err = freeGPUsView("recommend", cfg, "", false, caps, read) })
	if err != nil || view.AMDDefault == nil || view.AMDDefault.Server != h.server || len(view.GPUs) != len(amdPlanLinks) || view.GPUs[0].PCIBusID != mi50Address(0) {
		t.Errorf("sizing view %+v, %v", view, err)
	}
	if !strings.Contains(out, "[recommend] cards of a launch without --gpus: ") || !strings.Contains(out, "RESERVED_GPUS keeps "+synthNV0+" free") {
		t.Errorf("printed %q", out)
	}
	if paths := installedBackendPaths(view); !slices.Equal(paths, []string{h.server}) {
		t.Errorf("backends judged for such a launch: %v", paths)
	}
	for name, unchanged := range map[string]func() (*detect.Capabilities, error){
		"--gpus 0": func() (*detect.Capabilities, error) { return freeGPUsView("recommend", cfg, "0", false, caps, read) },
		"--cpu":    func() (*detect.Capabilities, error) { return freeGPUsView("recommend", cfg, "", true, caps, read) },
		"unset": func() (*detect.Capabilities, error) {
			return freeGPUsView("recommend", config.Defaults(), "", false, caps, detect.CardReaders{})
		},
	} {
		out := captureStderr(t, func() { view, err = unchanged() })
		if err != nil || view != caps || out != "" {
			t.Errorf("%s: changed the cards (%v), printed %q", name, err, out)
		}
	}
}

// A separate reviewer model is off beside the default selection, unless it was
// typed by name: then the selection refuses it. A saved one stands for every
// launch, so it steps back here with the line.
func TestReservedGPUsClaudeReviewer(t *testing.T) {
	launchOrderTestEnv(t)
	h := newReservedHost(t, map[string]string{synthNV0: reservedUUID})
	cfg := loadConfigOrExit()
	saved := config.Defaults()
	if err := saved.SetOption("CLAUDE_REVIEWER", "qwen", "config"); err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		name     string
		req      launchRequest
		disabled bool
		note     bool
	}{
		{"no Claude Code", launchRequest{}, false, false},
		{"automatic reviewer", launchRequest{ClaudeCode: true}, true, true},
		{"already off", launchRequest{ClaudeCode: true, ClaudeReviewerDisabled: true}, true, false},
		{"named reviewer", launchRequest{ClaudeCode: true, ClaudeReviewerOverride: "reviewer.gguf"}, false, false},
		{"reviewer from the config", launchRequest{ClaudeCode: true, ClaudeReviewerOverride: "qwen", config: saved}, true, true},
	} {
		_, notes, err := selectDefaultGPUs(&c.req, cfg, h.detect(t), h.readers(t))
		if err != nil || c.req.ClaudeReviewerDisabled != c.disabled || strings.Contains(strings.Join(notes, "\n"), "reviewer off") != c.note {
			t.Errorf("%s: disabled %v, notes %q, %v", c.name, c.req.ClaudeReviewerDisabled, notes, err)
		}
	}
}

// otherCardSMI writes an nvidia-smi that reports the memory use of each card
// from the returned folder, and puts it first on PATH.
func otherCardSMI(t *testing.T) (use func(card, usedMB int)) {
	t.Helper()
	dir := t.TempDir()
	script := "#!/bin/sh\nfor a; do card=$a; done\ncat '" + dir + "'/used.$card\n"
	if err := os.WriteFile(filepath.Join(dir, "nvidia-smi"), []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", dir+string(os.PathListSeparator)+os.Getenv("PATH"))
	return func(card, usedMB int) {
		if err := os.WriteFile(filepath.Join(dir, fmt.Sprintf("used.%d", card)), []byte(fmt.Sprintln(usedMB)), 0o644); err != nil {
			t.Fatal(err)
		}
	}
}

// nvidia-smi knows no AMD card, and one that hangs costs ten seconds for each
// question. Its cards are asked as before, whatever else is selected.
func TestAMDCardsMemoryIsNotAskedOfNvidiaSMI(t *testing.T) {
	log := filepath.Join(t.TempDir(), "asked")
	h := &reservedHost{smi: t.TempDir()}
	h.script(t, "nvidia-smi", "echo \"$*\" >> '"+log+"'\necho 5000\n")
	t.Setenv("PATH", h.smi+string(os.PathListSeparator)+os.Getenv("PATH"))
	caps := synthTwoNVIDIA()
	for k := range 2 {
		caps.GPUs = append(caps.GPUs, detect.PCIDisplay{Address: fmt.Sprintf("fffe:00:%02x.0", k), Driver: "amdgpu", VRAMTotalMB: 32752, VRAMUsedMB: 10}.GPU(len(caps.GPUs)))
	}
	for _, c := range []struct {
		gpus  string
		asked int // questions: baseline, comparison, admission and benchmark, per NVIDIA card
		used  []int
	}{
		{"2,3", 0, []int{0, 0}},
		{"1", 4, []int{5000}},
		{"0,1", 8, []int{5000, 5000}},
	} {
		_ = os.Remove(log)
		req := &launchRequest{GPUsFlag: c.gpus}
		baseline := captureLaunchResourceBaseline(req, caps)
		launchResourcesAtBaseline(baseline)
		runtimeCaps, physical := runtimeGPUCapabilitiesForLaunch(caps, req, nil)
		if peak := measuredLaunchVRAMMB(runtimeCaps, physical, nil); peak != 5000*c.asked/4 {
			t.Errorf("--gpus %s: measured %d MiB", c.gpus, peak)
		}
		if c.asked == 0 {
			// Without its memory file nothing says what an AMD card uses.
			cards := servingCards(&placement.Strategy{Type: placement.MoEOffload}, runtimeCaps, physical, baseline)
			if _, ok := servingCardUsedMB(cards[0]); ok || cards[0].MemoryFile {
				t.Errorf("--gpus %s: a reading for %+v", c.gpus, cards[0])
			}
			cards[0].MemoryFile = true
			servingCardUsedMB(cards[0])
		}
		data, _ := os.ReadFile(log)
		if asked := strings.Count(string(data), "\n"); asked != c.asked {
			t.Errorf("--gpus %s: asked %d times, want %d:\n%s", c.gpus, asked, c.asked, data)
		}
		for i, want := range c.used {
			if got := baseline.GPUs[i].VRAMUsedMB; got != want {
				t.Errorf("--gpus %s: baseline of card %d is %d MiB, want %d", c.gpus, i, got, want)
			}
			// Admission takes the live reading of an NVIDIA card, which is above
			// the detected one, and keeps what sysfs said about an AMD card.
			if got := runtimeCaps.GPUs[i].VRAMUsedMB; got != max(want, 10) {
				t.Errorf("--gpus %s: admitted with %d MiB used, want %d", c.gpus, got, max(want, 10))
			}
		}
	}
}

// Another server loads and unloads on card 0 while the launch, which does not
// use that card, stops and starts: no wait compares its memory. A launch on
// every card, and the launch's own card, are compared as before.
func TestOtherCardsMemoryNeitherDelaysNorFailsALaunch(t *testing.T) {
	use := otherCardSMI(t)
	caps := synthTwoNVIDIA()
	inventory := []detect.PCIDisplay{
		{Address: synthNV0, Vendor: "nvidia", Driver: "nvidia"}, {Address: synthNV1, Vendor: "nvidia", Driver: "nvidia"},
		{Address: mi50Address(0), Vendor: "amd", Driver: "amdgpu", VRAMTotalMB: 32752},
	}
	key := func(uuid string) string { return strings.ReplaceAll(strings.TrimPrefix(uuid, "GPU-"), "-", "") }
	read := detect.CardReaders{
		Inventory: func() []detect.PCIDisplay { return inventory },
		UUIDs: func() (map[string]string, error) { // as detect.NVIDIAUUIDs
			return map[string]string{key(reservedUUID): synthNV0, key(otherUUID): synthNV1}, nil
		},
	}
	for _, c := range []struct {
		name     string
		planned  launchRequest // after planLaunch
		typed    launchRequest // before it
		reserved string
		every    bool // the launch uses card 0 too
		own      bool // the launch uses card 1
	}{
		{"nothing selected", launchRequest{}, launchRequest{}, "", true, true},
		{"--gpus 1", launchRequest{GPUsFlag: "1"}, launchRequest{GPUsFlag: "1"}, "", false, true},
		{"--gpus pci: of the NVIDIA card", launchRequest{GPUsFlag: "1"}, launchRequest{GPUsFlag: "pci:" + synthNV1}, "", false, true},
		{"--gpus of an AMD card", launchRequest{GPUsFlag: "2"}, launchRequest{GPUsFlag: "amd:0"}, "", false, false},
		{"card 0 reserved", launchRequest{GPUsFlag: "1"}, launchRequest{}, reservedUUID, false, true},
		{"both reserved: the AMD cards", launchRequest{GPUsFlag: "2"}, launchRequest{}, reservedUUID + "," + otherUUID, false, false},
		{"--gpus 0,1 beside a reservation", launchRequest{GPUsFlag: "0,1"}, launchRequest{GPUsFlag: "0,1"}, reservedUUID, true, true},
		{"--cpu", launchRequest{CPUMode: true}, launchRequest{CPUMode: true}, "", false, false},
	} {
		cfg := &config.Config{ReservedGPUs: c.reserved}
		planned := *caps
		planned.GPUs = append(slices.Clone(caps.GPUs), detect.GPU{Index: 2, Name: "AMD", PCIBusID: mi50Address(0)})
		// back reports whether each wait after a stop ends at once.
		back := func(before, after [2]int) (all, none bool) {
			use(0, before[0])
			use(1, before[1])
			use(2, 0)
			baseline := captureLaunchResourceBaseline(&c.planned, &planned)
			baseline.RAM.FreeMB = 0 // this host's
			use(0, after[0])
			use(1, after[1])
			results := []bool{
				launchResourcesAtBaseline(baseline),
				stopFailedLaunchBeforeAdvisor(nil, baseline, time.Millisecond) == nil,
				stopCalibrationProcessAndWait(nil, "test", baseline, time.Millisecond),
				stopCompanionsAndWaitForShutdownRelease(nil, baseline, 0, launchResourcesAtBaseline, func(time.Duration) {}),
			}
			return !slices.Contains(results, false), !slices.Contains(results, true)
		}
		for _, change := range [][2]int{{2000, 9000}, {9000, 2000}} {
			all, none := back([2]int{change[0], 300}, [2]int{change[1], 300})
			if grows := change[1] > change[0]; c.every && grows {
				if !none {
					t.Errorf("%s: card 0 grew from %d to %d MiB and a wait ended", c.name, change[0], change[1])
				}
			} else if !all {
				t.Errorf("%s: card 0 went from %d to %d MiB and a wait went on", c.name, change[0], change[1])
			}
		}
		if all, none := back([2]int{2000, 300}, [2]int{2000, 8000}); all == c.own || none != c.own {
			t.Errorf("%s: memory still held on card 1: all waits ended %v, none ended %v", c.name, all, none)
		}

		// The next launch waits for steady memory, on its own cards.
		dir := t.TempDir()
		markReleasePending(dir)
		own := launchGPUs(&c.typed, cfg, caps.GPUs, read)
		has := func(index int) bool {
			return slices.ContainsFunc(own, func(g detect.GPU) bool { return g.Index == index })
		}
		if has(0) != c.every || has(1) != c.own {
			t.Errorf("%s: before planning the launch's cards are %+v", c.name, own)
		}
		readings := currentReleaseReadings(own)
		polls := 0
		waitForPendingRelease(dir, 90*time.Second, func() (int, int) {
			_, vram := readings()
			return 0, vram // without this host's RAM
		}, func(time.Duration) {
			polls++
			use(0, 2000+7000*(polls%2))
		})
		if want := map[bool]int{true: 45, false: 3}[c.every]; polls != want {
			t.Errorf("%s: the pending release took %d polls, want %d", c.name, polls, want)
		}
	}
}

// The same through the recovery loop: the first start runs out of memory, card
// 0 changes by several GiB while it is stopped, and the launch goes on.
func TestRecoveryIgnoresTheMemoryOfOtherCards(t *testing.T) {
	for name, used := range map[string][2]int{"loads": {2000, 9000}, "unloads": {9000, 2000}} {
		t.Run(name, func(t *testing.T) {
			req, model, strategy, be, caps, args, loads := warmupFixture(t, fmt.Sprint(oneLaunchFreePort(t)), "512")
			own := caps.GPUs[0]
			own.Index = 1
			caps.GPUs = []detect.GPU{{Index: 0, Name: "NVIDIA other card", VRAMTotalMB: 24576, VRAMUsedMB: used[0], BandwidthMBps: 15760}, own}
			req.GPUsFlag = "1"
			bin := t.TempDir()
			// The card's use changes once the first backend has started.
			script := fmt.Sprintf("#!/bin/sh\ncase \"$*\" in\n*'-i 0') if [ -s '%s' ]; then echo %d; else echo %d; fi ;;\n*) echo 300 ;;\nesac\n", loads, used[1], used[0])
			if err := os.WriteFile(filepath.Join(bin, "nvidia-smi"), []byte(script), 0o755); err != nil {
				t.Fatal(err)
			}
			t.Setenv("PATH", bin+string(os.PathListSeparator)+os.Getenv("PATH"))
			recovery := newLaunchMemoryRecovery()
			recovery.plannerDisproved = true
			started := time.Now()
			p, served, _, err := startLaunchWithCUDAOOMRecoveryState(req, &config.Config{CacheDir: t.TempDir()}, model, strategy, be, caps, args, 30*time.Second, recovery)
			if err != nil {
				t.Fatalf("the launch failed: %v", err)
			}
			defer p.Stop()
			if got := loadedArgvs(t, loads); len(got) != 2 || served.UBatchSize != 64 {
				t.Fatalf("loads %q, ubatch %d: want one recovery", got, served.UBatchSize)
			}
			if took := time.Since(started); took > failedStartReleaseWait/2 {
				t.Errorf("the recovery took %s", took)
			}
		})
	}
}

// The launch's detection differs from the dry run's only in the reading of a
// card it does not use, here one whose memory changes with every read.
func TestLaunchDetectionReadsItsOwnCardsLikeTheDryRun(t *testing.T) {
	launchOrderTestEnv(t)
	h := newReservedHost(t, map[string]string{synthNV0: otherUUID, synthNV1: reservedUUID})
	reads := filepath.Join(h.smi, "reads")
	bus := func(address string) string { return "0000" + strings.ToUpper(address) }
	h.script(t, "nvidia-smi", fmt.Sprintf(`case "$*" in
*index,pci.bus_id,name*)
echo '0, %[1]s, NVIDIA Test GPU 24G, 24576, 2000, 22576, 570.00, 8.6, 10501'
echo '1, %[2]s, NVIDIA Test GPU 24G, 24576, 2000, 22576, 570.00, 8.6, 10501' ;;
*pcie.link*) echo '3, 16, 3, 16'; echo '3, 16, 3, 16' ;;
*pci.bus_id,memory*)
echo x >> '%[3]s'
n=$(wc -l < '%[3]s')
echo "%[1]s, 1500, 23076"
echo "%[2]s, $((2000 + 7000 * (n %% 2))), 100" ;;
esac
`, bus(synthNV0), bus(synthNV1), reads))
	req := &launchRequest{GPUsFlag: "0"}
	dry, err := dryRunPlanInputs(printPlanNote).Detect()
	if err != nil {
		t.Fatal(err)
	}
	dryReads, _ := os.ReadFile(reads)
	_ = os.Remove(reads)
	launch, err := launchPlanInputs(req, &config.Config{}, &placement.ModelProfile{}, "").Detect()
	if err != nil {
		t.Fatal(err)
	}
	launchReads, _ := os.ReadFile(reads)
	if len(dry.GPUs) != 2 || len(launch.GPUs) != 2 || dry.GPUs[0] != launch.GPUs[0] || launch.GPUs[0].VRAMUsedMB != 1500 {
		t.Fatalf("own card: dry run %+v, launch %+v", dry.GPUs, launch.GPUs)
	}
	dry.GPUs[1].VRAMUsedMB, dry.GPUs[1].VRAMReservedMB = launch.GPUs[1].VRAMUsedMB, launch.GPUs[1].VRAMReservedMB
	if dry.GPUs[1] != launch.GPUs[1] {
		t.Errorf("the other card differs in more than its memory in use: %+v and %+v", dry.GPUs[1], launch.GPUs[1])
	}
	if d, l := strings.Count(string(dryReads), "x"), strings.Count(string(launchReads), "x"); d != 4 || l != 2 {
		t.Errorf("reads until steady: dry run %d, launch %d; want 4 and 2", d, l)
	}
}

// The support helper's release is checked on the launch's cards, and cmdLaunch
// hands no wait every detected card.
func TestLaunchWaitsGetTheLaunchsCards(t *testing.T) {
	t.Setenv("GGRUN_ADVISOR_CONSENT", "on")
	cfg := config.Defaults()
	cfg.CacheDir, cfg.SupportExpert = t.TempDir(), "on"
	original := runSupportIncidentFn
	defer func() { runSupportIncidentFn = original }()
	var cards []int
	runSupportIncidentFn = func(_ context.Context, _ *config.Config, caps *detect.Capabilities, _ string, _ advisor.Incident, _ bool) (advisor.Decision, advisor.RunReport, error) {
		for _, g := range caps.GPUs {
			cards = append(cards, g.Index)
		}
		return advisor.Decision{}, advisor.RunReport{}, errors.New("no answer")
	}
	req := &launchRequest{CtxFlag: "131072", KVPlacement: "gpu", KVQuality: "q8_0", Parallel: 1, GPUsFlag: "1"}
	_, _, _, _, _ = retryStartWithAdvisor(req, cfg, &placement.ModelProfile{ModelArch: "deepseek4"}, &backendInfo{Tag: "llama", Identity: "build"},
		synthTwoNVIDIA(), &placement.Strategy{UBatchSize: 512}, errors.New("some novel launch failure"), time.Minute, nil)
	if !slices.Equal(cards, []int{1}) {
		t.Errorf("the helper's release is checked on cards %v, want 1", cards)
	}

	file, err := parser.ParseFile(token.NewFileSet(), "main.go", nil, 0)
	if err != nil {
		t.Fatal(err)
	}
	cardsArg := map[string]int{"stopFailedLaunchBeforeAdvisor": 1, "currentReleaseReadings": 0}
	seen := map[string]bool{}
	ast.Inspect(file, func(n ast.Node) bool {
		call, ok := n.(*ast.CallExpr)
		if !ok {
			return true
		}
		if fn, ok := call.Fun.(*ast.Ident); ok {
			if arg, waits := cardsArg[fn.Name]; waits {
				seen[fn.Name] = true
				if id, ok := call.Args[arg].(*ast.Ident); ok && !strings.HasSuffix(strings.ToLower(id.Name), "baseline") {
					t.Errorf("%s gets %s, not the launch's own cards", fn.Name, id.Name)
				} else if _, ok := call.Args[arg].(*ast.SelectorExpr); ok {
					t.Errorf("%s gets every detected card", fn.Name)
				}
			}
		}
		return true
	})
	if len(seen) != len(cardsArg) {
		t.Errorf("calls found: %v", seen)
	}
}
