//go:build linux

package main

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/raketenkater/ggrun/pkg/config"
	"github.com/raketenkater/ggrun/pkg/detect"
	"github.com/raketenkater/ggrun/pkg/placement"
	"github.com/raketenkater/ggrun/pkg/server"
)

// reservedServing is a launch without --gpus on a reservedHost, started the way
// cmdLaunch starts it, with a stand-in server that records what it was given.
type reservedServing struct {
	h     *reservedHost
	req   *launchRequest
	cfg   *config.Config
	plan  *launchPlan
	args  []string
	p     *server.Process
	loads string // one line for each start: the environment and the argv
	asked string // one line for each question to nvidia-smi after the plan
	// reservedMB holds what nvidia-smi says the reserved card uses.
	reservedMB string
	cards      []servingCard
}

func newReservedServing(t *testing.T, h *reservedHost, devices []string, change func(*planInputs)) *reservedServing {
	t.Helper()
	keepHIPLaunch(t)
	goldenPlanUnsetenv(t, "CUDA_VISIBLE_DEVICES", "GGML_VK_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL")
	t.Setenv("LLM_CACHE_DIR", t.TempDir())
	cfg, err := config.Load()
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	s := &reservedServing{h: h, cfg: cfg, loads: filepath.Join(dir, "loads"), asked: filepath.Join(dir, "asked"), reservedMB: filepath.Join(dir, "reserved")}
	be, started := oneLaunchBackend(t, h.model().ModelArch, devices, 600, 20000)
	bin, lines := filepath.Join(filepath.Dir(started), "llama-server"), filepath.Join(dir, "devices")
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	script := "#!/bin/sh\nport=; prev=\nfor a in \"$@\"; do\n  [ \"$a\" = --version ] && exit 0\n  [ \"$prev\" = --port ] && port=$a\n  prev=$a\ndone\n" +
		"echo \"$(env | grep -E '^(CUDA|GGML|ROCR|HIP|HSA|GPU)_' | sort | tr '\\n' ' ') -- $*\" >> '" + s.loads + "'\ncat '" + lines + "' >&2\n" +
		"exec '" + exe + "' " + testHealthServerArg + " --port \"$port\"\n\x00" + h.model().ModelArch + "\x00\n"
	if err := os.WriteFile(bin, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	saved := admissionListing
	t.Cleanup(func() { admissionListing = saved })
	admissionListing = func(string) (string, error) {
		return mi50HIPListing(make([]int, len(strings.Split(os.Getenv("ROCR_VISIBLE_DEVICES"), ",")))), nil
	}
	port := oneLaunchFreePort(t)
	got := h.plan(t, func(req *launchRequest, in *planInputs) {
		dialect := in.ResolveBackend
		in.ResolveBackend = func(req *launchRequest, m *placement.ModelProfile, caps *detect.Capabilities) *backendInfo {
			b := *dialect(req, m, caps)
			b.Path, b.Help, b.Version = be().Path, be().Help, be().Version
			return &b
		}
		if change != nil {
			change(in)
		}
		req.ProfilePolicyIdentity = requestedLaunchPolicyIdentity(req, h.model())
		var prefix string
		*in = launchOrderInputs(t, t.Name(), *in, req, cfg, &prefix)
		in.Prepare = func(model *placement.ModelProfile, be *backendInfo, caps *detect.Capabilities) error {
			err := prepareLaunchDevices(req, cfg, oneLaunchAMDHost(cfg), model, be, caps)
			return err
		}
	}, "--port", strconv.Itoa(port))
	if got.err != "" {
		t.Fatal(got.err)
	}
	if len(got.cards) > 0 {
		t.Cleanup(detect.EnableAMD()) // stays on in a launch; h.plan switched it off
	}
	s.plan, s.req, s.args = got.launchPlan, got.Req, got.ServerArgv
	var using string
	if sel := s.req.vendorSelection; sel != nil {
		for i, d := range sel.Devices {
			if used := s.plan.Strategy.Devices; len(used) == 0 || slices.Contains(used, i) {
				using += fmt.Sprintf("llama_prepare_model_devices: using device %s (%s) (%s) - 32000 MiB free\n", d.Row, d.Name, d.Display.Address)
			}
		}
	}
	if err := os.WriteFile(lines, []byte(using), 0o644); err != nil {
		t.Fatal(err)
	}
	s.reserved(t, 300)
	s.smi(t, "")
	s.start(t)
	return s
}

// smi writes nvidia-smi for the time after the plan. The launch's NVIDIA card is
// number 1; broken replaces every answer.
func (s *reservedServing) smi(t *testing.T, broken string) {
	t.Helper()
	answers := "case \"$*\" in\n*'-i 0'*) cat '" + s.reservedMB + "' ;;\n*'-i '*) echo 20 ;;\n*) exit 9 ;;\nesac\n"
	if broken != "" {
		answers = broken
	}
	s.h.script(t, "nvidia-smi", "echo \"$*\" >> '"+s.asked+"'\n"+answers)
}

func (s *reservedServing) reserved(t *testing.T, usedMB int) {
	t.Helper()
	if err := os.WriteFile(s.reservedMB, []byte(strconv.Itoa(usedMB)+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
}

func (s *reservedServing) start(t *testing.T) {
	t.Helper()
	runtimeCaps, physical := runtimeGPUCapabilities(s.plan.Caps, s.req)
	baseline := captureLaunchResourceBaseline(s.req, s.plan.Caps)
	p, strategy, args, err := startLaunchWithCUDAOOMRecoveryState(s.req, s.cfg, s.plan.Model, s.plan.Strategy, s.plan.Backend, s.plan.Caps, s.args, 30*time.Second, newLaunchMemoryRecovery())
	if err != nil {
		t.Fatal(err)
	}
	s.p, s.plan.Strategy, s.args = p, strategy, args
	t.Cleanup(func() { _ = s.p.Stop() })
	s.cards = servingCards(strategy, runtimeCaps, physical, baseline)
	for i := range s.cards {
		s.cards[i].MemoryFile = s.cards[i].AMD // as on a host with these cards
	}
	measureHeld(s.cards, s.usedMB)

	// What cmdLaunch measures after a load and after a fatal log line.
	used, totals := map[int]int{}, map[int]int{}
	for _, g := range runtimeCaps.GPUs {
		used[g.Index], totals[g.Index] = 10, 5000
	}
	s.req.admittedOracleTotals = totals
	recordMeasuredLaunchProbes(s.req, s.cfg, s.plan.Model, strategy, s.plan.Backend, runtimeCaps, p.LogBuf.String(), used, serverProcessPID(p))
	noteBackendLoadedVRAM(runtimeCaps, serverProcessPID(p))
	failedBackendFreeVRAM(runtimeGrowthCaps(s.plan.Caps, runtimeCaps))
}

// usedMB is servingCardUsedMB with the fake sysfs.
func (s *reservedServing) usedMB(c servingCard) (int, bool) {
	if c.MemoryFile {
		return cardMemoryFileMB(s.h.root, c.Address)
	}
	return servingCardUsedMB(c)
}

// serve is cmdLaunch's serving loop, on the launch's cards.
func (s *reservedServing) serve(stop <-chan struct{}, silentAfter time.Duration, onFault func(servingFault)) (crashed bool) {
	monitor := fastMonitor(backendBaseURL(s.req))
	monitor.silentAfter = silentAfter
	monitor.cards = servingCardWatch(s.h.root, s.cards, nil, 20*time.Millisecond)
	watch := fastServingWatch
	watch.monitor = func(ctx context.Context) servingFault { return monitor.run(ctx, processWatch{s.p}) }
	watch.onFault = onFault
	return waitForShutdownCrashOrWedge(processWatch{s.p}, stop, backendBaseURL(s.req)+"/health", watch)
}

// end kills the server or, frozen, only stops it from answering.
func (s *reservedServing) end(t *testing.T, how syscall.Signal) {
	t.Helper()
	pid, final := resolveBackendPID(serverProcessPID(s.p)) // behind the memory scope's wrapper
	if backend, err := os.FindProcess(pid); !final || err != nil || backend.Signal(how) != nil {
		t.Fatal("no server to end")
	}
	if !s.serve(make(chan struct{}), 300*time.Millisecond, func(servingFault) {}) {
		t.Fatal("the end was not seen")
	}
}

// restart is cmdLaunch's restart after the backend ended.
func (s *reservedServing) restart(t *testing.T) {
	t.Helper()
	old, family := s.p, familyOf(s.p)
	r := backendRecovery{budget: &restartBudget{}, say: func(string) {},
		release: func(stop <-chan struct{}) error {
			_ = old.Stop()
			return releaseWait{cards: s.cards, watch: newCardWatch(s.h.root, s.cards, time.Second), usedMB: s.usedMB, startCheck: restartCheck,
				gone: func() bool { return !old.IsRunning() && family.gone() }, poll: 10 * time.Millisecond, limit: 5 * time.Second, say: func(string) {}}.run(stop)
		},
		start: func() error {
			p, err := startServingAgain(s.req, s.cfg, s.plan.Model, s.plan.Backend, s.plan.Caps, s.args)
			if p != nil {
				s.p = p
			}
			return err
		}}
	if err := r.run(make(chan struct{}), "killed"); err != nil {
		t.Fatal(err)
	}
}

func (s *reservedServing) questions() string {
	data, _ := os.ReadFile(s.asked)
	return string(data)
}

func amdWatchdogPID() int {
	if launchAMDGuard == nil {
		return 0
	}
	launchAMDGuard.mu.Lock()
	defer launchAMDGuard.mu.Unlock()
	return launchAMDGuard.watchdogPID
}

// A server on the cards a reservation leaves comes back on the same cards, with
// the same environment and command, whatever the reserved card does meanwhile,
// and on AMD cards under a temperature stop of its own.
func TestReservedGPUsServerIsRestartedOnItsCards(t *testing.T) {
	launchOrderTestEnv(t)
	noDelays(t)
	amd := allMI50Addresses()
	one := map[string]string{synthNV0: reservedUUID}
	both := map[string]string{synthNV0: reservedUUID, synthNV1: otherUUID}
	names := func(prefix string, n int) (out []string) {
		for i := range n {
			out = append(out, prefix+strconv.Itoa(i))
		}
		return out
	}
	for _, c := range []struct {
		name     string
		uuids    map[string]string
		reserved string
		vulkan   bool
		subset   bool
		env      string // visibility the server gets
		cards    []string
	}{
		{name: "HIP", uuids: one, reserved: reservedUUID + ",pci:" + amd[0], env: "ROCR_VISIBLE_DEVICES=", cards: amd[1:]},
		{name: "HIP, card subset", uuids: one, reserved: reservedUUID + ",pci:" + amd[0], subset: true, env: "ROCR_VISIBLE_DEVICES=", cards: []string{amd[1], amd[2], amd[4]}},
		{name: "Vulkan", uuids: one, reserved: reservedUUID + ",pci:" + amd[0], vulkan: true, env: "GGML_VK_VISIBLE_DEVICES=3,5,7,6,1 ", cards: amd[1:]},
		{name: "Vulkan, card subset", uuids: one, reserved: reservedUUID + ",pci:" + amd[0], vulkan: true, subset: true, env: "GGML_VK_VISIBLE_DEVICES=3,5,7,6,1 ", cards: []string{amd[1], amd[2], amd[4]}},
		{name: "NVIDIA card left, CUDA", uuids: both, reserved: reservedUUID, env: "CUDA_VISIBLE_DEVICES=1 ", cards: []string{synthNV1}},
		{name: "NVIDIA card left, Vulkan", uuids: both, reserved: reservedUUID, vulkan: true, env: "GGML_VK_VISIBLE_DEVICES=4 ", cards: []string{synthNV1}},
	} {
		t.Run(c.name, func(t *testing.T) {
			h := newReservedHost(t, c.uuids)
			onAMD := len(c.uuids) == 1
			if onAMD {
				h.model = amdPlanMoENgram
			}
			t.Setenv("LLM_RESERVED_GPUS", c.reserved)
			if c.subset {
				t.Setenv("GGRUN_PLANNER", "subset")
			}
			order := []string{"", amd[5], synthNV0, amd[1], amd[0], amd[2], amd[4], amd[3]}
			prefix, n := "ROCm", 5
			if !onAMD {
				order, prefix, n = []string{"", amd[0], amd[1], synthNV0, synthNV1}, "CUDA", 1
			}
			if c.vulkan {
				prefix = "Vulkan"
			}
			loader := newVulkanCards(h, order...)
			s := newReservedServing(t, h, names(prefix, n), func(in *planInputs) {
				if !c.vulkan {
					return
				}
				admissionListing = func(string) (string, error) {
					return loader.output(os.Getenv("GGML_VK_VISIBLE_DEVICES"), true), nil
				}
				in.VulkanPCI = vulkanPCIListers{VulkanInfo: loader.summary, NvidiaUUIDs: detect.NVIDIAUUIDs,
					ListVulkanUnder: func(_, visible string) (string, error) { return loader.output(visible, true), nil }}
				in.ListVulkan = func(string) ([]listedDevice, error) { return loader.defaultListing(), nil }
				in.ListVulkanUnder = in.VulkanPCI.ListVulkanUnder
				in.ListUnderEnv = func(string, []string) (string, error) { return loader.output("", false), nil }
				if resolve := in.ResolveBackend; !onAMD {
					in.ResolveBackend = func(req *launchRequest, m *placement.ModelProfile, caps *detect.Capabilities) *backendInfo {
						b := *resolve(req, m, caps)
						b.Dialect = "vulkan"
						return &b
					}
				}
			})
			var cards []string
			for _, card := range s.cards {
				cards = append(cards, card.Address)
			}
			if !slices.Equal(cards, c.cards) {
				t.Fatalf("serves on %v, want %v", cards, c.cards)
			}
			watchdogs := []int{amdWatchdogPID()}
			for _, c := range []struct {
				usedMB int
				how    syscall.Signal
			}{{20300, syscall.SIGKILL}, {300, syscall.SIGSTOP}} {
				s.reserved(t, c.usedMB)
				s.end(t, c.how)
				s.restart(t)
				watchdogs = append(watchdogs, amdWatchdogPID())
			}
			loads := loadedArgvs(t, s.loads)
			if len(loads) != 3 || loads[1] != loads[0] || loads[2] != loads[0] || !strings.Contains(loads[0], c.env) {
				t.Errorf("starts, with %s:\n%s", c.env, strings.Join(loads, "\n"))
			}
			if device := argValue(s.args, "--device"); onAMD && (device != "") != c.subset {
				t.Errorf("--device %q", device)
			}
			slices.Sort(watchdogs)
			if watchdogs = slices.Compact(watchdogs); onAMD && (len(watchdogs) != 3 || !alive(amdWatchdogPID())) || !onAMD && !slices.Equal(watchdogs, []int{0}) {
				t.Errorf("temperature watchdogs %v", watchdogs)
			}
			if asked := s.questions(); onAMD && asked != "" || strings.Contains(asked, "-i 0") {
				t.Errorf("asked nvidia-smi for\n%s", asked)
			}
		})
	}
}

// While a server runs on the AMD cards, nothing that happens to the reserved
// NVIDIA card or to nvidia-smi stops, restarts or delays it.
func TestReservedCardTroubleLeavesTheServerAlone(t *testing.T) {
	launchOrderTestEnv(t)
	noDelays(t)
	h := newReservedHost(t, map[string]string{synthNV0: reservedUUID})
	h.model = amdPlanMoENgram
	s := newReservedServing(t, h, []string{"ROCm0", "ROCm1", "ROCm2", "ROCm3", "ROCm4", "ROCm5"}, nil)
	for _, c := range []struct{ name, smi string }{
		{"vanished", "echo 'No devices were found'\nexit 6\n"},
		{"fails", "echo 'NVIDIA-SMI has failed'\nexit 9\n"},
		{"hangs", "exec sleep 600\n"},
	} {
		t.Run(c.name, func(t *testing.T) {
			s.smi(t, c.smi)
			if c.name == "vanished" {
				if err := os.RemoveAll(filepath.Join(h.root, "sys", "bus", "pci", "devices", synthNV0)); err != nil {
					t.Fatal(err)
				}
			}
			pid := serverProcessPID(s.p)
			stop, ended := make(chan struct{}), make(chan bool, 1)
			go func() {
				ended <- s.serve(stop, 10*time.Second, func(f servingFault) { t.Errorf("fault %+v", f) })
			}()
			select {
			case <-ended:
				t.Fatal("the loop ended")
			case <-time.After(500 * time.Millisecond):
			}
			close(stop)
			select {
			case crashed := <-ended:
				if crashed || !s.p.IsRunning() || serverProcessPID(s.p) != pid {
					t.Fatalf("crashed %v, running %v", crashed, s.p.IsRunning())
				}
			case <-time.After(5 * time.Second):
				t.Fatal("the stop is blocked")
			}
			s.end(t, syscall.SIGKILL)
			s.restart(t)
			if asked := s.questions(); asked != "" {
				t.Errorf("asked nvidia-smi for\n%s", asked)
			}
		})
	}
	if loads := loadedArgvs(t, s.loads); len(loads) != 4 || len(slices.Compact(loads)) != 1 {
		t.Errorf("starts:\n%s", strings.Join(loads, "\n"))
	}
}
