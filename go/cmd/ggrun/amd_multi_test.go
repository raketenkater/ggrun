package main

import (
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"

	"github.com/raketenkater/ggrun/pkg/detect"
	"github.com/raketenkater/ggrun/pkg/placement"
)

// Hosts with several AMD cards (made-up addresses and ids): n identical
// 32 GiB Vega 20 cards and, optionally, the two synthetic NVIDIA cards.

const mi50VulkanName = "AMD Instinct MI60 / MI50 (RADV VEGA20)"

func mi50Address(k int) string { return fmt.Sprintf("0000:%02x:00.0", 0x19+k) }

// mi50KFDID is card k's amdgpu unique id, 16 hex digits.
func mi50KFDID(k int) string { return fmt.Sprintf("%016x", uint64(0x00a0000000000000)+uint64(k)) }

// fakeMI50Sysfs writes n amdgpu cards (and the NVIDIA pair when withNVIDIA)
// under a fixture root; usedMB[k] is card k's memory in use.
func fakeMI50Sysfs(t *testing.T, n int, withNVIDIA bool, usedMB ...int) string {
	t.Helper()
	root := t.TempDir()
	devices := filepath.Join(root, "sys", "bus", "pci", "devices")
	card := func(address, class, vendor, device, driver string) string {
		t.Helper()
		dir := filepath.Join(devices, address)
		writeSysfs(t, dir, "class", class)
		writeSysfs(t, dir, "vendor", vendor)
		writeSysfs(t, dir, "device", device)
		if err := os.Symlink(filepath.Join(root, "sys", "bus", "pci", "drivers", driver), filepath.Join(dir, "driver")); err != nil {
			t.Fatal(err)
		}
		return dir
	}
	card("0000:01:00.0", "0x030000", "0x1a03", "0x2000", "ast")
	if withNVIDIA {
		card(synthNV0, "0x030000", "0x10de", "0x2203", "nvidia")
		card(synthNV1, "0x030000", "0x10de", "0x2504", "nvidia")
	}
	nodes := filepath.Join(root, "sys", "class", "kfd", "kfd", "topology", "nodes")
	writeSysfs(t, filepath.Join(nodes, "0"), "properties", "cpu_cores_count 14\nsimd_count 0\ngfx_target_version 0")
	for k := 0; k < n; k++ {
		dir := card(mi50Address(k), "0x038000", "0x1002", "0x66a1", "amdgpu")
		used := 0
		if k < len(usedMB) {
			used = usedMB[k]
		}
		writeSysfs(t, dir, "mem_info_vram_total", strconv.FormatInt(synthAMDT*testMiB, 10))
		writeSysfs(t, dir, "mem_info_vram_used", strconv.FormatInt(int64(used)*testMiB, 10))
		writeSysfs(t, dir, filepath.Join("power", "runtime_status"), "active")
		id, _ := strconv.ParseUint(mi50KFDID(k), 16, 64)
		writeSysfs(t, filepath.Join(nodes, strconv.Itoa(k+1)), "properties", fmt.Sprintf(
			"cpu_cores_count 0\nsimd_count 240\nlocation_id %d\ndomain 0\ngfx_target_version 90006\nunique_id %d", (0x19+k)<<8, id))
	}
	return root
}

// vulkaninfoMI50Caps is what Detect reports on a host without nvidia-smi:
// vulkaninfo's cards, named as the backend names them, with no PCI address
// and the whole card free.
func vulkaninfoMI50Caps(n int) *detect.Capabilities {
	caps := &detect.Capabilities{OS: "linux", Arch: "amd64"}
	for k := 0; k < n; k++ {
		caps.GPUs = append(caps.GPUs, detect.GPU{Index: k, Name: mi50VulkanName, VRAMTotalMB: 32752, ComputeCap: "1.3.0"})
	}
	return caps
}

// mi50Loader is a Vulkan loader listing a CPU renderer first and then the n
// cards in PCI order (the Linux loader's order); usedMB[k] is card k's use
// as its memory budget shows it.
func mi50Loader(n int, withNVIDIA bool, usedMB ...int) fakeVulkanLoader {
	devices := []fakeVulkanDevice{vkCPU}
	if withNVIDIA {
		devices = append(devices, vkNV24)
	}
	for k := 0; k < n; k++ {
		used := 0
		if k < len(usedMB) {
			used = max(0, usedMB[k]-100)
		}
		devices = append(devices, fakeVulkanDevice{name: mi50VulkanName, driver: "radv", totalMB: 32752, uuid: "mi50-" + strconv.Itoa(k), priority: 1, usedMB: used})
	}
	if withNVIDIA {
		devices = append(devices, vkNV12)
	}
	return fakeVulkanLoader{devices: devices, driverLines: true}
}

func mi50HIPListing(cards []int) string {
	var b strings.Builder
	b.WriteString("Available devices:\n")
	for pos := range cards {
		fmt.Fprintf(&b, "  ROCm%d: AMD Instinct MI60 / MI50 (32752 MiB, 32700 MiB free)\n", pos)
	}
	return b.String()
}

// A host whose GPUs are all AMD: amd:/pci: select its cards (no NVIDIA card
// is needed beside them), the selection replaces vulkaninfo's address-less
// GPUs, and the gated admission applies to the selection only.
func TestAMDOnlyHostSelection(t *testing.T) {
	selectorsOn(t)
	for _, c := range []struct {
		name     string
		cards    int
		flag     string
		picked   []int  // inventory cards, in address order
		vkRaw    string // GGML_VK_VISIBLE_DEVICES (vkCPU is raw 0)
		vkFlag   string
		usedMBs  []int
		planUsed []int // VRAMUsedMB planned per picked card on Vulkan
	}{
		{name: "two MI50, both", cards: 2, flag: "amd:0,amd:1", picked: []int{0, 1}, vkRaw: "1,2", vkFlag: "0,1", usedMBs: []int{0, 0}, planUsed: []int{0, 0}},
		// A fresh listing shows both twins' uses in PCI order: the served
		// model's card is not charged to the other.
		{name: "two MI50, the second beside a served model", cards: 2, flag: "amd:1", picked: []int{1}, vkRaw: "2", vkFlag: "0", usedMBs: []int{20000, 0}, planUsed: []int{0}},
		{name: "two MI50, the served card", cards: 2, flag: "amd:0", picked: []int{0}, vkRaw: "1", vkFlag: "0", usedMBs: []int{20000, 0}, planUsed: []int{20000}},
		{name: "two MI50, by address", cards: 2, flag: "pci:" + mi50Address(0), picked: []int{0}, vkRaw: "1", vkFlag: "0", usedMBs: []int{0, 500}, planUsed: []int{500}},
		{name: "six MI50, two in the middle", cards: 6, flag: "amd:4,amd:3", picked: []int{3, 4}, vkRaw: "4,5", vkFlag: "0,1", usedMBs: []int{0, 0, 0, 100, 200, 0}, planUsed: []int{200, 200}},
	} {
		t.Run(c.name, func(t *testing.T) {
			root := fakeMI50Sysfs(t, c.cards, false, c.usedMBs...)
			displays := sysfsDisplays(t, root, nil)
			detected := vulkaninfoMI50Caps(c.cards)

			// Vulkan.
			req := &launchRequest{GPUsFlag: c.flag}
			if _, err := resolveGPUSelectors(req, detected, displays); err != nil {
				t.Fatal(err)
			}
			if req.vendorSelection == nil || !req.vendorSelection.Replace {
				t.Fatalf("selection %+v", req.vendorSelection)
			}
			var calls []string
			be := &backendInfo{Path: "/x/llama-server-vulkan", Tag: "vulkan", Dialect: "vulkan"}
			caps, note, err := applyVendorSelection(req, be, detected, vendorVulkanListers(mi50Loader(c.cards, false, c.usedMBs...), &calls))
			if err != nil {
				t.Fatal(err)
			}
			sel := req.vendorSelection
			if sel.VisKey != vulkanVisibleDevicesKey || sel.VisValue != c.vkRaw || req.GPUsFlag != c.vkFlag || len(caps.GPUs) != len(c.picked) {
				t.Fatalf("vis %s=%s flag %q gpus %+v", sel.VisKey, sel.VisValue, req.GPUsFlag, caps.GPUs)
			}
			for pos, k := range c.picked {
				g := caps.GPUs[pos]
				if g.Index != pos || g.PCIBusID != mi50Address(k) || g.Name != mi50VulkanName || g.VRAMTotalMB != synthAMDT || g.VRAMUsedMB != c.planUsed[pos] {
					t.Fatalf("GPU %d = %+v, want card %d with %d MiB used", pos, g, k, c.planUsed[pos])
				}
			}
			if !strings.Contains(note, "AMD selection: ") || !strings.Contains(note, "GGML_VK_VISIBLE_DEVICES="+c.vkRaw) {
				t.Fatalf("note %q", note)
			}
			if key, value := gpuVisibilityEnv(req, backendDialect(be)); key != vulkanVisibleDevicesKey || value != c.vkRaw {
				t.Fatalf("visibility %s=%s", key, value)
			}
			// The gate: off for vulkaninfo's GPUs (today's numeric path),
			// on for the selection, whose cards carry their PCI addresses.
			if nonCUDAAdmissionApplies(be, detected, displays) {
				t.Fatal("a numeric launch on an AMD-only host took the gated admission")
			}
			if !nonCUDAAdmissionApplies(be, caps, displays) {
				t.Fatal("the AMD selection did not take the gated admission")
			}

			// HIP: ROCr ids in address order; the dialect comes from the listing.
			req = &launchRequest{GPUsFlag: c.flag}
			if _, err := resolveGPUSelectors(req, detected, displays); err != nil {
				t.Fatal(err)
			}
			var hipEnv []string
			hip := vendorListers{ListUnderEnv: func(_ string, env []string) (string, error) {
				hipEnv = env
				return mi50HIPListing(c.picked), nil
			}, Environ: func() []string { return []string{"HIP_VISIBLE_DEVICES=0"} }}
			hbe := &backendInfo{Path: "/x/llama-server", Tag: "llama", Dialect: "llama"}
			caps, _, err = applyVendorSelection(req, hbe, detected, hip)
			if err != nil {
				t.Fatal(err)
			}
			var ids []string
			for _, k := range c.picked {
				ids = append(ids, "GPU-"+mi50KFDID(k))
			}
			if hbe.Dialect != "rocm" || req.vendorSelection.VisKey != rocmVisibleDevicesKey || req.vendorSelection.VisValue != strings.Join(ids, ",") ||
				containsString(hipEnv, "HIP_VISIBLE_DEVICES=0") || req.GPUsFlag != c.vkFlag {
				t.Fatalf("HIP dialect %q vis %s=%s env %q flag %q", hbe.Dialect, req.vendorSelection.VisKey, req.vendorSelection.VisValue, hipEnv, req.GPUsFlag)
			}
			for pos, k := range c.picked {
				if caps.GPUs[pos].PCIBusID != mi50Address(k) || caps.GPUs[pos].VRAMUsedMB != c.usedMBs[k] {
					t.Fatalf("HIP GPU %d = %+v", pos, caps.GPUs[pos])
				}
			}
			if !nonCUDAAdmissionApplies(hbe, caps, displays) {
				t.Fatal("the HIP selection did not take the gated admission")
			}
		})
	}

	// Still refused: selectors on an NVIDIA-only host, and an NVIDIA card
	// that vulkaninfo (not nvidia-smi) reported beside the AMD cards.
	nvidiaOnly := []detect.PCIDisplay{{Address: synthNV0, Vendor: "nvidia", Driver: "nvidia"}}
	if _, err := resolveGPUSelectors(&launchRequest{GPUsFlag: "amd:0"}, synthTwoNVIDIA(), func() []detect.PCIDisplay { return nvidiaOnly }); err == nil ||
		!strings.Contains(err.Error(), "more than one vendor or with AMD GPUs only") {
		t.Fatalf("NVIDIA-only host: %v", err)
	}
	// Beside an Intel GPU (two vendors, no NVIDIA): vulkaninfo's GPUs are
	// replaced too.
	intel := append(sysfsDisplays(t, fakeMI50Sysfs(t, 2, false), nil)(), detect.PCIDisplay{Address: "0000:00:02.0", Vendor: "intel", Driver: "i915"})
	withIntel := vulkaninfoMI50Caps(2)
	withIntel.GPUs = append(withIntel.GPUs, detect.GPU{Index: 2, Name: "Intel(R) UHD Graphics 630 (CFL GT2)", VRAMTotalMB: 2048})
	req := &launchRequest{GPUsFlag: "amd:1"}
	if _, err := resolveGPUSelectors(req, withIntel, func() []detect.PCIDisplay { return intel }); err != nil || req.vendorSelection == nil || !req.vendorSelection.Replace {
		t.Fatalf("beside an Intel GPU: %v %+v", err, req.vendorSelection)
	}
	root := fakeMI50Sysfs(t, 2, false)
	withPCI := vulkaninfoMI50Caps(2)
	withPCI.GPUs[0].PCIBusID = "0000:65:00.0"
	if _, err := resolveGPUSelectors(&launchRequest{GPUsFlag: "amd:0"}, withPCI, sysfsDisplays(t, root, nil)); err == nil ||
		!strings.Contains(err.Error(), "is not an NVIDIA card") {
		t.Fatalf("detected GPU with an unknown address: %v", err)
	}
}

// Gated admission on an AMD-only host: each row reads its card's sysfs
// memory, and a card beside a served model is charged its use.
func TestAMDOnlyHostAdmissionRows(t *testing.T) {
	selectorsOn(t)
	root := fakeMI50Sysfs(t, 2, false, 20000, 0)
	saved := amdgpuSysfsRoot
	amdgpuSysfsRoot = root
	t.Cleanup(func() { amdgpuSysfsRoot = saved })
	savedListing := admissionListing
	admissionListing = func(string) (string, error) {
		return "Available devices:\n  Vulkan0: " + mi50VulkanName + " (32752 MiB, 32752 MiB free)\n  Vulkan1: " + mi50VulkanName + " (32752 MiB, 32752 MiB free)\n", nil
	}
	t.Cleanup(func() { admissionListing = savedListing })

	displays := sysfsDisplays(t, root, nil)
	detected := vulkaninfoMI50Caps(2)
	req := &launchRequest{GPUsFlag: "amd:0,amd:1"}
	if _, err := resolveGPUSelectors(req, detected, displays); err != nil {
		t.Fatal(err)
	}
	be := &backendInfo{Path: "/x/llama-server-vulkan", Tag: "vulkan", Dialect: "vulkan"}
	var calls []string
	caps, _, err := applyVendorSelection(req, be, detected, vendorVulkanListers(mi50Loader(2, false, 20000, 0), &calls))
	if err != nil {
		t.Fatal(err)
	}
	rows, err := buildAdmissionRows(be, caps, displays(), false)
	if err != nil {
		t.Fatal(err)
	}
	if len(rows.devices) != 2 {
		t.Fatalf("rows %s", rows.summary())
	}
	for pos, d := range rows.devices {
		// Both ordinals are charged the fuller card: the admission listing
		// reports no budget, and the cards are indistinguishable.
		if !d.FreeOK || d.FreeMB != synthAMDT-20000 || d.PCI != mi50Address(pos) || d.Vendor != "amd" || d.Row != "Vulkan"+strconv.Itoa(pos) {
			t.Fatalf("row %d: %+v (%s)", pos, d, rows.summary())
		}
	}
	// A whole-heap listing is not a reading; sysfs is.
	if s := rows.summary(); !strings.Contains(s, "sysfs=12768") || !strings.Contains(s, "no memory budget") {
		t.Fatalf("summary %s", s)
	}
}

// The two cards of an AMD selection plan as the launch's devices 0 and 1:
// a two-entry split, -ot and --device names in the backend's dialect, never
// a detected index, on both an AMD-only host and beside NVIDIA cards.
func TestPlanLaunchTwoAMDCards(t *testing.T) {
	launchOrderTestEnv(t)
	for _, kind := range []string{"dense-large", "moe", "moe/general"} {
		model, planner, _ := strings.Cut(kind, "/")
		for _, withNVIDIA := range []bool{false, true} {
			c := launchOrderCase{goldenPlanCase: goldenPlanCase{name: fmt.Sprintf("amd2/%s/nvidia=%t", kind, withNVIDIA), hw: "mixed3", model: model}}
			launchOrderRunCase(t, c, func(t *testing.T) {
				selectorsOn(t)
				t.Setenv("GGRUN_PLANNER", planner)
				goldenPlanUnsetenv(t, "ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL")
				root := fakeMI50Sysfs(t, 2, withNVIDIA, 0, 0)
				loader := mi50Loader(2, withNVIDIA)
				run := func(dialect string) *launchPlan {
					t.Helper()
					req, m := planLaunchFixture(t, c.hw, c.model, "--gpus", "amd:0,amd:1")
					host, err := planLaunchSilentInventory(req.InventoryPath)
					if err != nil {
						t.Fatal(err)
					}
					req.InventoryPath = ""
					if withNVIDIA {
						host.GPUs = synthTwoNVIDIA().GPUs
					} else {
						host.GPUs = vulkaninfoMI50Caps(2).GPUs
					}
					be := goldenPlanBackend(t, "")
					be.Dialect = dialect
					in := goldenPlanInputs(t, c.name, m, be, nil)
					in.Detect = func() (*detect.Capabilities, error) { return host, nil }
					in.HostDisplays = sysfsDisplays(t, root, nil)
					in.ListVulkan = func(string) ([]listedDevice, error) { return loader.defaultListing(), nil }
					in.ListVulkanUnder = func(_, visible string) (string, error) { return loader.output(visible, true), nil }
					in.ListUnderEnv = func(string, []string) (string, error) { return mi50HIPListing([]int{0, 1}), nil }
					planLaunchCollect(&in)
					plan, planErr := planLaunch(req, in)
					if planErr != nil || plan == nil || plan.Refusal != nil {
						t.Fatalf("%s plan failed: %+v %+v", dialect, planErr, plan)
					}
					if len(plan.Caps.GPUs) != map[bool]int{false: 2, true: 4}[withNVIDIA] {
						t.Fatalf("%s caps %+v", dialect, plan.Caps.GPUs)
					}
					return plan
				}
				for _, dialect := range []string{"vulkan", "llama"} {
					plan := run(dialect)
					argv := strings.Join(plan.ServerArgv, " ")
					t.Logf("%s %s: %s %s", dialect, model, plan.EnvPrefix, argv)
					prefix, other := "Vulkan", "ROCm"
					if dialect == "llama" {
						prefix, other = "ROCm", "Vulkan"
					}
					if strings.Contains(argv, "CUDA") || strings.Contains(argv, other) {
						t.Fatalf("%s argv names another dialect: %s", dialect, argv)
					}
					for _, m := range regexp.MustCompile(`(Vulkan|ROCm)(\d+)`).FindAllStringSubmatch(argv, -1) {
						if m[2] != "0" && m[2] != "1" {
							t.Fatalf("%s argv names device %s: %s", dialect, m[0], argv)
						}
					}
					split := ""
					for i, a := range plan.ServerArgv {
						if (a == "--tensor-split" || a == "-ts") && i+1 < len(plan.ServerArgv) {
							split = plan.ServerArgv[i+1]
						}
					}
					if split != "" && len(strings.Split(split, ",")) != 2 {
						t.Fatalf("%s split %q over two cards: %s", dialect, split, argv)
					}
					if planner == "general" && !strings.Contains(argv, "="+prefix+"0") && !strings.Contains(argv, "="+prefix+"1") {
						t.Fatalf("%s MoE argv places no expert on a card: %s", dialect, argv)
					}
					if kind == "moe" && !strings.Contains(argv, "--device "+prefix+"0,"+prefix+"1 ") {
						t.Fatalf("%s MoE argv does not name its cards: %s", dialect, argv)
					}
					if model == "dense-large" && split == "" {
						t.Fatalf("%s dense-large (larger than one card) has no split: %s", dialect, argv)
					}
					wantVis := "GGML_VK_VISIBLE_DEVICES=1,2"
					if withNVIDIA {
						wantVis = "GGML_VK_VISIBLE_DEVICES=2,3"
					}
					if dialect == "llama" {
						wantVis = rocmVisibleDevicesKey + "=GPU-" + mi50KFDID(0) + ",GPU-" + mi50KFDID(1)
					}
					if plan.EnvPrefix != wantVis {
						t.Fatalf("%s env %q, want %q", dialect, plan.EnvPrefix, wantVis)
					}
				}
			})
		}
	}
}

// One of two identical cards: amd:0 and amd:1 plan the same shape but their
// hardware identities (and so calibration and verified-config keys) differ by
// the card's PCI address.
func TestTwinSelectionsKeepSeparateIdentities(t *testing.T) {
	selectorsOn(t)
	root := fakeMI50Sysfs(t, 2, true)
	displays := sysfsDisplays(t, root, nil)
	identity := func(flag string) (string, string) {
		t.Helper()
		req := &launchRequest{GPUsFlag: flag}
		if _, err := resolveGPUSelectors(req, synthTwoNVIDIA(), displays); err != nil {
			t.Fatal(err)
		}
		var calls []string
		caps, _, err := applyVendorSelection(req, &backendInfo{Path: "/x/llama-server-vulkan", Dialect: "vulkan"}, synthTwoNVIDIA(), vendorVulkanListers(mi50Loader(2, true), &calls))
		if err != nil {
			t.Fatal(err)
		}
		return placement.SpecHardwareIdentity(caps), req.GPUsFlag
	}
	a, flagA := identity("amd:0")
	b, flagB := identity("amd:1")
	if flagA != "2" || flagB != "2" {
		t.Fatalf("flags %q %q", flagA, flagB)
	}
	if a == b {
		t.Fatal("two different cards share one hardware identity")
	}
}

// resolveMI50Selection resolves flag on an AMD-only host of n identical cards
// (usedMB[k] in use on card k) and applies it to listers' Vulkan backend.
func resolveMI50Selection(t *testing.T, root, flag string, n int, loader fakeVulkanLoader, calls *[]string) (*launchRequest, *detect.Capabilities, error) {
	t.Helper()
	detected := vulkaninfoMI50Caps(n)
	req := &launchRequest{GPUsFlag: flag}
	if _, err := resolveGPUSelectors(req, detected, sysfsDisplays(t, root, nil)); err != nil {
		t.Fatal(err)
	}
	be := &backendInfo{Path: "/x/llama-server-vulkan", Tag: "vulkan", Dialect: "vulkan"}
	caps, _, err := applyVendorSelection(req, be, detected, vendorVulkanListers(loader, calls))
	return req, caps, err
}

// Several identical cards in the inventory and a different number in the
// Vulkan listing (one hidden from Vulkan) leave every ordinal unknown, even
// when the listing holds a single candidate: refused before a card is picked
// and before any listing under a visibility list. Equal counts still launch.
func TestAMDSelectionRefusesTwinCountMismatch(t *testing.T) {
	selectorsOn(t)
	root := fakeMI50Sysfs(t, 2, false)
	var calls []string
	_, _, err := resolveMI50Selection(t, root, "amd:0", 2, mi50Loader(1, false), &calls)
	if err == nil || !strings.Contains(err.Error(), "matches 1 Vulkan device(s) by name and total") ||
		!strings.Contains(err.Error(), "the PCI inventory has 2 such card(s)") || !strings.Contains(err.Error(), "ambiguous") || len(calls) != 0 {
		t.Fatalf("one candidate, two twins: %v, listings %q", err, calls)
	}
	// Two listed, one of two selected: the same card count, so it launches.
	req, _, err := resolveMI50Selection(t, root, "amd:1", 2, mi50Loader(2, false), &calls)
	if err != nil || req.vendorSelection.VisValue != "2" {
		t.Fatalf("equal counts: %v %+v", err, req.vendorSelection)
	}
	// One card in the inventory and in the listing: no twin, no pairing.
	req, _, err = resolveMI50Selection(t, fakeMI50Sysfs(t, 1, false), "amd:0", 1, mi50Loader(1, false), &calls)
	if err != nil || req.vendorSelection.VisValue != "1" {
		t.Fatalf("single card: %v %+v", err, req.vendorSelection)
	}
}

// A twin whose memory cannot be read (runtime-suspended) is not counted among
// the twins; the refusal names it and how to bring it back instead of
// reporting a count that is short by one.
func TestAMDSelectionNamesUnreadableTwin(t *testing.T) {
	selectorsOn(t)
	root := fakeMI50Sysfs(t, 2, false)
	suspended := mi50Address(1)
	writeSysfs(t, filepath.Join(root, "sys", "bus", "pci", "devices", suspended), filepath.Join("power", "runtime_status"), "suspended")
	var calls []string
	_, _, err := resolveMI50Selection(t, root, "amd:0", 2, mi50Loader(2, false), &calls)
	if err == nil {
		t.Fatal("two listed cards, one readable twin: launched")
	}
	for _, want := range []string{"the PCI inventory has 1 such card(s) and 1 more of the same model that could not be read", suspended + ": not read: the card is runtime-suspended", "power/control", "ambiguous"} {
		if !strings.Contains(err.Error(), want) {
			t.Fatalf("refusal lacks %q: %v", want, err)
		}
	}
}

// Selecting both twins runs the proof listing once, not once per twin, and
// both read the one result.
func TestAMDSelectionProvesTwinGroupOnce(t *testing.T) {
	selectorsOn(t)
	root := fakeMI50Sysfs(t, 2, false, 300, 20000)
	loader := mi50Loader(2, false, 300, 20000)
	detected := vulkaninfoMI50Caps(2)
	req := &launchRequest{GPUsFlag: "amd:0,amd:1"}
	if _, err := resolveGPUSelectors(req, detected, sysfsDisplays(t, root, nil)); err != nil {
		t.Fatal(err)
	}
	var cached, fresh []string
	listers := vendorVulkanListers(loader, &cached)
	listers.ListVulkanFresh = func(_, visible string) (string, error) {
		fresh = append(fresh, visible)
		return loader.output(visible, true), nil
	}
	be := &backendInfo{Path: "/x/llama-server-vulkan", Tag: "vulkan", Dialect: "vulkan"}
	caps, _, err := applyVendorSelection(req, be, detected, listers)
	if err != nil {
		t.Fatal(err)
	}
	if len(fresh) != 1 || fresh[0] != "1,2" {
		t.Fatalf("fresh proof listings %q, want one under 1,2", fresh)
	}
	if caps.GPUs[0].VRAMUsedMB != 300 || caps.GPUs[1].VRAMUsedMB != 20000 {
		t.Fatalf("planned uses %d and %d, want each twin's own", caps.GPUs[0].VRAMUsedMB, caps.GPUs[1].VRAMUsedMB)
	}
}

// A budget figure that is not a budget (free above the total) proves nothing,
// even when the other twin's figure fits: the idle twin's "use" would read as
// negative and pass the tolerance, lowering the charge of a card whose
// ordinal was never shown.
func TestAMDSelectionTwinProofRejectsFreeAboveTotal(t *testing.T) {
	selectorsOn(t)
	root := fakeMI50Sysfs(t, 2, false, 300, 20000)
	loader := mi50Loader(2, false, 300, 20000)
	var calls []string
	_, caps, err := resolveMI50Selection(t, root, "amd:0", 2, loader, &calls)
	if err != nil || caps.GPUs[0].VRAMUsedMB != 300 {
		t.Fatalf("honest budget: %v, planned %+v", err, caps)
	}
	loader.devices[1].usedMB = -300 // free = total + 200
	_, caps, err = resolveMI50Selection(t, root, "amd:0", 2, loader, &calls)
	if err != nil || caps.GPUs[0].VRAMUsedMB != 20000 {
		t.Fatalf("free above total: %v, planned %+v, want the fuller twin's 20000", err, caps)
	}
}

// Twins of one device id and total whose Vulkan names and listed totals
// differ (another vBIOS names the card "AMD Radeon Graphics", and a card with
// a partial CPU-visible window lists the sum of its two device-local heaps)
// beside an NVIDIA card: still twins, paired in PCI order, charged at the
// fullest twin until the proof listing shows each one's own use.
func TestAMDSelectionPairsTwinsOfDifferentVulkanNames(t *testing.T) {
	selectorsOn(t)
	for _, tc := range []struct {
		used         []int
		wantPlanned1 int
	}{
		{[]int{900, 20}, 900}, // uses within the tolerance: unproven, fullest charged
		{[]int{3300, 20}, 20}, // distinct uses: the proof listing gives each its own
	} {
		root := fakeMI50Sysfs(t, 2, true, tc.used...)
		loader := mi50Loader(2, true, tc.used...)
		loader.devices[3].name, loader.devices[3].totalMB = "AMD Radeon Graphics (RADV VEGA20)", 32768
		req := &launchRequest{GPUsFlag: "amd:1"}
		if _, err := resolveGPUSelectors(req, synthTwoNVIDIA(), sysfsDisplays(t, root, nil)); err != nil {
			t.Fatal(err)
		}
		var calls []string
		caps, _, err := applyVendorSelection(req, vulkanTestBackend(), synthTwoNVIDIA(), vendorVulkanListers(loader, &calls))
		if err != nil {
			t.Fatalf("uses %v: %v", tc.used, err)
		}
		d := req.vendorSelection.Devices[0]
		if d.Display.Address != mi50Address(1) || d.Name != "AMD Radeon Graphics (RADV VEGA20)" || len(d.Twins) != 2 {
			t.Fatalf("uses %v: amd:1 paired with %s %q, %d twins", tc.used, d.Display.Address, d.Name, len(d.Twins))
		}
		if got := caps.GPUs[len(caps.GPUs)-1].VRAMUsedMB; got != tc.wantPlanned1 {
			t.Fatalf("uses %v: planned use %d MiB, want %d", tc.used, got, tc.wantPlanned1)
		}
	}
}

// Twins whose uses differ by less than twice the tolerance prove nothing: a
// swapped listing could put each ordinal within the tolerance of both, and
// the plan would charge a card at the emptier twin's use.
func TestAMDSelectionTwinProofNeedsTwiceTheTolerance(t *testing.T) {
	selectorsOn(t)
	root := fakeMI50Sysfs(t, 2, false, 0, 1100)
	loader := mi50Loader(2, false, 1000, 0) // swapped: ordinal 0 reads 1000, ordinal 1 reads 100
	var calls []string
	_, caps, err := resolveMI50Selection(t, root, "amd:0", 2, loader, &calls)
	if err != nil || caps.GPUs[0].VRAMUsedMB != 1100 {
		t.Fatalf("swapped listing within the tolerance: %v, planned %+v, want the fuller twin's 1100", err, caps)
	}
}

// mi50ListedUse sets the use card position k of loader's listing shows
// (the listing adds its usual 100 MiB to usedMB).
func mi50ListedUse(loader fakeVulkanLoader, k, usedMB int) {
	loader.devices[1+k].usedMB = usedMB - 100
}

// With three or more twins one far-off twin satisfies the proof's distinct
// uses, so two twins within twice the tolerance of each other can still pass
// swapped: each ordinal reads within the tolerance of its paired twin. The
// plan charges each twin at the fullest use among the twins the proof cannot
// tell from it, so a swap between them is never under-charged; twins it does
// tell apart (an idle card beside a busy one) keep their own use, and with
// two twins nothing changes.
func TestAMDSelectionTwinProofChargesNearEqualTwins(t *testing.T) {
	selectorsOn(t)
	for _, tc := range []struct {
		name   string
		used   []int // amdgpu use per card, PCI order
		listed []int // use the listing shows per ordinal; nil = used
		flag   string
		want   []int // planned use per selected card
	}{
		// Two twins: as before.
		{"two distinct", []int{300, 20000}, nil, "amd:0", []int{300}},
		{"two distinct, busy", []int{300, 20000}, nil, "amd:1", []int{20000}},
		{"two near-equal", []int{900, 20}, nil, "amd:1", []int{900}},
		// Three twins: cards 0 and 1 swapped in the Vulkan order, each
		// listing 1024 MiB from its true use (within the tolerance), so the
		// proof passes; card 0 would be planned at 0 MiB on a card holding 2048.
		{"three, swap passes the proof", []int{0, 2048, 20000}, []int{1024, 1024, 20000}, "amd:0", []int{2048}},
		{"three, swap, other twin", []int{0, 2048, 20000}, []int{1024, 1024, 20000}, "amd:1", []int{2048}},
		{"three, busy twin keeps its own", []int{0, 2048, 20000}, []int{1024, 1024, 20000}, "amd:2", []int{20000}},
		{"three idle", []int{20, 30, 10}, nil, "amd:0,amd:1,amd:2", []int{30, 30, 30}},
		{"three, idle beside busy", []int{20, 30, 20000}, nil, "amd:0,amd:1", []int{30, 30}},
		// Six twins: one busy, five idle: the idle ones stay charged at idle.
		{"six, one busy", []int{20000, 10, 40, 20, 0, 30}, nil, "amd:1,amd:2,amd:3", []int{40, 40, 40}},
		{"six idle", []int{10, 40, 20, 0, 30, 5}, nil, "amd:4", []int{40}},
		// Six twins, two used near-equally (900 MiB apart): both at the
		// fuller, the idle ones and the busy one at their own.
		{"six, near-equal pair", []int{20000, 0, 0, 9000, 9900, 0}, nil, "amd:1,amd:3,amd:4", []int{0, 9900, 9900}},
		// A chain: each twin at the fullest within twice the tolerance of it.
		{"six, chain", []int{0, 1500, 3000, 20000, 25000, 30000}, nil, "amd:0,amd:1,amd:2", []int{1500, 3000, 3000}},
	} {
		n := len(tc.used)
		root := fakeMI50Sysfs(t, n, false, tc.used...)
		loader := mi50Loader(n, false, tc.used...)
		for k, u := range tc.listed {
			mi50ListedUse(loader, k, u)
		}
		var calls []string
		req, caps, err := resolveMI50Selection(t, root, tc.flag, n, loader, &calls)
		if err != nil {
			t.Fatalf("%s: %v", tc.name, err)
		}
		if len(caps.GPUs) != len(tc.want) {
			t.Fatalf("%s: %d GPUs, want %d", tc.name, len(caps.GPUs), len(tc.want))
		}
		for k, g := range caps.GPUs {
			if g.VRAMUsedMB != tc.want[k] {
				t.Fatalf("%s: %s (%s) planned at %d MiB, want %d", tc.name, req.vendorSelection.Devices[k].Token, g.PCIBusID, g.VRAMUsedMB, tc.want[k])
			}
		}
	}
}

// End to end through the gated admission: the swapped near-equal twin of the
// three-twin case is admitted against the fuller twin's use, not against the
// listing's 1024 MiB figure for the emptier one.
func TestAMDAdmissionChargesNearEqualTwinAtFullest(t *testing.T) {
	selectorsOn(t)
	used := []int{0, 2048, 20000}
	root := fakeMI50Sysfs(t, 3, false, used...)
	saved := amdgpuSysfsRoot
	amdgpuSysfsRoot = root
	t.Cleanup(func() { amdgpuSysfsRoot = saved })
	savedListing := admissionListing
	// Ordinal 0 is card 1 (2048 MiB used), listed 1024 MiB under its use.
	admissionListing = func(string) (string, error) {
		return "Available devices:\n  Vulkan0: " + mi50VulkanName + " (32752 MiB, 31728 MiB free)\n", nil
	}
	t.Cleanup(func() { admissionListing = savedListing })
	loader := mi50Loader(3, false, used...)
	mi50ListedUse(loader, 0, 1024)
	mi50ListedUse(loader, 1, 1024)
	var calls []string
	req, caps, err := resolveMI50Selection(t, root, "amd:0", 3, loader, &calls)
	if err != nil {
		t.Fatal(err)
	}
	if !req.vendorSelection.Devices[0].TwinOrderProven {
		t.Fatal("the case needs a passing proof")
	}
	rows, err := buildAdmissionRows(&backendInfo{Path: "/x/llama-server-vulkan", Tag: "vulkan", Dialect: "vulkan"}, caps, sysfsDisplays(t, root, nil)(), false)
	if err != nil {
		t.Fatal(err)
	}
	if len(rows.devices) != 1 || !rows.devices[0].FreeOK || rows.devices[0].FreeMB != synthAMDT-2048 {
		t.Fatalf("admitted %s, want %d MiB free", rows.summary(), synthAMDT-2048)
	}
}

// Paths the near-equal charge must not reach: a card with no identical twin
// (another device id, near-equal use), HIP (each twin named by its KFD id,
// near-equal uses) and a launch with no AMD selection (CUDA's numeric
// --gpus), which keeps its caps untouched.
func TestNearEqualTwinChargeLeavesOtherPathsAlone(t *testing.T) {
	selectorsOn(t)
	own := detect.PCIDisplay{Address: mi50Address(0), DeviceID: "0x66a1", VRAMUsedMB: 100}
	other := detect.PCIDisplay{Address: mi50Address(1), DeviceID: "0x738c", VRAMUsedMB: 1500}
	if got := vulkanPlannedUsedMB(vendorDevice{Display: own, Twins: amdTwins(own, []detect.PCIDisplay{own, other})}); got != 100 {
		t.Fatalf("distinct card beside a near-equal one planned at %d MiB, want its own 100", got)
	}

	used := []int{0, 900, 20000}
	root := fakeMI50Sysfs(t, 3, false, used...)
	req := &launchRequest{GPUsFlag: "amd:0"}
	if _, err := resolveGPUSelectors(req, vulkaninfoMI50Caps(3), sysfsDisplays(t, root, nil)); err != nil {
		t.Fatal(err)
	}
	hip := vendorListers{ListUnderEnv: func(string, []string) (string, error) { return mi50HIPListing([]int{0}), nil }, Environ: func() []string { return nil }}
	caps, _, err := applyVendorSelection(req, &backendInfo{Path: "/x/llama-server", Dialect: "llama"}, vulkaninfoMI50Caps(3), hip)
	if err != nil || req.vendorSelection.Dialect != "rocm" || caps.GPUs[len(caps.GPUs)-1].VRAMUsedMB != 0 {
		t.Fatalf("HIP near-equal twin: %v %+v", err, caps)
	}

	nv := synthTwoNVIDIA()
	got, note, err := applyVendorSelection(&launchRequest{GPUsFlag: "0,1"}, &backendInfo{Path: "/x/llama-server", Dialect: "cuda"}, nv, vendorListers{})
	if err != nil || got != nv || note != "" {
		t.Fatalf("numeric CUDA launch: caps changed (%v, %q)", err, note)
	}
}
