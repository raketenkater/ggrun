package placement

import (
	"reflect"
	"strings"
	"testing"

	"github.com/raketenkater/ggrun/pkg/detect"
)

// A backend that names its devices "Vulkan<n>" or "ROCm<n>" has its compute
// buffers read by its own ordinal; host rows are not devices, and the CUDA
// reader neither reads nor changes for them.
func TestParseComputeBuffersByDevice(t *testing.T) {
	log := strings.Join([]string{
		"sched_reserve:    Vulkan0 compute buffer size =  2554.99 MiB",
		"sched_reserve:    Vulkan1 compute buffer size =   404.01 MiB",
		"sched_reserve:   Vulkan10 compute buffer size =    12.00 MiB",
		"sched_reserve: Vulkan_Host compute buffer size =   360.26 MiB",
		"llama_kv_cache:    Vulkan0 KV buffer size =  2304.00 MiB",
		"common_memory_breakdown_print: |   - Vulkan2 (Test GPU) | 32768 = 9000 + ( 23000 =  22291 +      0 +     404) +       0 |",
	}, "\n")
	want := map[int]int{0: 2555, 1: 404, 2: 404, 10: 12}
	if got := ParseComputeBuffersByDevice(log, "Vulkan"); !reflect.DeepEqual(got, want) {
		t.Fatalf("Vulkan rows = %v, want %v", got, want)
	}
	if got := ParseComputeBuffersByGPU(log); len(got) != 0 {
		t.Fatalf("the CUDA reader read Vulkan rows: %v", got)
	}
	rocm := strings.ReplaceAll(log, "Vulkan", "ROCm")
	if got := ParseComputeBuffersByDevice(rocm, "ROCm"); !reflect.DeepEqual(got, want) {
		t.Fatalf("ROCm rows = %v, want %v", got, want)
	}
	if got := ParseComputeBuffersByDevice(log, ""); len(got) != 0 {
		t.Fatalf("an empty prefix read rows: %v", got)
	}
}

// The CUDA reader is the prefix reader at "CUDA", with the breakdown pattern
// it always had.
func TestCUDAComputeBufferReaderUnchanged(t *testing.T) {
	const before = `CUDA([0-9]+).*?\(\s*-?[0-9]+\s*=\s*-?[0-9]+\s*\+\s*-?[0-9]+\s*\+\s*([0-9]+)\s*\)`
	if got := memoryBreakdownComputePattern.String(); got != before {
		t.Fatalf("CUDA breakdown pattern %q, want %q", got, before)
	}
	log := strings.Join([]string{
		"llama: CUDA0 compute buffer size = 800.40 MiB",
		"llama: CUDA_Host compute buffer size = 99.00 MiB",
		"common_memory_breakdown_print: |   - CUDA1 (Test GPU) | 11909 = 11790 + (  5244 =   5032 +      13 +     197) +       -5125 |",
	}, "\n")
	if got, want := ParseComputeBuffersByGPU(log), ParseComputeBuffersByDevice(log, "CUDA"); !reflect.DeepEqual(got, want) || got[0] != 800 || got[1] != 197 || len(got) != 2 {
		t.Fatalf("CUDA reader %v, prefix reader %v", got, want)
	}
}

// A launch records which cards owned no layers next to their compute rows.
// The role follows the value the merge keeps, and writers that only carry the
// stored rows through (runtime growth, its clear) leave it alone.
func TestComputeRowRoleFollowsTheKeptValue(t *testing.T) {
	dir := t.TempDir()
	model := &ModelProfile{Path: "models/Role-Model.gguf", Basename: "Role-Model", NumLayers: 48, HiddenSize: 2560}
	gpus := []detect.GPU{{Index: 0, VRAMTotalMB: 24576}, {Index: 1, VRAMTotalMB: 32768}, {Index: 2, VRAMTotalMB: 32768}}
	launch := func(compute map[int]int, nonOwner map[int]bool) {
		t.Helper()
		if err := writeProbeCacheForModel(dir, model, 32768, 2048, "q5_1", "gpu", "llama", gpus, 1, compute, nil, nil, 0,
			probeMeasurements{ComputeBufEvidence: "live-allocated", ComputeNonOwner: launchRoles(compute, nonOwner)}); err != nil {
			t.Fatal(err)
		}
	}
	roles := func() map[int]bool {
		t.Helper()
		pc := loadProbeCache(dir, model, 32768, 2048, "q5_1", "gpu", "llama", gpus, 1)
		if pc == nil {
			t.Fatal("no probe recorded")
		}
		return pc.ComputeBufNonOwnerByGPU
	}

	launch(map[int]int{0: 2555, 1: 404, 2: 404}, map[int]bool{1: true, 2: true})
	if got, want := roles(), map[int]bool{1: true, 2: true}; !reflect.DeepEqual(got, want) {
		t.Fatalf("recorded roles %v, want %v", got, want)
	}
	if err := RecordRuntimeGraphGrowth(dir, model, 32768, 2048, "q5_1", "gpu", "llama", gpus, 1, map[int]int{0: 300}); err != nil {
		t.Fatal(err)
	}
	if err := ClearRuntimeGraphGrowth(dir, model, 32768, 2048, "q5_1", "gpu", "llama", gpus, 1); err != nil {
		t.Fatal(err)
	}
	if got, want := roles(), map[int]bool{1: true, 2: true}; !reflect.DeepEqual(got, want) {
		t.Fatalf("roles after pass-through writes %v, want %v", got, want)
	}
	// Card 1 now owns layers and reserves more: the owner row wins, with its role.
	launch(map[int]int{0: 2555, 1: 2400, 2: 404}, map[int]bool{2: true})
	if got, want := roles(), map[int]bool{2: true}; !reflect.DeepEqual(got, want) {
		t.Fatalf("roles after an owner launch %v, want %v", got, want)
	}
	// A later expert-only launch of card 1 loses the merge and must not relabel
	// the owner row it lost to.
	launch(map[int]int{0: 2555, 1: 404, 2: 404}, map[int]bool{1: true, 2: true})
	if got, want := roles(), map[int]bool{2: true}; !reflect.DeepEqual(got, want) {
		t.Fatalf("roles after a smaller expert-only launch %v, want %v", got, want)
	}
	// A launch that does not know roles records rows without one.
	launch(map[int]int{2: 900}, nil)
	if got, want := roles(), map[int]bool{}; !reflect.DeepEqual(got, want) {
		t.Fatalf("roles after a role-less launch %v, want %v", got, want)
	}
}

// The cards a strategy gives no layers to.
func TestNonOwnerComputeGPUs(t *testing.T) {
	gpus := []detect.GPU{{Index: 4}, {Index: 7}, {Index: 9}}
	for _, tc := range []struct {
		name string
		s    *Strategy
		want map[int]bool
	}{
		{"zero split share", &Strategy{Type: MoEOffload, TensorSplit: []float64{0.4, 0.6, 0}}, map[int]bool{9: true}},
		{"short split", &Strategy{Type: MoEOffload, TensorSplit: []float64{1}}, map[int]bool{7: true, 9: true}},
		{"no split", &Strategy{Type: MoEOffload}, map[int]bool{}},
		{"ledger expert-only", &Strategy{Type: MoEOffload, TensorSplit: []float64{0.5, 0.5, 0}, VRAMLedger: []GPULedgerEntry{{GPU: 7, ExpertOnly: true}}}, map[int]bool{7: true, 9: true}},
		{"single GPU", &Strategy{Type: SingleGPU, MainGPU: 7}, map[int]bool{4: true, 9: true}},
		{"cpu only", &Strategy{Type: CPUOnly}, map[int]bool{}},
	} {
		if got := NonOwnerComputeGPUs(tc.s, gpus); !reflect.DeepEqual(got, tc.want) {
			t.Errorf("%s: %v, want %v", tc.name, got, tc.want)
		}
	}
}

// A VRAM margin changes what a plan may use, not which cards it runs on: probe
// evidence is keyed by the cards' own totals, a probe filed under the older
// margin-reduced key is still read, and saved plans keep the margin in their key.
func TestVRAMMarginKeepsEvidenceKeys(t *testing.T) {
	dir := t.TempDir()
	model := &ModelProfile{Path: "/m/moe.gguf", Basename: "moe", NumLayers: 4, NumExperts: 8, EmbeddingLength: 1024}
	raw := &detect.Capabilities{GPUs: []detect.GPU{
		{Index: 0, Name: "gpu-a", VRAMTotalMB: 24576, PCIBusID: "0000:0a:00.0", BandwidthMBps: 15760},
		{Index: 1, Name: "gpu-b", VRAMTotalMB: 32768, PCIBusID: "0000:0c:00.0", BandwidthMBps: 15760},
	}}
	margin := detect.ApplyVRAMHeadroom(raw, 4096)
	legacy := append([]detect.GPU(nil), margin.GPUs...)
	for i := range legacy {
		legacy[i].VRAMHeldBackMB = 0
	}
	if legacy[0].VRAMTotalMB == raw.GPUs[0].VRAMTotalMB {
		t.Fatal("premise: the margin did not reduce the totals")
	}
	probe := func(gpus []detect.GPU) string {
		return probeCachePath(dir, model, 8192, 512, "q8_0", "gpu", "llama", gpus, 0)
	}
	place := func(gpus []detect.GPU) string {
		return PlacementCachePathFor(dir, model, 8192, 512, "q8_0", "gpu", "llama", gpus, 1, "", false)
	}
	if probe(margin.GPUs) != probe(raw.GPUs) {
		t.Fatal("a margin moved the probe key off the cards' own totals")
	}
	if probe(legacy) == probe(raw.GPUs) {
		t.Fatal("premise: the margin-reduced key equals the card key")
	}
	if place(margin.GPUs) != place(legacy) || place(margin.GPUs) == place(raw.GPUs) {
		t.Fatal("a saved plan's key no longer carries the margin it was made under")
	}

	if err := writeProbeCacheForModel(dir, model, 8192, 512, "q8_0", "gpu", "llama", legacy, 0, map[int]int{0: 700}, nil, nil, 0); err != nil {
		t.Fatal(err)
	}
	if pc := loadProbeCache(dir, model, 8192, 512, "q8_0", "gpu", "llama", margin.GPUs, 0); pc == nil || pc.ComputeBufByGPU[0] != 700 {
		t.Fatalf("a probe under the margin-reduced key was lost: %+v", pc)
	}
	if pc := loadProbeCache(dir, model, 8192, 512, "q8_0", "gpu", "llama", raw.GPUs, 0); pc != nil {
		t.Fatalf("a plan without the margin read the margin-keyed probe: %+v", pc)
	}
	if err := writeProbeCacheForModel(dir, model, 8192, 512, "q8_0", "gpu", "llama", raw.GPUs, 0, map[int]int{0: 900}, nil, nil, 0); err != nil {
		t.Fatal(err)
	}
	if pc := loadProbeCache(dir, model, 8192, 512, "q8_0", "gpu", "llama", margin.GPUs, 0); pc == nil || pc.ComputeBufByGPU[0] != 900 {
		t.Fatalf("the card-keyed probe does not win over the margin-keyed one: %+v", pc)
	}
}

// The ledger charges a card measured without layers the largest measured
// graph once a plan gives it layers, and keeps that graph unmeasured; while
// the card stays expert-only its own row stands.
func TestLedgerChargesANonOwnerRowAsOwnerWhenGivenLayers(t *testing.T) {
	dir := t.TempDir()
	model := &ModelProfile{Path: "models/Ledger-Model.gguf", Basename: "Ledger-Model", NumLayers: 48, HiddenSize: 2560, IsMoE: true, TotalSizeMB: 30000}
	gpus := []detect.GPU{{Index: 0, VRAMTotalMB: 32768}, {Index: 1, VRAMTotalMB: 32768}, {Index: 2, VRAMTotalMB: 32768}}
	compute := map[int]int{0: 900, 1: 300, 2: 900}
	if err := writeProbeCacheForModel(dir, model, 32768, 2048, "q5_1", "gpu", "llama", gpus, 1, compute, nil, nil, 0,
		probeMeasurements{ComputeBufEvidence: "live-allocated", ComputeNonOwner: launchRoles(compute, map[int]bool{1: true})}); err != nil {
		t.Fatal(err)
	}
	caps := &detect.Capabilities{GPUs: gpus, RAM: detect.RAMInfo{TotalMB: 131072, FreeMB: 131072}, CPU: detect.CPUInfo{Cores: 16}}
	opts := Options{CacheDir: dir, BackendTag: "llama", BackendCacheTag: "llama", RequireMeasuredBuffers: true}
	plan := func(split []float64, ledger []GPULedgerEntry) *Strategy {
		return &Strategy{Type: MoEOffload, ContextSize: 32768, UBatchSize: 2048, KVQuality: "q5_1", KVPlacement: "gpu",
			Parallel: 1, TensorSplit: split, VRAMLedger: ledger}
	}
	device := func(l ResourceLedger) DeviceResourceLedger {
		for _, d := range l.Devices {
			if d.GPU == 1 {
				return d
			}
		}
		t.Fatal("no ledger row for card 1")
		return DeviceResourceLedger{}
	}
	missing := func(l ResourceLedger) bool {
		for _, g := range l.MissingComputeGPUs {
			if g == 1 {
				return true
			}
		}
		return false
	}

	owner := BuildResourceLedger(caps, model, plan([]float64{0.4, 0.3, 0.3}, nil), opts)
	expert := BuildResourceLedger(caps, model, plan([]float64{0.5, 0, 0.5}, []GPULedgerEntry{{GPU: 1, ExpertLayers: 3, ExpertOnly: true}}), opts)
	if !missing(owner) {
		t.Errorf("card 1 given layers counts its expert-only row as measured")
	}
	if missing(expert) {
		t.Errorf("card 1 kept expert-only lost its own measured row")
	}
	if device(owner).GraphMB-device(expert).GraphMB != 900-300 {
		t.Errorf("card 1 graph: %d as owner, %d as expert-only; want the owner charged 900 and the expert card 300",
			device(owner).GraphMB, device(expert).GraphMB)
	}
}

// Without RequireMeasuredBuffers the ledger adds the cold estimate for a card
// whose own graph is unmeasured. It never lowers a larger measured charge the
// card already borrowed, and still raises a smaller one.
func TestLedgerEstimateNeverLowersAMeasuredCharge(t *testing.T) {
	model := &ModelProfile{Path: "models/Ledger-Model.gguf", Basename: "Ledger-Model", NumLayers: 48, HiddenSize: 2560, IsMoE: true, TotalSizeMB: 30000}
	gpus := []detect.GPU{{Index: 0, VRAMTotalMB: 32768}, {Index: 1, VRAMTotalMB: 32768}}
	caps := &detect.Capabilities{GPUs: gpus, RAM: detect.RAMInfo{TotalMB: 131072, FreeMB: 131072}, CPU: detect.CPUInfo{Cores: 16}}
	estimate := firstLaunchComputeBufMBForGPUParallelAtContext(model, 2048, 1, 32768, 0, nil)
	for name, measured := range map[string]int{"larger": estimate + 2000, "smaller": estimate / 2} {
		dir := t.TempDir()
		compute := map[int]int{0: measured, 1: 300}
		if err := writeProbeCacheForModel(dir, model, 32768, 2048, "q5_1", "gpu", "llama", gpus, 1, compute, nil, nil, 0,
			probeMeasurements{ComputeBufEvidence: "live-allocated", ComputeNonOwner: launchRoles(compute, map[int]bool{1: true})}); err != nil {
			t.Fatal(err)
		}
		s := &Strategy{Type: MoEOffload, ContextSize: 32768, UBatchSize: 2048, KVQuality: "q5_1", KVPlacement: "gpu",
			Parallel: 1, TensorSplit: []float64{0.5, 0.5}}
		ledger := BuildResourceLedger(caps, model, s, Options{CacheDir: dir, BackendTag: "llama", BackendCacheTag: "llama"})
		overhead := PlanningCUDAOverheadByGPU(dir, gpus)[1]
		if got, want := ledger.Devices[1].GraphMB-overhead, max(measured, estimate); got != want {
			t.Errorf("%s measured row (%d MiB, estimate %d): card 1 charged %d MiB of graph, want %d", name, measured, estimate, got, want)
		}
		if len(ledger.MissingComputeGPUs) != 0 {
			t.Errorf("%s: cards %v still count as unpriced", name, ledger.MissingComputeGPUs)
		}
	}
}
