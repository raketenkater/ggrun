package main

import (
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"slices"
	"strings"
	"testing"

	"github.com/raketenkater/ggrun/pkg/config"
	"github.com/raketenkater/ggrun/pkg/detect"
	"github.com/raketenkater/ggrun/pkg/placement"
)

// Compute buffers a mixed-vendor Vulkan launch measured are recorded for the
// cards its log rows name and priced by the next plan, which no longer charges
// the cold estimate. A measurement is never read across device dialects.

// readbackMeasured is what testdata/vulkan_mixed_launch.txt measured, by GPU.
var readbackMeasured = map[int]int{0: 2555, 1: 404, 2: 404}

// readbackModel is a 48-block MoE whose cold graph estimate at -ub 2048
// (hidden x blocks x 42 B x ubatch) is several times the measured buffers.
func readbackModel(dir string) *placement.ModelProfile {
	const n = 48
	m := &placement.ModelProfile{
		Path: filepath.Join(dir, "moe.gguf"), Basename: "moe", ModelArch: "qwen3moe", QuantType: "IQ4_XS",
		IsMoE: true, NumExperts: 256, ExpertUsedCount: 8,
		CTXTrain: 32768, ContextSize: 32768, NumLayers: n,
		HeadCount: 16, HeadCountKV: 2, KeyLength: 256, ValueLength: 256,
		EmbeddingLength: 2560, HiddenSize: 2560, FeedForwardLength: 9216, ExpertFF: 512, ExpertSharedFF: 512, HasShexp: 1,
		VocabSize: 151936, OutputBytes: 400 << 20, TokenEmbdBytes: 400 << 20,
	}
	for il := 0; il < n; il++ {
		nonExpert, routed, shexp := int64(100<<20), int64(1150<<20), int64(50<<20)
		m.NonExpertLayerBytes = append(m.NonExpertLayerBytes, nonExpert)
		m.RoutedExpertLayerBytes = append(m.RoutedExpertLayerBytes, routed)
		m.ShexpLayerBytes = append(m.ShexpLayerBytes, shexp)
		m.ExpertLayerBytes = append(m.ExpertLayerBytes, routed+shexp)
		m.NonExpertBytes += nonExpert
		m.ExpertBytes += routed + shexp
		m.ShexpBytes += shexp
	}
	m.NonExpertBytes += m.OutputBytes + m.TokenEmbdBytes
	m.SizeBytes = m.NonExpertBytes + m.ExpertBytes
	m.TotalSizeMB = int(m.SizeBytes >> 20)
	return m
}

func readbackCaps() *detect.Capabilities {
	return &detect.Capabilities{
		OS: "linux", Arch: "amd64",
		GPUs: []detect.GPU{
			{Index: 0, Name: "NVIDIA Test GPU 24G", VRAMTotalMB: 24576, VRAMUsedMB: 500, PCIBusID: synthNV0, PCIGen: 3, PCILanes: 16, BandwidthMBps: 15760, Driver: "nvidia"},
			{Index: 1, Name: "AMD Test MI50 (RADV TEST)", VRAMTotalMB: 32768, VRAMUsedMB: 10, PCIBusID: synthAMD, PCIGen: 3, PCILanes: 16, BandwidthMBps: 15760, Driver: "amdgpu"},
			{Index: 2, Name: "AMD Test MI50 (RADV TEST)", VRAMTotalMB: 32768, VRAMUsedMB: 10, PCIBusID: synthAMD2, PCIGen: 3, PCILanes: 16, BandwidthMBps: 15760, Driver: "amdgpu"},
		},
		RAM: detect.RAMInfo{TotalMB: 196608, FreeMB: 160000},
		CPU: detect.CPUInfo{Cores: 14, Threads: 28},
	}
}

// readbackSelection is the mixed selection of readbackCaps, listed out of
// backend order as the selection keeps it.
func readbackSelection() *vendorSelection {
	return &vendorSelection{Mixed: true, Dialect: "vulkan", Devices: []vendorDevice{
		{Row: "Vulkan1", Host: 1, Name: "AMD Test MI50 (RADV TEST)", Display: detect.PCIDisplay{Address: synthAMD, Vendor: "amd"}},
		{Row: "Vulkan0", Host: 0, Name: "NVIDIA Test GPU 24G", Display: detect.PCIDisplay{Address: synthNV0, Vendor: "nvidia"}},
		{Row: "Vulkan2", Host: 2, Name: "AMD Test MI50 (RADV TEST)", Display: detect.PCIDisplay{Address: synthAMD2, Vendor: "amd"}},
	}}
}

func readbackRequest(t *testing.T, modelPath string, sel *vendorSelection) *launchRequest {
	t.Helper()
	req, err := parseLaunchArgs([]string{"--ctx", "fit", "--kv", "gpu", "--kv-quality", "q5_1", "--ubatch-size", "2048", "--spec", "off", modelPath})
	if err != nil {
		t.Fatal(err)
	}
	req.vendorSelection = sel
	return req
}

func readbackLog(t *testing.T) string {
	t.Helper()
	data, err := os.ReadFile(filepath.Join("testdata", "vulkan_mixed_launch.txt"))
	if err != nil {
		t.Fatal(err)
	}
	return string(data)
}

// readbackGate makes the launch the gated mixed-vendor path, so the
// post-launch recorder skips the hardware-keyed CUDA system probes.
func readbackGate(t *testing.T) {
	t.Helper()
	if runtime.GOOS != "linux" {
		t.Skip("the mixed-vendor gate is Linux only")
	}
	t.Setenv("GGRUN_EXPERIMENTAL_AMD", "1")
	saved := hostPCIDisplays
	inv := append(synthInventory(true), detect.PCIDisplay{Address: synthAMD2, Vendor: "amd", Driver: "amdgpu"})
	hostPCIDisplays = func() []detect.PCIDisplay { return inv }
	t.Cleanup(func() { hostPCIDisplays = saved })
}

func readbackPlan(t *testing.T, req *launchRequest, model *placement.ModelProfile, be *backendInfo, cacheDir string, caps *detect.Capabilities) *placement.Strategy {
	t.Helper()
	opts := placementOptionsFromRequestCaps(req, model, be, cacheDir, caps)
	s, err := placement.Compute(caps, model, opts)
	if err != nil || s == nil {
		t.Fatalf("compute: %v", err)
	}
	placement.AnalyzeStrategy(caps, model, s, opts)
	if s.ResourceLedger == nil || len(s.ResourceLedger.Devices) != len(caps.GPUs) {
		t.Fatalf("plan has no per-device ledger: %+v", s.ResourceLedger)
	}
	return s
}

func graphByGPU(s *placement.Strategy) map[int]int {
	out := map[int]int{}
	for _, d := range s.ResourceLedger.Devices {
		out[d.GPU] = d.GraphMB
	}
	return out
}

func fixedByGPU(s *placement.Strategy) map[int]int {
	out := map[int]int{}
	for _, e := range s.VRAMLedger {
		out[e.GPU] = e.FixedMB
	}
	return out
}

func vulkanReadbackBackend() *backendInfo {
	return &backendInfo{Path: "/b/llama-server", Tag: "llama", Identity: "build-1", Dialect: "vulkan"}
}

func cudaReadbackBackend() *backendInfo {
	return &backendInfo{Path: "/b/llama-server", Tag: "llama", Identity: "build-1", Dialect: "llama"}
}

// Vulkan log rows -> recorded measurement -> the next plan's packer charges
// each card the measured buffer, with and without the mixed mode's VRAM
// margin (the margin shrinks the totals the packer sees, never the key).
func TestVulkanLaunchComputeBuffersReachNextPlan(t *testing.T) {
	for _, tc := range []struct {
		name  string
		mixed bool
	}{{"no margin", false}, {"mixed-mode margin", true}} {
		t.Run(tc.name, func(t *testing.T) {
			readbackGate(t)
			dir := t.TempDir()
			cfg := config.Defaults()
			cfg.CacheDir = dir
			model, caps, be := readbackModel(dir), readbackCaps(), vulkanReadbackBackend()
			req := readbackRequest(t, model.Path, readbackSelection())
			if tc.mixed {
				applyMixedPolicy(req, func(string) {})
				if req.VRAMHeadroomMB <= 0 {
					t.Fatalf("premise: the mixed mode set no VRAM margin")
				}
			}
			assertMeasuredComputeReachesPacker(t, req, cfg, model, be, caps, func(cold *placement.Strategy) {
				got := recordMeasuredLaunchProbes(req, cfg, model, cold, be, caps, readbackLog(t), nil, 0)
				for gpu, mb := range readbackMeasured {
					if got[gpu] != mb {
						t.Fatalf("recorded compute buffers %v, want %v (by GPU, from the log's Vulkan rows)", got, readbackMeasured)
					}
				}
			})
		})
	}
}

// assertMeasuredComputeReachesPacker plans cold, records through record, and
// plans again: every card must then be charged the unmeasured overhead plus
// exactly its measured buffer, not the cold estimate.
func assertMeasuredComputeReachesPacker(t *testing.T, req *launchRequest, cfg *config.Config, model *placement.ModelProfile, be *backendInfo, caps *detect.Capabilities, record func(cold *placement.Strategy)) {
	t.Helper()
	dir := cfg.CacheDir
	cold := readbackPlan(t, req, model, be, dir, caps)
	coldEstimate := cold.UBatchSize * model.HiddenSize * model.NumLayers * 42 / 1_000_000
	if cold.UBatchSize != 2048 || fixedByGPU(cold)[0] < coldEstimate {
		t.Fatalf("premise: GPU 0 is not charged the cold estimate %d MiB at -ub %d: fixed %v", coldEstimate, cold.UBatchSize, fixedByGPU(cold))
	}
	record(cold)
	warm := readbackPlan(t, req, model, be, dir, caps)
	if warm.ContextSize != cold.ContextSize || warm.UBatchSize != cold.UBatchSize || warm.Parallel != cold.Parallel {
		t.Fatalf("premise: the second plan changed its probe key: ctx %d/%d ub %d/%d par %d/%d",
			cold.ContextSize, warm.ContextSize, cold.UBatchSize, warm.UBatchSize, cold.Parallel, warm.Parallel)
	}
	if missing := warm.ResourceLedger.MissingComputeGPUs; len(missing) != 0 {
		t.Fatalf("the next plan's ledger still lacks compute for GPUs %v", missing)
	}
	fixed := fixedByGPU(warm)
	for gpu, mb := range readbackMeasured {
		if want := placement.UnmeasuredCUDAOverheadMB + mb; fixed[gpu] != want {
			t.Errorf("GPU %d packer reserve %d MiB, want overhead + measured = %d (cold estimate %d)", gpu, fixed[gpu], want, coldEstimate)
		}
	}
}

// A card measured while it owned no layers reserved only part of the graph.
// When the next plan gives it layers, the packer charges it the largest
// measured graph instead of that part, and the ledger lists its own graph as
// still unmeasured.
func TestCardMeasuredWithoutLayersIsChargedAsOwner(t *testing.T) {
	for _, tc := range []struct {
		name  string
		mixed bool
	}{{"no margin", false}, {"mixed-mode margin", true}} {
		t.Run(tc.name, func(t *testing.T) {
			readbackGate(t)
			dir := t.TempDir()
			cfg := config.Defaults()
			cfg.CacheDir = dir
			model, caps, be := readbackModel(dir), readbackCaps(), vulkanReadbackBackend()
			req := readbackRequest(t, model.Path, readbackSelection())
			if tc.mixed {
				applyMixedPolicy(req, func(string) {})
			}
			cold := readbackPlan(t, req, model, be, dir, caps)
			measuredRun := *cold
			measuredRun.TensorSplit = []float64{1, 0, 0}
			if got := recordMeasuredLaunchProbes(req, cfg, model, &measuredRun, be, caps, readbackLog(t), nil, 0); len(got) != len(readbackMeasured) {
				t.Fatalf("premise: recorded compute buffers %v", got)
			}
			warm := readbackPlan(t, req, model, be, dir, caps)
			largest := readbackMeasured[0]
			fixed := fixedByGPU(warm)
			if want := placement.UnmeasuredCUDAOverheadMB + largest; fixed[0] != want {
				t.Fatalf("premise: the card that owned layers is charged %d MiB, want %d", fixed[0], want)
			}
			owners := 0
			for i, g := range caps.GPUs {
				if i == 0 || i >= len(warm.TensorSplit) || warm.TensorSplit[i] <= 0 {
					continue
				}
				owners++
				if want := placement.UnmeasuredCUDAOverheadMB + largest; fixed[g.Index] != want {
					t.Errorf("GPU %d owns layers but its packer reserve is %d MiB, want overhead + largest measured graph = %d (its expert-only row is %d)",
						g.Index, fixed[g.Index], want, readbackMeasured[g.Index])
				}
				if !slices.Contains(warm.ResourceLedger.MissingComputeGPUs, g.Index) {
					t.Errorf("GPU %d owns layers but the ledger takes its expert-only row as its graph: missing %v",
						g.Index, warm.ResourceLedger.MissingComputeGPUs)
				}
				for _, d := range warm.ResourceLedger.Devices {
					if d.GPU == g.Index && d.GraphMB < largest {
						t.Errorf("GPU %d ledger graph %d MiB is below the largest measured graph %d", g.Index, d.GraphMB, largest)
					}
				}
			}
			if owners == 0 {
				t.Fatalf("premise: the next plan gives no measured-expert-only card layers: ts %v", warm.TensorSplit)
			}
		})
	}
}

// A measurement under one device dialect is not read by the same build and
// cards under the other, in either direction.
func TestComputeMeasurementStaysInItsDeviceDialect(t *testing.T) {
	readbackGate(t)
	model, caps := readbackModel(t.TempDir()), readbackCaps()

	t.Run("vulkan record, cuda plan", func(t *testing.T) {
		dir := t.TempDir()
		cfg := config.Defaults()
		cfg.CacheDir = dir
		vreq := readbackRequest(t, model.Path, readbackSelection())
		s := readbackPlan(t, vreq, model, vulkanReadbackBackend(), dir, caps)
		if got := recordMeasuredLaunchProbes(vreq, cfg, model, s, vulkanReadbackBackend(), caps, readbackLog(t), nil, 0); len(got) == 0 {
			t.Fatal("premise: the Vulkan launch recorded nothing")
		}
		if len(readbackPlan(t, vreq, model, vulkanReadbackBackend(), dir, caps).ResourceLedger.MissingComputeGPUs) != 0 {
			t.Fatal("premise: the Vulkan plan does not read its own record")
		}
		creq := readbackRequest(t, model.Path, nil)
		if missing := readbackPlan(t, creq, model, cudaReadbackBackend(), dir, caps).ResourceLedger.MissingComputeGPUs; len(missing) == 0 {
			t.Fatal("a CUDA plan of the same build and cards read the Vulkan launch's compute buffers")
		}
	})

	t.Run("cuda record, vulkan plan", func(t *testing.T) {
		dir := t.TempDir()
		creq := readbackRequest(t, model.Path, nil)
		cuda := cudaReadbackBackend()
		s := readbackPlan(t, creq, model, cuda, dir, caps)
		cudaLog := strings.NewReplacer("Vulkan0", "CUDA0", "Vulkan1", "CUDA1", "Vulkan2", "CUDA2").Replace(readbackLog(t))
		if !placement.RunPostLaunchModelProbe(dir, model, s.ContextSize, s.UBatchSize, s.KVQuality, s.KVPlacement,
			scopedProbeBackendTagForStrategy(creq, model, cuda, s), caps.GPUs, s.Parallel, cudaLog, nil) {
			t.Fatal("premise: the CUDA launch recorded nothing")
		}
		if len(readbackPlan(t, creq, model, cuda, dir, caps).ResourceLedger.MissingComputeGPUs) != 0 {
			t.Fatal("premise: the CUDA plan does not read its own record")
		}
		vreq := readbackRequest(t, model.Path, readbackSelection())
		if missing := readbackPlan(t, vreq, model, vulkanReadbackBackend(), dir, caps).ResourceLedger.MissingComputeGPUs; len(missing) == 0 {
			t.Fatal("a Vulkan plan of the same build and cards read the CUDA launch's compute buffers")
		}
	})
}

// Rows are recorded only when the log's own device lines name the planned
// cards; a log whose order differs, or a launch without a selection, records
// no compute buffer.
func TestVulkanComputeRowsNeedProvenDeviceOrder(t *testing.T) {
	log := readbackLog(t)
	be := vulkanReadbackBackend()
	prefix, views, ok := launchRowViews(&launchRequest{vendorSelection: readbackSelection()}, be, log)
	if !ok || prefix != "Vulkan" || len(views) != 3 || views[0] != 0 || views[1] != 1 || views[2] != 2 {
		t.Fatalf("proven log: prefix %q views %v ok %v", prefix, views, ok)
	}
	swapped := strings.NewReplacer("(0000:0c:00.0)", "(0000:0d:00.0)", "(0000:0d:00.0)", "(0000:0c:00.0)").Replace(log)
	if _, _, ok := launchRowViews(&launchRequest{vendorSelection: readbackSelection()}, be, swapped); ok {
		t.Fatal("a log naming the cards in another order was mapped")
	}
	noLines := strings.ReplaceAll(log, "using device", "picked device")
	if _, _, ok := launchRowViews(&launchRequest{vendorSelection: readbackSelection()}, be, noLines); ok {
		t.Fatal("a log without device lines was mapped")
	}
	if _, _, ok := launchRowViews(&launchRequest{}, be, log); ok {
		t.Fatal("a launch without a selection was mapped")
	}
	if _, _, ok := launchRowViews(&launchRequest{vendorSelection: readbackSelection()}, cudaReadbackBackend(), log); ok {
		t.Fatal("a CUDA-family launch took the mapped path")
	}
}

// A launch placed by hand (the mixed mode's split flags) ran another split
// than the plan its key prices, so its compute rows are not recorded.
func TestHandPlacedMixedLaunchRecordsNoComputeRows(t *testing.T) {
	readbackGate(t)
	dir := t.TempDir()
	cfg := config.Defaults()
	cfg.CacheDir = dir
	model, caps, be := readbackModel(dir), readbackCaps(), vulkanReadbackBackend()
	req := readbackRequest(t, model.Path, readbackSelection())
	req.mixedSplit = &mixedSplit{ts: []float64{1, 0, 0}}
	cold := readbackPlan(t, req, model, be, dir, caps)
	if got := recordMeasuredLaunchProbes(req, cfg, model, cold, be, caps, readbackLog(t), nil, 0); len(got) != 0 {
		t.Fatalf("a hand-placed launch recorded compute rows %v", got)
	}
	if missing := readbackPlan(t, req, model, be, dir, caps).ResourceLedger.MissingComputeGPUs; len(missing) == 0 {
		t.Fatal("the next plan read compute buffers a hand placement measured")
	}
}

// A CUDA plan that holds back a VRAM margin reads what its launch recorded
// under the cards' own totals. Before, the packer keyed its reads by the
// margin-reduced totals and never found them.
func TestCUDAPlanWithVRAMMarginReadsLaunchProbe(t *testing.T) {
	dir := t.TempDir()
	cfg := config.Defaults()
	cfg.CacheDir = dir
	model, caps, cuda := readbackModel(dir), readbackCaps(), cudaReadbackBackend()
	req := readbackRequest(t, model.Path, nil)
	req.VRAMHeadroomMB = 3000
	assertMeasuredComputeReachesPacker(t, req, cfg, model, cuda, caps, func(cold *placement.Strategy) {
		cudaLog := strings.NewReplacer("Vulkan0", "CUDA0", "Vulkan1", "CUDA1", "Vulkan2", "CUDA2").Replace(readbackLog(t))
		if !placement.RunPostLaunchModelProbe(dir, model, cold.ContextSize, cold.UBatchSize, cold.KVQuality, cold.KVPlacement,
			scopedProbeBackendTagForStrategy(req, model, cuda, cold), caps.GPUs, cold.Parallel, cudaLog, nil) {
			t.Fatal("premise: the CUDA launch recorded nothing")
		}
	})
}

// The namespace changes only for a build reached through a non-CUDA dialect
// it is not named for.
func TestProbeEvidenceCacheTagDialect(t *testing.T) {
	for _, be := range []*backendInfo{
		{Tag: "llama", Identity: "x", Dialect: "llama"},
		{Tag: "ik_llama", Identity: "x", Dialect: "ik_llama"},
		{Tag: "metal", Identity: "x", Dialect: "metal"},
		{Tag: "vulkan", Identity: "x", Dialect: "vulkan"},
		{Tag: "llama", Identity: "x"},
		nil,
	} {
		if got, want := probeEvidenceCacheTag(be), evidenceBackendCacheTag(be); got != want {
			t.Errorf("%+v: tag %q, want today's %q", be, got, want)
		}
	}
	cuda := probeEvidenceCacheTag(&backendInfo{Tag: "llama", Identity: "x", Dialect: "llama"})
	vulkan := probeEvidenceCacheTag(&backendInfo{Tag: "llama", Identity: "x", Dialect: "vulkan"})
	rocm := probeEvidenceCacheTag(&backendInfo{Tag: "llama", Identity: "x", Dialect: "rocm"})
	if vulkan == cuda || rocm == cuda || vulkan == rocm {
		t.Fatalf("dialects share a namespace: cuda %q vulkan %q rocm %q", cuda, vulkan, rocm)
	}
	if strings.ContainsAny(vulkan+rocm, " \t\n") {
		t.Fatalf("a probe header field cannot hold whitespace: %q %q", vulkan, rocm)
	}
}

// A launch records which cards its plan gave no layers, so a later plan that
// gives such a card layers does not take its partial graph for an owner's.
func TestVulkanLaunchRecordsCardsWithoutLayers(t *testing.T) {
	readbackGate(t)
	dir := t.TempDir()
	cfg := config.Defaults()
	cfg.CacheDir = dir
	model, caps, be := readbackModel(dir), readbackCaps(), vulkanReadbackBackend()
	req := readbackRequest(t, model.Path, readbackSelection())
	ownerZero := *readbackPlan(t, req, model, be, dir, caps)
	ownerZero.TensorSplit = []float64{1, 0, 0}
	if got := recordMeasuredLaunchProbes(req, cfg, model, &ownerZero, be, caps, readbackLog(t), nil, 0); len(got) != len(readbackMeasured) {
		t.Fatalf("premise: recorded compute buffers %v", got)
	}
	assertRecordedRoles(t, dir, map[int]bool{caps.GPUs[1].Index: true, caps.GPUs[2].Index: true})
}

// assertRecordedRoles checks that the launch's probe marks exactly the cards
// its plan gave no layers to.
func assertRecordedRoles(t *testing.T, dir string, nonOwner map[int]bool) {
	t.Helper()
	want := map[string]bool{}
	for gpu, yes := range nonOwner {
		if yes {
			want[fmt.Sprintf("PROBED_COMPUTE_NON_OWNER_CUDA%d=1", gpu)] = true
		}
	}
	if len(want) == 0 {
		t.Fatal("premise: the plan gives every card layers")
	}
	var probes []string
	_ = filepath.WalkDir(dir, func(path string, d os.DirEntry, err error) error {
		if err == nil && !d.IsDir() && strings.HasSuffix(path, ".probe") {
			probes = append(probes, path)
		}
		return nil
	})
	if len(probes) != 1 {
		t.Fatalf("want one probe file, found %v", probes)
	}
	data, err := os.ReadFile(probes[0])
	if err != nil {
		t.Fatal(err)
	}
	got := map[string]bool{}
	for _, line := range strings.Split(string(data), "\n") {
		if strings.HasPrefix(line, "PROBED_COMPUTE_NON_OWNER_CUDA") {
			got[line] = true
		}
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("recorded roles %v, want %v", got, want)
	}
}
