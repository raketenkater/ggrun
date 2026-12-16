package placement

import (
	"fmt"
	"reflect"
	"strconv"
	"strings"
	"testing"

	"github.com/raketenkater/ggrun/pkg/detect"
)

// residentTestModel is a 24-block MoE of 950 MiB per block (100 MiB block
// tensors, 810 MiB routed experts, 30 MiB shared expert, 10 MiB router), a
// 500 MiB output head, 20 MiB other globals and 300 MiB of input embeddings:
// about 23 GiB, which four 8 GiB cards hold only as whole layers.
func residentTestModel() *ModelProfile {
	const layers = 24
	m := &ModelProfile{
		Path: "resident-moe.gguf", Name: "resident-moe", ModelArch: "qwen3moe",
		NumLayers: layers, IsMoE: true, HiddenSize: 2048, EmbeddingLength: 2048,
		HeadCountKV: 4, KeyLength: 128, ValueLength: 128,
		ContextSize: 65536, CTXTrain: 65536,
		MeasuredKVBytesPerTok: map[string]float64{"f16": 48 * 1024, "q8_0": 24 * 1024},
	}
	for range layers {
		m.NonExpertLayerBytes = append(m.NonExpertLayerBytes, 100*argvMiB)
		m.RoutedExpertLayerBytes = append(m.RoutedExpertLayerBytes, 810*argvMiB)
		m.ShexpLayerBytes = append(m.ShexpLayerBytes, 30*argvMiB)
		m.ExpertAuxLayerBytes = append(m.ExpertAuxLayerBytes, 10*argvMiB)
		m.ExpertLayerBytes = append(m.ExpertLayerBytes, 840*argvMiB)
	}
	m.TokenEmbdBytes, m.OutputBytes = 300*argvMiB, 500*argvMiB
	m.ExpertBytes, m.ShexpBytes, m.ExpertAuxBytes = layers*840*argvMiB, layers*30*argvMiB, layers*10*argvMiB
	m.NonExpertBytes = layers*100*argvMiB + layers*10*argvMiB + 300*argvMiB + 500*argvMiB + 20*argvMiB
	m.SizeBytes = m.NonExpertBytes + m.ExpertBytes - m.ExpertAuxBytes
	m.TotalSizeMB = int(m.SizeBytes >> 20)
	return m
}

func residentTestCaps(cards int) *detect.Capabilities {
	caps := &detect.Capabilities{
		RAM: detect.RAMInfo{TotalMB: 65536, FreeMB: 60000},
		CPU: detect.CPUInfo{Cores: 16},
	}
	for i := range cards {
		caps.GPUs = append(caps.GPUs, detect.GPU{
			Index: i, Name: "AMD Radeon Graphics (RADV VEGA20)", Driver: "amdgpu",
			VRAMTotalMB: 8192, VRAMUsedMB: 10, PCIBusID: fmt.Sprintf("0000:%02x:00.0", i+1),
			PCIGen: 3, PCILanes: 8, BandwidthMBps: 7880,
		})
	}
	return caps
}

func residentTestOptions(t *testing.T) Options {
	return Options{
		ContextSize: 8192, Parallel: 1, BatchSize: 512, UBatchSize: 512,
		BatchSizeExplicit: true, UBatchSizeExplicit: true,
		KVPlacement: "gpu", KVQuality: "q8_0", BackendTag: "vulkan",
		CacheDir: t.TempDir(), SkipCachedConfig: true,
	}
}

func argvHas(argv []string, flags ...string) string {
	for _, a := range argv {
		for _, f := range flags {
			if a == f {
				return a
			}
		}
	}
	return ""
}

// parsedTensorSplit reads the -ts value back the way the backend gets it.
func parsedTensorSplit(t *testing.T, argv []string) []float64 {
	t.Helper()
	for i := 0; i+1 < len(argv); i++ {
		if argv[i] != "-ts" && argv[i] != "--tensor-split" {
			continue
		}
		var out []float64
		for _, f := range strings.Split(argv[i+1], ",") {
			v, err := strconv.ParseFloat(f, 64)
			if err != nil {
				t.Fatalf("-ts %q: %v", argv[i+1], err)
			}
			out = append(out, v)
		}
		return out
	}
	t.Fatalf("argv has no -ts: %v", argv)
	return nil
}

// Every contiguous cut of slots over the cards, written as -ts and read back,
// puts each block and the output head exactly where the cut says.
func TestResidentTensorSplitReproducesEveryCut(t *testing.T) {
	for _, layers := range []int{1, 2, 7, 40, 61} {
		slots := layers + 1
		for cards := 1; cards <= 6; cards++ {
			// Walk many cuts: card j gets a share that cycles 0..3 slots.
			for seed := 0; seed < 64; seed++ {
				bounds := make([]int, cards+1)
				for j := 1; j < cards; j++ {
					step := (seed*(j+3) + j) % 4
					bounds[j] = min(slots, bounds[j-1]+step+slots/(cards+1))
				}
				bounds[cards] = slots
				split := residentTensorSplit(bounds)
				printed := make([]float64, len(split))
				for i, v := range split {
					p, _ := strconv.ParseFloat(fmt.Sprintf("%.2f", v), 64)
					printed[i] = p
				}
				if !residentSplitMatches(printed, bounds, layers) {
					devs, out := layerDeviceAssignments(printed, layers)
					t.Fatalf("layers=%d bounds=%v split=%v: backend places %v output %d", layers, bounds, printed, devs, out)
				}
			}
		}
	}
}

// The whole-layer plan's argv keeps every block's experts on the card that
// owns the block: no tensor override, no --n-cpu-moe, nothing on the host but
// the input embeddings.
func TestResidentPlanArgvKeepsExpertsWithTheirLayers(t *testing.T) {
	caps, model, opts := residentTestCaps(4), residentTestModel(), residentTestOptions(t)
	s, err := Compute(caps, model, opts)
	if err != nil {
		t.Fatalf("compute: %v", err)
	}
	if !s.ResidentLayers || s.Type != MultiGPUDense || s.NCPUMoE != 0 || s.OTString != "" {
		t.Fatalf("plan is not whole resident layers: resident=%v type=%s ncpumoe=%d ot=%q", s.ResidentLayers, s.Type, s.NCPUMoE, s.OTString)
	}
	argv := s.Args(model.Path, 18181)
	if f := argvHas(argv, "-ot", "--override-tensor", "--n-cpu-moe", "-ncmoe", "--cpu-moe"); f != "" {
		t.Fatalf("argv carries %s: %v", f, argv)
	}
	// The printed -ts places every block where the plan's own split does.
	planDevs, planOut := layerDeviceAssignments(s.TensorSplit, model.NumLayers)
	argvDevs, argvOut := layerDeviceAssignments(parsedTensorSplit(t, argv), model.NumLayers)
	if !reflect.DeepEqual(planDevs, argvDevs) || planOut != argvOut {
		t.Fatalf("printed -ts places %v (output %d), the plan %v (output %d)", argvDevs, argvOut, planDevs, planOut)
	}
	mem, err := ArgvMemoryLayout(model, s, argv, len(caps.GPUs))
	if err != nil {
		t.Fatalf("argv layout: %v", err)
	}
	owned := 0
	for i, d := range mem.Devices {
		if !reflect.DeepEqual(d.Layers, d.ExpertBlocks) {
			t.Errorf("device %d owns blocks %v but holds experts of %v", i, d.Layers, d.ExpertBlocks)
		}
		owned += len(d.Layers)
		if d.ModelMB+d.KVMB > caps.GPUs[i].VRAMTotalMB-caps.GPUs[i].VRAMUsedMB {
			t.Errorf("device %d holds %d MiB weights + %d MiB KV, more than the card", i, d.ModelMB, d.KVMB)
		}
	}
	if owned != model.NumLayers {
		t.Fatalf("argv places %d of %d blocks on the cards", owned, model.NumLayers)
	}
	if mem.HostModelMB != bytesToMiBCeil(model.TokenEmbdBytes) {
		t.Errorf("host holds %d MiB, want only the %d MiB input embeddings", mem.HostModelMB, bytesToMiBCeil(model.TokenEmbdBytes))
	}
	// The ledger charges each card the bytes the argv puts there.
	AnalyzeStrategy(caps, model, s, opts)
	if s.ResourceLedger == nil {
		t.Fatal("plan has no ledger")
	}
	for i, d := range s.ResourceLedger.Devices {
		if d.ModelMB != mem.Devices[i].ModelMB {
			t.Errorf("ledger charges device %d %d MiB weights, argv puts %d there", i, d.ModelMB, mem.Devices[i].ModelMB)
		}
	}
}

// A measured deficit on one card moves the nearest layer boundary by as few
// blocks as cover it; it never sends experts to the CPU. When the cards cannot
// hold the blocks whole any more, the re-plan fails instead of offloading.
func TestResidentPlanStaysWholeThroughReplanAfterOOM(t *testing.T) {
	caps, model, opts := residentTestCaps(5), residentTestModel(), residentTestOptions(t)
	base, err := Compute(caps, model, opts)
	if err != nil || !base.ResidentLayers {
		t.Fatalf("base plan: resident=%v err=%v", base != nil && base.ResidentLayers, err)
	}
	baseDevs, baseOut := layerDeviceAssignments(base.TensorSplit, model.NumLayers)
	for dev := range caps.GPUs {
		// 1,000 MiB is more than any card's planned slack and less than two
		// blocks: exactly one block has to leave the card.
		next, err := ReplanAfterOOM(caps, model, opts, map[int]int{dev: 1000})
		if err != nil {
			t.Fatalf("card %d: re-plan after a 1000 MiB deficit: %v", dev, err)
		}
		if !next.ResidentLayers || next.NCPUMoE != 0 || next.OTString != "" || next.Type != MultiGPUDense {
			t.Fatalf("card %d: re-plan left whole layers: resident=%v type=%s ncpumoe=%d ot=%q", dev, next.ResidentLayers, next.Type, next.NCPUMoE, next.OTString)
		}
		nextDevs, nextOut := layerDeviceAssignments(next.TensorSplit, model.NumLayers)
		moved, left := 0, 0
		for il := range baseDevs {
			if baseDevs[il] != nextDevs[il] {
				moved++
				if baseDevs[il] == dev {
					left++
				}
			}
		}
		if nextOut != baseOut && baseOut == dev {
			left++
		}
		if moved > 1 || (moved == 1 && left != 1) {
			t.Errorf("card %d: a one-block deficit moved %d blocks (%v -> %v)", dev, moved, baseDevs, nextDevs)
		}
	}

	if s, err := ReplanAfterOOM(caps, model, opts, map[int]int{0: 6000, 1: 6000, 2: 6000}); err == nil {
		t.Fatalf("re-plan without room for whole layers returned %s ncpumoe=%d ot=%q; want an error", s.Type, s.NCPUMoE, s.OTString)
	}
}

// The incident shape: a plan that already keeps only part of its unmeasured
// compute reserve, and a 565 MiB deficit on one card. Recovery, which hands
// the launched plan in, moves the nearest boundary; the short card keeps its
// reserve and the others shrink theirs to take its block.
func TestResidentTightPlanAbsorbsADeficitByOneBoundary(t *testing.T) {
	caps, model, opts := residentTestCaps(4), residentTestModel(), residentTestOptions(t)
	// At this microbatch every card keeps most of its reserve, and a card
	// that takes one more block still keeps the floor share.
	opts.UBatchSize, opts.BatchSize = 384, 384
	base, err := Compute(caps, model, opts)
	if err != nil || !base.ResidentLayers {
		t.Fatalf("base plan: %v", err)
	}
	if base.residentComputeScale >= 1 {
		t.Fatalf("base keeps its full reserve (%.2f); the fixture no longer tests a tight plan", base.residentComputeScale)
	}
	baseDevs, _ := layerDeviceAssignments(base.TensorSplit, model.NumLayers)
	// What launch recovery passes: the class is required and the launched
	// plan is the starting point.
	recovery := opts
	recovery.RequireResidentLayers = true
	recovery.ResidentFrom = base
	for dev := range caps.GPUs {
		next, err := ReplanAfterOOM(caps, model, recovery, map[int]int{dev: 565})
		if err != nil {
			t.Fatalf("card %d: re-plan after a 565 MiB deficit: %v", dev, err)
		}
		if !next.ResidentLayers || next.NCPUMoE != 0 || next.OTString != "" {
			t.Fatalf("card %d: re-plan left whole layers", dev)
		}
		nextDevs, _ := layerDeviceAssignments(next.TensorSplit, model.NumLayers)
		moved := 0
		for il := range baseDevs {
			if baseDevs[il] != nextDevs[il] {
				moved++
			}
		}
		if moved == 0 || moved > 2 {
			t.Errorf("card %d: a 565 MiB deficit moved %d blocks (%v -> %v), want one boundary shift", dev, moved, baseDevs, nextDevs)
		}
		if next.residentComputeScale > base.residentComputeScale {
			t.Errorf("card %d: the other cards' reserve grew from %.2f to %.2f", dev, base.residentComputeScale, next.residentComputeScale)
		}
	}
}

// A hand placement among the backend arguments keeps the planner out.
func TestExplicitPlacementKeepsTheWholeLayerPlannerOut(t *testing.T) {
	caps, model, opts := residentTestCaps(5), residentTestModel(), residentTestOptions(t)
	opts.ExplicitPlacement = true
	s, err := Compute(caps, model, opts)
	if err != nil {
		t.Fatalf("compute: %v", err)
	}
	if s.ResidentLayers {
		t.Fatalf("an explicit placement was replaced by a whole-layer cut %v", s.TensorSplit)
	}
}

// Membership rests on weights, KV and overhead plus the floor share of an
// unmeasured compute estimate: a plan that keeps less than full reserve but
// at least the floor is in the class; one whose compute does not fit even
// at the floor is left to the other planners.
func TestResidentClassNeedsTheFloorComputeReserve(t *testing.T) {
	caps, model, opts := residentTestCaps(4), residentTestModel(), residentTestOptions(t)
	s, err := Compute(caps, model, opts)
	if err != nil {
		t.Fatalf("compute: %v", err)
	}
	if !s.ResidentLayers || s.NCPUMoE != 0 {
		t.Fatalf("a plan with %.2f of its reserve left the class: type=%s ncpumoe=%d", s.residentComputeScale, s.Type, s.NCPUMoE)
	}
	if s.residentComputeScale >= 1 || s.residentComputeScale < residentMinComputeScale {
		t.Fatalf("scale %.2f; the fixture no longer tests a tight plan in the class", s.residentComputeScale)
	}

	// The weights still fit at ubatch 8192, the compute buffers do not.
	opts.UBatchSize, opts.BatchSize = 8192, 8192
	if s, err := Compute(caps, model, opts); err == nil && s.ResidentLayers {
		t.Fatalf("ubatch 8192 planned as whole layers with %.2f of the reserve", s.residentComputeScale)
	}
	st := &Strategy{ContextSize: 8192, Parallel: 1, UBatchSize: 8192, KVPlacement: "gpu", KVType: "q8_0"}
	if plan, _ := planResidentLayers(caps, model, st, 0, opts); plan != nil {
		t.Fatalf("ubatch 8192 is in the class with %.2f of the reserve", plan.ComputeScale)
	}

	// A model whose weights do not fit whole is out of the class.
	big := residentTestModel()
	for i := range big.RoutedExpertLayerBytes {
		big.RoutedExpertLayerBytes[i] *= 2
		big.ExpertLayerBytes[i] = big.RoutedExpertLayerBytes[i] + big.ShexpLayerBytes[i]
	}
	big.ExpertBytes *= 2
	if plan, _ := planResidentLayers(caps, big, &Strategy{ContextSize: 8192, Parallel: 1, UBatchSize: 512, KVPlacement: "gpu", KVType: "q8_0"}, 0, opts); plan != nil {
		t.Fatalf("a model twice the cards' size planned as whole layers: %v", plan.Split)
	}
}

// A model one card holds stays on that card: no split over the others.
func TestModelThatFitsOneCardStaysOnIt(t *testing.T) {
	model, opts := residentTestModel(), residentTestOptions(t)
	for _, sizes := range [][]int{{32768, 32768, 32768, 32768}, {32768, 8192}} {
		caps := residentTestCaps(len(sizes))
		for i, mb := range sizes {
			caps.GPUs[i].VRAMTotalMB = mb
		}
		s, err := Compute(caps, model, opts)
		if err != nil {
			t.Fatalf("%v: compute: %v", sizes, err)
		}
		if s.ResidentLayers || s.Type != SingleGPU || len(s.TensorSplit) > 0 {
			t.Fatalf("%v: a model card 0 holds is spread: type=%s resident=%v -ts %v", sizes, s.Type, s.ResidentLayers, s.TensorSplit)
		}
	}
}

// Evidence measured under a whole-layer plan has its own scope on both the
// reading and the writing side, and the scope survives a verified record.
func TestResidentLayersEvidenceAndRecordScope(t *testing.T) {
	if got := ResidentLayersScopedTag("vulkan", true); got != "vulkan|"+residentLayersTag {
		t.Fatalf("scoped tag %q", got)
	}
	if got := ResidentLayersScopedTag(ResidentLayersScopedTag("vulkan", true), true); got != "vulkan|"+residentLayersTag {
		t.Fatalf("scoping twice gave %q", got)
	}
	if got := ResidentLayersScopedTag("vulkan", false); got != "vulkan" {
		t.Fatalf("an override plan's tag changed to %q", got)
	}
	opts := Options{BackendCacheTag: "vulkan"}
	plain := backendCacheTag(opts)
	opts.residentLayers = true
	if backendCacheTag(opts) == plain {
		t.Fatal("a whole-layer plan reads the override plans' evidence")
	}

	caps, model, o := residentTestCaps(4), residentTestModel(), residentTestOptions(t)
	s, err := Compute(caps, model, o)
	if err != nil || !s.ResidentLayers {
		t.Fatalf("plan: %v", err)
	}
	vc := VerifiedConfigToRecord("scope", "resident-moe", s, "id", "/b/llama-server", "", "")
	back := VerifiedToStrategy(&vc, o, caps)
	if !back.ResidentLayers || !reflect.DeepEqual(back.TensorSplit, s.TensorSplit) {
		t.Fatalf("verified round trip: resident=%v split=%v, want %v", back.ResidentLayers, back.TensorSplit, s.TensorSplit)
	}
}

// A compute row recorded under the whole-layer scope prices the next
// whole-layer plan as a hard charge; a row recorded for an override plan of
// the same key does not.
func TestResidentPlanReadsOnlyItsOwnComputeRows(t *testing.T) {
	caps, model := residentTestCaps(5), residentTestModel()
	for _, tc := range []struct {
		name     string
		scoped   bool
		measured bool
	}{
		{"whole-layer row", true, true},
		{"override-plan row", false, false},
	} {
		opts := residentTestOptions(t)
		opts.SkipCachedConfig = false
		s, err := Compute(caps, model, opts)
		if err != nil || !s.ResidentLayers {
			t.Fatalf("%s: plan: %v", tc.name, err)
		}
		tag := ResidentLayersScopedTag(backendCacheTag(opts), tc.scoped)
		rows := map[int]int{}
		for _, g := range caps.GPUs {
			rows[g.Index] = 900
		}
		if err := RecordMeasuredComputeBuffers(opts.CacheDir, model, s.ContextSize, s.UBatchSize, s.KVQuality, s.KVPlacement, tag, caps.GPUs, s.Parallel, rows); err != nil {
			t.Fatalf("%s: record: %v", tc.name, err)
		}
		plan, why := planResidentLayers(caps, model, s, 0, opts)
		if plan == nil {
			t.Fatalf("%s: no whole-layer plan: %s", tc.name, why)
		}
		for i, c := range plan.Cards {
			if c.Measured != tc.measured || (tc.measured && c.ComputeMB != 900) {
				t.Errorf("%s: card %d measured=%v compute=%d, want measured=%v", tc.name, i, c.Measured, c.ComputeMB, tc.measured)
			}
		}
		// The ledger, built outside Compute from the caller's options, reads
		// the same scope.
		ledgerOpts := opts
		ledgerOpts.RequireMeasuredBuffers = true
		ledger := BuildResourceLedger(caps, model, s, ledgerOpts)
		if got := len(ledger.MissingComputeGPUs) == 0; got != tc.measured {
			t.Errorf("%s: ledger reads the row=%v (missing %v), want %v", tc.name, got, ledger.MissingComputeGPUs, tc.measured)
		}
	}
}

// No calibration challenger of a whole-layer plan moves experts to the CPU.
func TestResidentCalibrationChallengersKeepExpertsOnTheCards(t *testing.T) {
	base := &Strategy{Type: MultiGPUDense, ResidentLayers: true}
	keep := &Strategy{Type: MultiGPUDense, ResidentLayers: true, UBatchSize: 256}
	single := &Strategy{Type: SingleGPU}
	offload := &Strategy{Type: MoEOffload, NCPUMoE: 6}
	pinned := &Strategy{Type: MultiGPUDense, OTString: "blk\\.1\\.ffn_.*_exps.*=CPU"}
	got := holdResidentLayers([]CalibrationCandidate{
		{Name: "default", Strategy: base}, {Name: "ub", Strategy: keep}, {Name: "single", Strategy: single},
		{Name: "offload", Strategy: offload}, {Name: "pinned", Strategy: pinned},
	}, base)
	var names []string
	for _, c := range got {
		names = append(names, c.Name)
	}
	if want := []string{"default", "ub", "single"}; !reflect.DeepEqual(names, want) {
		t.Fatalf("challengers %v, want %v", names, want)
	}
}

// The automatic context of a whole-layer plan keeps the KV cache on the cards,
// also when a seated helper leaves less room than the context cap needs.
func TestResidentAutoContextKeepsKVOnTheCards(t *testing.T) {
	for _, seatMB := range []int{0, 3000} {
		caps, model, opts := residentTestCaps(4), residentTestModel(), residentTestOptions(t)
		model.ContextSize, model.CTXTrain = 262144, 262144
		opts.ContextSize, opts.KVPlacement, opts.KVQuality = 0, "auto", "auto"
		if seatMB > 0 {
			opts.Companions = []CompanionReservation{{Name: "helper", VRAMMB: seatMB, GPUPreference: []int{0}}}
		}
		s, err := Compute(caps, model, opts)
		if err != nil {
			t.Fatalf("seat %d: compute: %v", seatMB, err)
		}
		if s.ResidentLayers && s.KVPlacement != "gpu" {
			t.Fatalf("seat %d: whole layers at %d tokens with the KV cache on %s", seatMB, s.ContextSize, s.KVPlacement)
		}
	}
}
