package placement

import (
	"cmp"
	"fmt"
	"reflect"
	"testing"

	"github.com/raketenkater/ggrun/pkg/detect"
)

// minimumTestMoE is a mixture-of-experts model of layers blocks with expertMB
// of routed experts each. The caller changes what a case needs.
func minimumTestMoE(layers, expertMB int) *ModelProfile {
	m := &ModelProfile{
		Path: fmt.Sprintf("synthetic-moe-%dx%d.gguf", layers, expertMB), ModelArch: "qwen3moe", IsMoE: true,
		NumExperts: 128, ExpertUsedCount: 8, CTXTrain: 262144, ContextSize: 262144, NumLayers: layers,
		HeadCount: 32, HeadCountKV: 4, KeyLength: 128, ValueLength: 128,
		EmbeddingLength: 4096, HiddenSize: 4096, FeedForwardLength: 12288, ExpertFF: 1536,
		VocabSize: 151936, OutputBytes: 600 << 20, TokenEmbdBytes: 600 << 20,
	}
	for il := 0; il < layers; il++ {
		nonExpert, routed := int64(110)<<20, int64(expertMB)<<20
		m.NonExpertLayerBytes = append(m.NonExpertLayerBytes, nonExpert)
		m.RoutedExpertLayerBytes = append(m.RoutedExpertLayerBytes, routed)
		m.ShexpLayerBytes = append(m.ShexpLayerBytes, 0)
		m.ExpertAuxLayerBytes = append(m.ExpertAuxLayerBytes, 0)
		m.ExpertLayerBytes = append(m.ExpertLayerBytes, routed)
		m.NonExpertBytes += nonExpert
		m.ExpertBytes += routed
	}
	m.NonExpertBytes += m.OutputBytes + m.TokenEmbdBytes
	m.SizeBytes = m.NonExpertBytes + m.ExpertBytes
	m.TotalSizeMB = int(m.SizeBytes >> 20)
	return m
}

func minimumTestDense(sizeMB, native int) *ModelProfile {
	m := strategyFitDenseModel(sizeMB, native)
	m.Path = fmt.Sprintf("synthetic-dense-%d.gguf", sizeMB)
	return m
}

func minimumTestCaps(ramFreeMB int, cardMB ...int) *detect.Capabilities {
	caps := &detect.Capabilities{OS: "linux", Arch: "amd64", CPU: detect.CPUInfo{Cores: 16},
		RAM: detect.RAMInfo{TotalMB: ramFreeMB + 4096, FreeMB: ramFreeMB}}
	for i, mb := range cardMB {
		caps.GPUs = append(caps.GPUs, detect.GPU{Index: i, Name: "synthetic", VRAMTotalMB: mb, PCILanes: 16, BandwidthMBps: 15760, MemBandwidthMBps: 504000})
	}
	return caps
}

func minimumTestOptions(t *testing.T) Options {
	t.Helper()
	return Options{CacheDir: t.TempDir(), BackendTag: "llama", BackendHelp: "-fit,  --fit [on|off]\n-kvo,  --kv-offload\n",
		CPUExpertMMapCapability: CPUExpertMMapFileBacked}
}

// planAndFallback plans the same launch with the rules for the context and
// without them.
func planAndFallback(t *testing.T, caps *detect.Capabilities, model func() *ModelProfile, opts Options) (got, fallback *Strategy) {
	t.Helper()
	got, err := Compute(caps, model(), opts)
	if err != nil {
		t.Fatal(err)
	}
	opts.PlanFallback = true
	if fallback, err = Compute(caps, model(), opts); err != nil {
		t.Fatal(err)
	}
	if fallback.Fallback != nil {
		t.Fatalf("the plan without the rules has a fallback itself: %+v", fallback.Fallback)
	}
	return got, fallback
}

// samePlan compares two plans but for the RAM that a plan below the minimum notes.
func samePlan(got, want *Strategy) bool {
	same := *got
	same.PlanFreeRAMMB = want.PlanFreeRAMMB
	return reflect.DeepEqual(&same, want)
}

// planPerCacheType is what the automatic search finds for each allowed cache
// type alone, in the order of preference and without the minimum per agent.
func planPerCacheType(t *testing.T, caps *detect.Capabilities, model func() *ModelProfile, opts Options) []*Strategy {
	t.Helper()
	types, err := autoContextQualityCandidates(model(), opts)
	if err != nil {
		t.Fatal(err)
	}
	var plans []*Strategy
	for _, kv := range types {
		opts.KVQuality, opts.PlanFallback = kv, true
		if s, err := Compute(caps, model(), opts); err == nil {
			plans = append(plans, s)
		}
	}
	return plans
}

// An automatic context below the minimum per agent takes every allowed cache
// type in the place it has, then the cache goes to RAM. A dense model on the
// GPUs stays there with the longest context they hold.
func TestAutomaticContextReachesTheMinimumPerAgent(t *testing.T) {
	const longest, more = -1, 1
	dense := func(sizeMB, native int) func() *ModelProfile {
		return func() *ModelProfile { return minimumTestDense(sizeMB, native) }
	}
	experts := func(expertMB int) func() *ModelProfile {
		return func() *ModelProfile { return minimumTestMoE(40, expertMB) }
	}
	for _, tc := range []struct {
		name    string
		model   func() *ModelProfile
		caps    *detect.Capabilities
		quality string
		context int // compared with the minimum: 0 is exactly it
		kv, at  string
		kind    StrategyType
		mmap    bool
	}{
		{"dense model on its card, smaller cache type", dense(6000, 262144), minimumTestCaps(60000, 16000), "", more, "q4_0", "gpu", SingleGPU, false},
		{"model with a smaller limit", dense(6000, 131072), minimumTestCaps(60000, 16000), "", 0, "q4_0", "gpu", SingleGPU, false},
		{"dense model on a small card", dense(6000, 262144), minimumTestCaps(60000, 12000), "", longest, "q4_0", "gpu", SingleGPU, false},
		{"dense model, typed cache type", dense(6000, 262144), minimumTestCaps(60000, 16000), "mid", longest, "q8_0", "gpu", SingleGPU, false},
		{"dense model, its layers fit but not its cache", dense(13000, 262144), minimumTestCaps(60000, 16000), "", 0, "q4_0", "cpu", DenseCPUOffload, false},
		{"dense model larger than its card", dense(20000, 262144), minimumTestCaps(60000, 16000), "", 0, "q4_0", "gpu", DenseCPUOffload, false},
		{"experts in RAM, cache on the card", experts(400), minimumTestCaps(60000, 12000), "", 0, "q4_0", "gpu", MoEOffload, false},
		{"experts and cache in RAM", experts(400), minimumTestCaps(60000, 10000), "", 0, "q8_0", "cpu", MoEOffload, false},
		{"experts paged from disk, cache on the card", experts(2200), minimumTestCaps(60000, 12000), "", 0, "q4_0", "gpu", MoEOffload, true},
		{"experts paged from disk, cache in RAM", experts(2200), minimumTestCaps(60000, 10000), "", 0, "q8_0", "cpu", MoEOffload, true},
		{"no card", dense(6000, 262144), minimumTestCaps(20000), "", 0, "q4_0", "cpu", CPUOnly, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			opts := minimumTestOptions(t)
			opts.KVQuality = tc.quality
			got, fallback := planAndFallback(t, tc.caps, tc.model, opts)
			perType, minimum := planPerCacheType(t, tc.caps, tc.model, opts), MinimumContext(tc.model(), 0)
			if perType[0].ContextSize >= minimum {
				t.Fatalf("the case needs a preferred cache type below the minimum, got %d", perType[0].ContextSize)
			}
			if compare := cmp.Compare(got.ContextSize, minimum); compare != tc.context {
				t.Errorf("context %d against the minimum %d: %d, want %d", got.ContextSize, minimum, compare, tc.context)
			}
			for _, one := range perType {
				if tc.context == longest && one.ContextSize > got.ContextSize {
					t.Errorf("context %d, but %s holds %d", got.ContextSize, one.KVType, one.ContextSize)
				}
			}
			if got.KVType != tc.kv || got.KVPlacement != tc.at || got.Type != tc.kind || got.MMapRequired != tc.mmap {
				t.Errorf("plan = %s cache on %s, %s, mmap %v; want %s on %s, %s, %v", got.KVType, got.KVPlacement, got.Type, got.MMapRequired, tc.kv, tc.at, tc.kind, tc.mmap)
			}
			if got.ContextSize == fallback.ContextSize {
				if !reflect.DeepEqual(got, fallback) {
					t.Errorf("a plan that got no context changed:\n got %+v\nwant %+v", got, fallback)
				}
				return
			}
			// It names what the search had settled for, or the longest context
			// on the GPUs up to the minimum when the cache left them.
			replaced := Options{}.replacedPlan(fallback)
			for _, one := range perType {
				if got.KVPlacement != fallback.KVPlacement && one.KVPlacement == "gpu" && one.ContextSize > replaced.ContextSize {
					replaced = Options{}.replacedPlan(one)
					replaced.ContextSize = min(replaced.ContextSize, minimum)
				}
			}
			if !reflect.DeepEqual(got.Fallback, replaced) {
				t.Errorf("fallback = %+v, want %+v", got.Fallback, replaced)
			}
		})
	}
}

// Every slot gets the minimum. An automatic number of slots goes down for it, on
// the GPUs and before the cache leaves them; a typed number is kept.
func TestEverySlotGetsTheMinimum(t *testing.T) {
	const more, less = 1, -1
	experts := func() *ModelProfile { return minimumTestMoE(40, 400) }
	dense := func() *ModelProfile { return minimumTestDense(6000, 262144) }
	for _, tc := range []struct {
		name      string
		model     func() *ModelProfile
		cardMB    int
		automatic int // slots asked for, 0 with typed ones
		typed     int
		slots     int
		context   int // of each slot, compared with the minimum: 0 is exactly it
		kv, at    string
	}{
		{"two of four automatic slots", experts, 28000, 4, 0, 2, 0, "q8_0", "gpu"},
		{"one of four automatic slots", experts, 18000, 4, 0, 1, 0, "q8_0", "gpu"},
		{"one automatic slot in the smaller cache type", experts, 12000, 4, 0, 1, 0, "q4_0", "gpu"},
		{"one automatic slot with its cache in RAM", experts, 10000, 4, 0, 1, 0, "q8_0", "cpu"},
		{"one automatic slot, dense model on a small card", dense, 12000, 4, 0, 1, less, "q4_0", "gpu"},
		{"two typed slots", experts, 28000, 0, 2, 2, more, "q8_0", "gpu"},
		{"two typed slots in the smaller cache type", experts, 18000, 0, 2, 2, 0, "q4_0", "gpu"},
		{"two typed slots with their cache in RAM", experts, 12000, 0, 2, 2, 0, "q8_0", "cpu"},
		{"two typed slots, dense model on its card", dense, 16000, 0, 2, 2, less, "q4_0", "gpu"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			opts := minimumTestOptions(t)
			opts.Parallel, opts.AutoParallel, opts.ParallelExplicit = max(tc.automatic, tc.typed), tc.automatic > 0, tc.typed > 0
			got, fallback := planAndFallback(t, minimumTestCaps(60000, tc.cardMB), tc.model, opts)
			slots := strategySlots(got)
			minimum := slots * MinimumContext(tc.model(), 0)
			if compare := cmp.Compare(got.ContextSize, minimum); slots != tc.slots || compare != tc.context {
				t.Errorf("%d tokens on %d slots, want %d slots and %d against the minimum", got.ContextSize, slots, tc.slots, tc.context)
			}
			if got.KVType != tc.kv || got.KVPlacement != tc.at {
				t.Errorf("cache %s on %s, want %s on %s", got.KVType, got.KVPlacement, tc.kv, tc.at)
			}
			if got.ContextSize < min(fallback.ContextSize, minimum) || strategySlots(fallback) != slots {
				t.Errorf("without the minimum %d tokens on %d slots, with it %d on %d", fallback.ContextSize, strategySlots(fallback), got.ContextSize, slots)
			}
		})
	}
}

// More RAM never costs the cache its place: an automatic number of slots goes down
// before the cache of a MoE model leaves the GPUs, however many slots RAM holds.
func TestSlotsGoDownBeforeTheCacheLeavesTheGPUs(t *testing.T) {
	more := 0
	for _, expertMB := range []int{800, 1600} {
		for _, cardMB := range []int{12000, 16000, 24000} {
			for _, ram := range []int{32000, 64000, 230000} {
				model := func() *ModelProfile { return minimumTestMoE(24, expertMB) }
				caps, opts := minimumTestCaps(ram, cardMB), minimumTestOptions(t)
				one := mustCompute(t, caps, model(), opts)
				if one.KVPlacement != "gpu" || one.ContextSize < AgentContextMinimum {
					continue
				}
				opts.Parallel, opts.AutoParallel = 4, true
				got := mustCompute(t, caps, model(), opts)
				if got.KVPlacement != "gpu" || got.ContextSize < strategySlots(got)*AgentContextMinimum {
					t.Errorf("experts of %d MiB, card %d, RAM %d: %d tokens on %d slots, cache on %s; one slot has %d on the GPU",
						expertMB, cardMB, ram, got.ContextSize, strategySlots(got), got.KVPlacement, one.ContextSize)
				}
				opts.KVPlacement = "cpu"
				if inRAM, err := Compute(caps, model(), opts); err == nil && strategySlots(inRAM) > strategySlots(got) {
					more++
				}
			}
		}
	}
	if more < 5 {
		t.Fatalf("RAM holds more slots than the GPUs in %d cases; the grid no longer covers the order", more)
	}
}

// A dense model whose layers fit on the GPU without the cache leaves them there
// and the cache in RAM, with every slot that has the minimum there. Where not even
// one has, it looks for a useful context before it takes what layers in RAM leave
// the cache on the GPU.
func TestAutomaticSlotsKeepDenseLayersOnTheGPU(t *testing.T) {
	model := func() *ModelProfile {
		m := minimumTestDense(7900, 262144)
		m.MeasuredKVBytesPerTok = map[string]float64{"q8_0": 104 << 10, "q4_0": 55 << 10}
		return m
	}
	opts := minimumTestOptions(t)
	opts.Parallel, opts.AutoParallel = 4, true
	for _, tc := range []struct{ ram, slots, least int }{
		{60000, 2, 2 * AgentContextMinimum},
		{30000, 1, AgentContextMinimum},
		{11000, 1, UsefulContext},
	} {
		got, fallback := planAndFallback(t, minimumTestCaps(tc.ram, 10000), model, opts)
		for _, s := range []*Strategy{got, fallback} {
			if strategySlots(s) != tc.slots || s.ContextSize < tc.least || s.KVPlacement != "cpu" {
				t.Errorf("RAM %d: %d tokens on %d slots, cache on %s, want %d slots with %d at least and the cache in RAM",
					tc.ram, s.ContextSize, strategySlots(s), s.KVPlacement, tc.slots, tc.least)
			}
		}
	}
}

// Whether a plan fits does not follow the context alone: a smaller microbatch and
// other experts in RAM come with it. These GPUs hold the minimum in the smaller
// cache type, but not every shorter context, which a search meets first.
func TestTheMinimumItselfIsAskedFor(t *testing.T) {
	model := func() *ModelProfile {
		m := minimumTestMoE(48, 335)
		m.HeadCount, m.EmbeddingLength, m.HiddenSize, m.FeedForwardLength, m.ExpertFF = 16, 2048, 2048, 6144, 768
		m.OutputBytes, m.TokenEmbdBytes = 273<<20, 164<<20
		m.NonExpertBytes = m.OutputBytes + m.TokenEmbdBytes
		for i := range m.NonExpertLayerBytes {
			m.NonExpertLayerBytes[i] = 25 << 20
			m.NonExpertBytes += m.NonExpertLayerBytes[i]
		}
		m.SizeBytes = m.NonExpertBytes + m.ExpertBytes
		m.TotalSizeMB = int(m.SizeBytes >> 20)
		return m
	}
	caps, opts := minimumTestCaps(7200, 12288, 12288), minimumTestOptions(t)
	refused := 0
	for context := AgentContextMinimum / 2; context < AgentContextMinimum; context += contextGranularity {
		if s, err := computeResolvedStrategy(caps, model(), automaticContextCandidateOptions(opts, context, "q4_0", "gpu", 1)); err != nil || s.MMapRequired {
			refused++ // or its experts would be paged from disk
		}
	}
	got := mustCompute(t, caps, model(), opts)
	if refused == 0 || got.ContextSize != AgentContextMinimum || got.KVPlacement != "gpu" || got.KVType != "q4_0" || got.MMapRequired {
		t.Errorf("%d shorter contexts do not fit; the plan has %d tokens in %s on %s", refused, got.ContextSize, got.KVType, got.KVPlacement)
	}
}

// Slots that the minimum took leave room. With experts in RAM it goes to a larger
// microbatch or more experts on the GPU before context above the minimum, and to
// the context when it is enough for neither.
func TestRoomOfGivenUpSlots(t *testing.T) {
	for _, tc := range []struct {
		layers, expertMB, cardMB int
		gain                     string
	}{
		{40, 400, 18000, "microbatch"},
		{40, 400, 24000, "experts"},
		{40, 400, 28000, "experts"},
		{32, 250, 20000, "context"},
	} {
		model := func() *ModelProfile { return minimumTestMoE(tc.layers, tc.expertMB) }
		caps, opts := minimumTestCaps(120000, tc.cardMB), minimumTestOptions(t)
		opts.Parallel, opts.AutoParallel = 4, true
		got := mustCompute(t, caps, model(), opts)
		opts.Parallel, opts.AutoParallel, opts.ParallelExplicit = strategySlots(got), false, true
		longest := mustCompute(t, caps, model(), opts)
		gain := "context"
		if got.UBatchSize > longest.UBatchSize {
			gain = "microbatch"
		} else if got.UBatchSize == longest.UBatchSize && got.NCPUMoE < longest.NCPUMoE {
			gain = "experts"
		}
		if minimum := strategySlots(got) * AgentContextMinimum; gain != tc.gain || longest.ContextSize <= minimum ||
			gain != "context" && got.ContextSize != minimum || gain == "context" && got.ContextSize != longest.ContextSize {
			t.Errorf("%+v: %d tokens, microbatch %d, %d layers in RAM; with the longest context %d, %d, %d", tc,
				got.ContextSize, got.UBatchSize, got.NCPUMoE, longest.ContextSize, longest.UBatchSize, longest.NCPUMoE)
		}
	}
}

// The card planner counts slots by the same minimum: a model with a shorter limit
// of its own needs no more than that for each.
func TestCardPlanSlotsCountByTheModelsLimit(t *testing.T) {
	const limit = 131072
	model, opts := subsetTestModel(48, 600), subsetTestOptions(t)
	model.CTXTrain, model.ContextSize = limit, limit
	opts.Parallel, opts.AutoParallel = 4, true
	if s := mustCompute(t, subsetTestCaps(16, 8), model, opts); len(s.Devices) != 2 || s.Parallel != 4 || s.ContextSize != 4*limit {
		t.Errorf("%d tokens on %d slots and %d cards, want 4 slots with the model's own limit on 2 (%s)", s.ContextSize, s.Parallel, len(s.Devices), s.LayoutNote)
	}
}

// The minimum itself can be chosen, smaller and larger.
func TestChosenMinimum(t *testing.T) {
	model := func() *ModelProfile { return minimumTestMoE(40, 400) }
	for _, tc := range []struct {
		native, want, minimum int
	}{
		{262144, 0, AgentContextMinimum},
		{262144, -1, AgentContextMinimum},
		{0, 0, AgentContextMinimum},
		{131072, 0, 131072},
		{100000, 0, 99328},
		{262144, 100000, 100352},
		{262144, 1, 1024},
		{262144, 300000, 262144},
	} {
		if got := MinimumContext(&ModelProfile{CTXTrain: tc.native}, tc.want); got != tc.minimum {
			t.Errorf("model limit %d, chosen %d: minimum %d, want %d", tc.native, tc.want, got, tc.minimum)
		}
	}
	caps, opts := minimumTestCaps(60000, 12000), minimumTestOptions(t)
	plan, before := planAndFallback(t, caps, model, opts)
	if before.ContextSize >= AgentContextMinimum || plan.ContextSize != AgentContextMinimum {
		t.Fatalf("the case needs a plan that is raised to the minimum: %d tokens, %d without it", plan.ContextSize, before.ContextSize)
	}
	for _, chosen := range []int{before.ContextSize, 230000, 262144} {
		opts.ContextMinimum = chosen
		got, _ := planAndFallback(t, caps, model, opts)
		if minimum := MinimumContext(model(), chosen); got.ContextMinimum != minimum || got.ContextSize != minimum {
			t.Errorf("chosen %d: %d tokens and minimum %d, want %d", chosen, got.ContextSize, got.ContextMinimum, minimum)
		}
		if chosen == before.ContextSize && got.Fallback != nil {
			t.Errorf("a plan that has the chosen minimum changed: %+v", got)
		}
	}
}

// Only a plan with a dense model on the GPUs has that to lose to the minimum.
func TestMinimumMovesDenseToRAM(t *testing.T) {
	gpu, ram := &Strategy{Type: SingleGPU}, &Strategy{Type: DenseCPUOffload}
	for _, c := range []struct {
		name          string
		before, after *Strategy
		want          bool
	}{
		{"GPU to RAM", gpu, ram, !denseMinimumMayUseRAM},
		{"RAM to RAM", ram, ram, false},
		{"GPU to GPU", gpu, gpu, false},
	} {
		if got := MinimumMovesDenseToRAM(c.before, c.after); got != c.want {
			t.Errorf("%s: %v, want %v", c.name, got, c.want)
		}
	}
}

// More free RAM never gives a dense model the slower plan: its cache goes to
// RAM in the smallest type, however much room there is.
func TestDenseCacheInRAMStaysSmall(t *testing.T) {
	for _, ram := range []int{14000, 20000, 60000, 120000} {
		s, err := Compute(minimumTestCaps(ram, 16000), minimumTestDense(13000, 262144), minimumTestOptions(t))
		if err != nil {
			t.Fatal(err)
		}
		if s.KVType != "q4_0" || s.KVPlacement != "cpu" || s.ContextSize != AgentContextMinimum {
			t.Errorf("RAM %d: %d tokens in %s on %s", ram, s.ContextSize, s.KVType, s.KVPlacement)
		}
	}
}

// What keeps the cache on the GPUs: RAM that does not hold it beside the
// launcher's reserve, one memory for GPU and host, an architecture or a user
// that wants it there, and a recovery ceiling below the minimum.
func TestCacheStaysOnTheGPUsWhenRAMCannotTakeIt(t *testing.T) {
	const needs = 26279 // the host plan with the cache in RAM
	experts := func() *ModelProfile { return minimumTestMoE(40, 400) }
	for _, tc := range []struct {
		name  string
		model func() *ModelProfile
		caps  *detect.Capabilities
		opts  func(*Options)
		moved bool
	}{
		{"RAM holds the cache and the reserve", experts, minimumTestCaps(needs+4096, 10000), func(*Options) {}, true},
		{"RAM holds the cache but not the reserve", experts, minimumTestCaps(needs+4095, 10000), func(*Options) {}, false},
		{"the launcher's own reserve counts", experts, minimumTestCaps(needs+2048, 10000), func(o *Options) { o.HostGrowthReserveMB = 2048 }, true},
		{"a typed RAM headroom replaces the reserve", experts, minimumTestCaps(needs+1024, 10000), func(o *Options) { o.RAMHeadroomMB = 1024 }, true},
		{"and is kept", experts, minimumTestCaps(needs+1023, 10000), func(o *Options) { o.RAMHeadroomMB = 1024 }, false},
		{"the GPU uses the host's RAM", experts, func() *detect.Capabilities {
			caps := minimumTestCaps(60000, 10000)
			caps.OS, caps.Arch = "darwin", "arm64"
			return caps
		}(), func(*Options) {}, false},
		{"the architecture needs it on the GPUs", func() *ModelProfile {
			m := experts()
			m.ModelArch = "deepseek4"
			return m
		}, minimumTestCaps(60000, 10000), func(*Options) {}, false},
		{"typed on the GPUs", experts, minimumTestCaps(60000, 10000), func(o *Options) { o.KVPlacement = "gpu" }, false},
		{"recovery ruled the minimum out", experts, minimumTestCaps(60000, 10000), func(o *Options) { o.AutoContextMax = AgentContextMinimum - 1 }, false},
		{"recovery allows exactly the minimum", experts, minimumTestCaps(60000, 10000), func(o *Options) { o.AutoContextMax = AgentContextMinimum }, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			opts := minimumTestOptions(t)
			opts.KVQuality = "mid"
			tc.opts(&opts)
			got, fallback := planAndFallback(t, tc.caps, tc.model, opts)
			if fallback.ContextSize >= AgentContextMinimum || fallback.KVPlacement != "gpu" {
				t.Fatalf("the case needs a plan below the minimum with its cache on the GPUs, got %d on %s", fallback.ContextSize, fallback.KVPlacement)
			}
			if tc.moved {
				if got.KVPlacement != "cpu" || got.ContextSize != AgentContextMinimum || got.PlannedHostFootprintMB != needs {
					t.Errorf("%d tokens on %s, host plan %d MiB; want the minimum in RAM with %d", got.ContextSize, got.KVPlacement, got.PlannedHostFootprintMB, needs)
				}
			} else if !samePlan(got, fallback) {
				t.Errorf("the plan changed although the cache cannot move:\n got %+v\nwant %+v", got, fallback)
			}
		})
	}
}

// Over many models, cards and RAM sizes the minimum only ever adds context, and
// only to a plan that had less. Nothing leaves the GPUs or starts paging for a
// longer context, except the cache for the minimum itself.
func TestMinimumPerAgentNeverCostsAPlan(t *testing.T) {
	models := map[string]func() *ModelProfile{
		"dense 5 GB":   func() *ModelProfile { return minimumTestDense(5000, 131072) },
		"dense 9 GB":   func() *ModelProfile { return minimumTestDense(9000, 262144) },
		"dense 16 GB":  func() *ModelProfile { return minimumTestDense(16000, 262144) },
		"dense 40 GB":  func() *ModelProfile { return minimumTestDense(40000, 1048576) },
		"dense no max": func() *ModelProfile { return minimumTestDense(6000, 0) },
		"moe 17 GB":    func() *ModelProfile { return minimumTestMoE(40, 400) },
		"moe 90 GB":    func() *ModelProfile { return minimumTestMoE(40, 2200) },
	}
	cards := [][]int{nil, {6000}, {8000}, {10000}, {12000}, {16000}, {24000}, {12000, 24000, 12000}}
	longer, moved := 0, 0
	for name, model := range models {
		for _, set := range cards {
			for _, ram := range []int{6000, 14000, 30000, 60000, 120000} {
				for _, quality := range []string{"auto", "mid"} {
					opts := minimumTestOptions(t)
					opts.KVQuality = quality
					caps := minimumTestCaps(ram, set...)
					got, err := Compute(caps, model(), opts)
					opts.PlanFallback = true
					before, beforeErr := Compute(caps, model(), opts)
					at := fmt.Sprintf("%s, cards %v, RAM %d, cache %s", name, set, ram, quality)
					if (err == nil) != (beforeErr == nil) {
						t.Errorf("%s: error %v, without the minimum %v", at, err, beforeErr)
					}
					if err != nil || beforeErr != nil {
						continue
					}
					minimum := MinimumContext(model(), 0)
					switch {
					case got.Fallback == nil:
						if !samePlan(got, before) {
							t.Errorf("%s: the plan changed and names no other:\n got %+v\nwant %+v", at, got, before)
						}
					case before.ContextSize >= minimum:
						t.Errorf("%s: %d tokens in %s became %d in %s, the minimum was there", at, before.ContextSize, before.KVType, got.ContextSize, got.KVType)
					case got.KVPlacement != before.KVPlacement:
						moved++
						if got.ContextSize != minimum || got.KVPlacement != "cpu" || got.MMapRequired != before.MMapRequired || before.Type == SingleGPU || before.Type == MultiGPUDense {
							t.Errorf("%s: %s with %d tokens moved its cache to %s for %d", at, before.Type, before.ContextSize, got.KVPlacement, got.ContextSize)
						}
					default:
						longer++
						if got.ContextSize <= before.ContextSize || got.ContextFitTier != before.ContextFitTier {
							t.Errorf("%s: %d tokens, %s, became %d, %s", at, before.ContextSize, before.ContextFitTier, got.ContextSize, got.ContextFitTier)
						}
					}
				}
			}
		}
	}
	if longer < 30 || moved < 15 {
		t.Fatalf("%d plans got more context in their place and %d moved their cache; the grid no longer covers the minimum", longer, moved)
	}
}

// A saved plan keeps the note of what it stands for: the next launch starts it
// again and can still give it up. The launch that gives it up plans anew.
func TestSavedRaisedPlanCanBeGivenUp(t *testing.T) {
	model := func() *ModelProfile { return minimumTestMoE(40, 400) }
	for at, card := range map[string]int{"cache in RAM": 10000, "smaller cache type": 12000} {
		caps, opts := minimumTestCaps(60000, card), minimumTestOptions(t)
		opts.VerifiedConfigScopeKey = "scope"
		raised, before := planAndFallback(t, caps, model, opts)
		if raised.Fallback == nil {
			t.Fatalf("%s: the case needs a raised plan: %+v", at, raised)
		}
		saveMinimumTestPlan(t, opts, raised)
		again, without := planAndFallback(t, caps, model, opts)
		if !again.VerifiedConfigReused || again.ContextSize != raised.ContextSize || !reflect.DeepEqual(again.Fallback, raised.Fallback) {
			t.Errorf("%s: reused %v, %d tokens, fallback %+v; want %d and %+v",
				at, again.VerifiedConfigReused, again.ContextSize, again.Fallback, raised.ContextSize, raised.Fallback)
		}
		if without.VerifiedConfigReused || without.ContextSize != before.ContextSize || without.KVType != before.KVType {
			t.Errorf("%s: given up, reused %v, %d tokens in %s; want the plan of before, %d in %s",
				at, without.VerifiedConfigReused, without.ContextSize, without.KVType, before.ContextSize, before.KVType)
		}
	}
}

func saveMinimumTestPlan(t *testing.T, opts Options, s *Strategy) {
	t.Helper()
	record := VerifiedConfigToRecord(opts.VerifiedConfigScopeKey, "model", s, "engine", "/x/llama-server", "", "")
	if _, err := SaveVerifiedConfig(opts.CacheDir, record); err != nil {
		t.Fatal(err)
	}
}

// A context saved below the minimum on a day with little free RAM is planned
// anew when clearly more is free. What RAM cannot help is reused, and a launch
// that went without the minimum stays with the plan that served it.
func TestSavedShortContextIsPlannedAnew(t *testing.T) {
	experts := func() *ModelProfile { return minimumTestMoE(40, 400) }
	dense := func() *ModelProfile { return minimumTestDense(6000, 262144) }
	for _, tc := range []struct {
		name          string
		model         func() *ModelProfile
		cards         []int
		ram, ramLater int
		givenUp       bool
		reused        bool
	}{
		{"the RAM is back", experts, []int{10000}, 20000, 60000, false, false},
		{"about the same RAM", experts, []int{10000}, 20000, 21000, false, true},
		{"less RAM", experts, []int{10000}, 24000, 20000, false, true},
		{"the minimum was there", experts, []int{12000}, 20000, 60000, false, true},
		{"the launch went without it", experts, []int{10000}, 20000, 60000, true, true},
		{"a dense model that stays on its card", dense, []int{12000}, 20000, 60000, false, true},
		{"no card", dense, nil, 12000, 60000, false, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			opts := minimumTestOptions(t)
			opts.VerifiedConfigScopeKey, opts.PlanFallback = "scope", tc.givenUp
			first, err := Compute(minimumTestCaps(tc.ram, tc.cards...), tc.model(), opts)
			if err != nil {
				t.Fatal(err)
			}
			opts.PlanFallback = false
			saveMinimumTestPlan(t, opts, first)
			later, err := Compute(minimumTestCaps(tc.ramLater, tc.cards...), tc.model(), opts)
			if err != nil {
				t.Fatal(err)
			}
			if later.VerifiedConfigReused != tc.reused {
				t.Fatalf("reused = %v with %d tokens, saved were %d", later.VerifiedConfigReused, later.ContextSize, first.ContextSize)
			}
			if !tc.reused && later.ContextSize < AgentContextMinimum {
				t.Errorf("planned anew: %d tokens, want %d", later.ContextSize, AgentContextMinimum)
			}
		})
	}
}

// CacheInRAM answers for the start the launch names to the user: the typed
// context with --kv-placement cpu, every layer of a dense model on the GPUs.
func TestCacheInRAM(t *testing.T) {
	const none = "none"
	reviewer := []CompanionReservation{{Name: "reviewer", VRAMMB: 2000}}
	for _, tc := range []struct {
		name       string
		sizeMB     int
		caps       *detect.Capabilities
		companions []CompanionReservation
		context    int
		quality    string
	}{
		{"cache in RAM", 6000, minimumTestCaps(60000, 12000), nil, AgentContextMinimum, ""},
		{"RAM holds the smaller type", 6000, minimumTestCaps(20000, 12000), nil, AgentContextMinimum, "q4_0"},
		{"too little RAM", 6000, minimumTestCaps(13000, 12000), nil, AgentContextMinimum, none},
		{"enough RAM for less", 6000, minimumTestCaps(13000, 12000), nil, 65536, ""},
		{"layers do not fit on the card", 11500, minimumTestCaps(60000, 12000), nil, AgentContextMinimum, none},
		{"a reviewer on the card", 6000, minimumTestCaps(60000, 12000), reviewer, AgentContextMinimum, ""},
		{"a reviewer on one of two cards", 6000, minimumTestCaps(60000, 12000, 12000), reviewer, AgentContextMinimum, none},
		{"the GPU uses the host's RAM", 6000, func() *detect.Capabilities {
			caps := minimumTestCaps(60000, 12000)
			caps.OS, caps.Arch = "darwin", "arm64"
			return caps
		}(), nil, AgentContextMinimum, none},
	} {
		t.Run(tc.name, func(t *testing.T) {
			model, opts := minimumTestDense(tc.sizeMB, 262144), minimumTestOptions(t)
			opts.Companions = tc.companions
			quality, ok := CacheInRAM(tc.caps, model, opts, tc.context)
			if ok != (tc.quality != none) || ok && quality != tc.quality {
				t.Fatalf("holds = %v in %q, want %q", ok, quality, tc.quality)
			}
			opts.ContextSize, opts.KVPlacement, opts.KVQuality = tc.context, "cpu", quality
			s, err := Compute(tc.caps, model, opts)
			if ok && (err != nil || s.ContextSize != tc.context || s.KVPlacement != "cpu" || s.MMapRequired) {
				t.Errorf("the start it answers for: %+v, %v", s, err)
			}
		})
	}
}

// Plans of one model that keep its lookup tables in different places may end at
// the same context. The one with its cache on the GPUs wins, and the rest is as
// before: more context first, and no change of place without a reason.
func TestLookupTiersPreferTheCacheOnTheGPUs(t *testing.T) {
	at := func(context int, kv string, mmap bool) *Strategy {
		return &Strategy{ContextSize: context, KVPlacement: kv, MMapRequired: mmap}
	}
	best := []*Strategy{
		at(2*AgentContextMinimum, "cpu", false),
		at(AgentContextMinimum, "gpu", false),
		at(AgentContextMinimum, "cpu", false),
		at(AgentContextMinimum/2, "gpu", false),
		at(2*AgentContextMinimum, "gpu", true),
	}
	for i, a := range best {
		for j, b := range best {
			if got := sparseLookupPlanBetter(a, b); got != (i < j) {
				t.Errorf("plan %d better than plan %d = %v", i, j, got)
			}
		}
	}
}

// A typed context follows the order of an automatic one. What takes the place
// of the plan of before names it.
func TestTypedContextKeepsItsCacheOnTheGPUs(t *testing.T) {
	dense := func() *ModelProfile { return minimumTestDense(6000, 262144) }
	experts := func() *ModelProfile { return minimumTestMoE(40, 400) }
	for _, tc := range []struct {
		name           string
		model          func() *ModelProfile
		caps           *detect.Capabilities
		context        int
		quality, place string
		kv, at         string
		kind           StrategyType
		moved          bool
	}{
		{"experts give way to the cache", experts, minimumTestCaps(60000, 12000), 65536, "", "", "q8_0", "gpu", MoEOffload, true},
		{"and a smaller cache type does", experts, minimumTestCaps(60000, 12000), 204800, "", "", "q4_0", "gpu", MoEOffload, true},
		{"a typed cache type is kept", experts, minimumTestCaps(60000, 12000), 204800, "mid", "", "q8_0", "cpu", MoEOffload, false},
		{"a typed place is kept", experts, minimumTestCaps(60000, 12000), 65536, "", "cpu", "q8_0", "cpu", MoEOffload, false},
		{"the cards do not hold it", experts, minimumTestCaps(60000, 8000), 204800, "", "", "q8_0", "cpu", MoEOffload, false},
		{"no layers of a dense model in RAM", dense, minimumTestCaps(60000, 16000), 204800, "", "", "q4_0", "gpu", SingleGPU, true},
		{"a dense model that does not fit", dense, minimumTestCaps(60000, 8000), 204800, "", "", "q8_0", "gpu", DenseCPUOffload, false},
		{"what fitted before", dense, minimumTestCaps(60000, 16000), 32768, "", "", "q8_0", "gpu", SingleGPU, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			opts := minimumTestOptions(t)
			opts.ContextSize, opts.KVQuality, opts.KVPlacement = tc.context, tc.quality, tc.place
			got, before := planAndFallback(t, tc.caps, tc.model, opts)
			if got.ContextSize != tc.context || got.ContextAuto {
				t.Errorf("context %d (automatic %v), want the typed %d", got.ContextSize, got.ContextAuto, tc.context)
			}
			if got.KVType != tc.kv || got.KVPlacement != tc.at || got.Type != tc.kind || got.MMapRequired {
				t.Errorf("plan = %s cache on %s, %s, mmap %v; want %s on %s, %s", got.KVType, got.KVPlacement, got.Type, got.MMapRequired, tc.kv, tc.at, tc.kind)
			}
			if !tc.moved {
				if !reflect.DeepEqual(got, before) {
					t.Errorf("the plan changed:\n got %+v\nwant %+v", got, before)
				}
				return
			}
			if want := (Options{}).replacedPlan(before); !reflect.DeepEqual(got.Fallback, want) {
				t.Errorf("fallback = %+v, want the plan of before %+v", got.Fallback, want)
			}
			if before.KVPlacement == "gpu" && before.Type != DenseCPUOffload {
				t.Errorf("the case needs a plan that used RAM for the cache before: %+v", before)
			}
		})
	}
}

// For the same model and cards a smaller typed context never moves the cache
// from the GPUs to RAM, neither from a longer typed one nor from the automatic
// one, and a context that could be planned before still can be.
func TestSmallerTypedContextNeverMovesTheCacheToRAM(t *testing.T) {
	type machine struct {
		name string
		caps *detect.Capabilities
		opts func(*Options)
	}
	var machines []machine
	for _, cards := range [][]int{{8000}, {10000}, {12000}, {16000}, {24000}, {12000, 24000, 12000}} {
		for _, ram := range []int{14000, 30000, 60000, 120000} {
			machines = append(machines, machine{fmt.Sprintf("cards %v, RAM %d", cards, ram), minimumTestCaps(ram, cards...), func(*Options) {}})
		}
	}
	for _, widths := range [][]int{{16}, {16, 8}, {16, 8, 8}, {16, 8, 8, 4, 4, 4}} {
		for _, planner := range []bool{true, false} {
			machines = append(machines, machine{fmt.Sprintf("AMD cards %v, card planner %v", widths, planner), subsetTestCaps(widths...), func(o *Options) {
				o.BackendTag, o.BackendHelp = "rocm", ""
				if planner {
					o.CardSubset = &CardSubsetOptions{}
				}
			}})
		}
	}
	// RAM just above the lookup table: with the table in RAM only the cache in
	// RAM still fits, with the table on storage the cache stays on the cards.
	narrow := amdCards(2)
	narrow.RAM = detect.RAMInfo{TotalMB: 63696, FreeMB: 59600}
	machines = append(machines, machine{"two cards, RAM of the table", narrow, func(o *Options) { o.BackendTag, o.BackendHelp = "rocm", "" }})
	tables := func() *ModelProfile { _, m := ngramTableProfiles(); return m }
	models := map[string]func() *ModelProfile{
		"dense 9 GB":        func() *ModelProfile { return minimumTestDense(9000, 262144) },
		"dense 16 GB":       func() *ModelProfile { return minimumTestDense(16000, 262144) },
		"moe 17 GB":         func() *ModelProfile { return minimumTestMoE(40, 400) },
		"moe 90 GB":         func() *ModelProfile { return minimumTestMoE(40, 2200) },
		"moe with a table":  tables,
		"moe, 6 KiB tokens": func() *ModelProfile { return subsetTestModel(48, 1200) },
	}
	contexts := []int{4096, 20000, 32768, 65536, 100000, 131072, 204800, 262144}
	onGPUs := func(s *Strategy) bool {
		return s.KVPlacement == "gpu" && s.Type != DenseCPUOffload && s.Type != CPUOnly
	}
	moved, paged := 0, 0
	for name, model := range models {
		for _, m := range machines {
			for _, quality := range []string{"auto", "mid"} {
				opts := minimumTestOptions(t)
				opts.KVQuality, opts.SparseLookupCapability = quality, SparseLookupFileBacked
				m.opts(&opts)
				at := fmt.Sprintf("%s, %s, cache %s", name, m.name, quality)
				// The longest context with its cache on the GPUs, by paging. A plan
				// without paging may prefer the cache in RAM to one with.
				longest := map[bool]int{}
				if s, err := Compute(m.caps, model(), opts); err == nil && onGPUs(s) {
					longest[s.MMapRequired] = s.ContextSize
				}
				for i := len(contexts) - 1; i >= 0; i-- {
					typed := opts
					typed.ContextSize = contexts[i]
					s, err := Compute(m.caps, model(), typed)
					typed.PlanFallback = true
					before, beforeErr := Compute(m.caps, model(), typed)
					if err != nil {
						if beforeErr == nil {
							t.Errorf("%s: %d tokens could be planned before: %v", at, contexts[i], err)
						}
						continue
					}
					if beforeErr == nil && onGPUs(s) && !onGPUs(before) {
						moved++
						if s.MMapRequired {
							paged++
						}
					}
					if beforeErr == nil && s.MMapRequired && !before.MMapRequired {
						t.Errorf("%s: %d tokens need paging from disk now", at, contexts[i])
					}
					if onGPUs(s) {
						longest[s.MMapRequired] = max(longest[s.MMapRequired], contexts[i])
					} else if contexts[i] <= longest[false] || s.MMapRequired && contexts[i] <= longest[true] {
						t.Errorf("%s: %d tokens on %s (%s, mmap %v), but longer ones stay on the GPUs: %v", at, contexts[i], s.KVPlacement, s.Type, s.MMapRequired, longest)
					}
				}
			}
		}
	}
	if moved < 30 || paged < 5 {
		t.Fatalf("only %d plans keep their cache on the GPUs now, %d of them paged; the grid no longer covers the rule", moved, paged)
	}
}
