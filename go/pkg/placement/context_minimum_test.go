package placement

import (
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

// planAndFallback plans the same launch with the minimum per agent and without.
func planAndFallback(t *testing.T, caps *detect.Capabilities, model func() *ModelProfile, opts Options) (got, before *Strategy) {
	t.Helper()
	got, err := Compute(caps, model(), opts)
	if err != nil {
		t.Fatal(err)
	}
	opts.PlanFallback = true
	if before, err = Compute(caps, model(), opts); err != nil {
		t.Fatal(err)
	}
	if before.Fallback != nil {
		t.Fatalf("the fallback plan has a fallback itself: %+v", before.Fallback)
	}
	return got, before
}

// The order of the search: the minimum with the cache on the GPUs in every
// allowed cache type and experts in RAM as needed, then with the help of RAM.
func TestAutomaticContextReachesTheMinimumPerAgent(t *testing.T) {
	small := func() *ModelProfile { return minimumTestDense(6000, 262144) }
	medium := func() *ModelProfile { return minimumTestDense(12000, 262144) }
	experts := func() *ModelProfile { return minimumTestMoE(40, 400) }
	for _, tc := range []struct {
		name    string
		model   func() *ModelProfile
		caps    *detect.Capabilities
		quality string
		minimum int
		grows   bool
		kv, at  string
		kind    StrategyType
	}{
		{"dense model on its card with the smaller cache type", small, minimumTestCaps(60000, 16000), "", AgentContextMinimum, true, "q4_0", "gpu", SingleGPU},
		{"dense model with layers in RAM", medium, minimumTestCaps(60000, 16000), "", AgentContextMinimum, false, "q4_0", "gpu", DenseCPUOffload},
		{"dense model with a fixed cache type", small, minimumTestCaps(60000, 16000), "mid", AgentContextMinimum, false, "q8_0", "cpu", DenseCPUOffload},
		{"model with a smaller limit", func() *ModelProfile { return minimumTestDense(6000, 131072) }, minimumTestCaps(60000, 16000), "", 131072, false, "q4_0", "gpu", SingleGPU},
		{"experts in RAM, cache on the card", experts, minimumTestCaps(60000, 12000), "", AgentContextMinimum, false, "q4_0", "gpu", MoEOffload},
		{"cache in RAM", experts, minimumTestCaps(60000, 8000), "", AgentContextMinimum, false, "q8_0", "cpu", MoEOffload},
		{"no card", small, minimumTestCaps(20000), "", AgentContextMinimum, false, "q4_0", "cpu", CPUOnly},
	} {
		t.Run(tc.name, func(t *testing.T) {
			opts := minimumTestOptions(t)
			opts.KVQuality = tc.quality
			opts.DenseCPUOffloadPrompt = func(int, int) bool {
				t.Error("the raise asked for system RAM; it must keep the plan it has instead")
				return false
			}
			got, before := planAndFallback(t, tc.caps, tc.model, opts)
			if before.ContextSize >= tc.minimum {
				t.Fatalf("the case needs a plan below the minimum, got %d", before.ContextSize)
			}
			if got.ContextSize < tc.minimum || !tc.grows && got.ContextSize != tc.minimum {
				t.Errorf("context %d, want the minimum %d (more allowed: %v)", got.ContextSize, tc.minimum, tc.grows)
			}
			if got.KVType != tc.kv || got.KVPlacement != tc.at || got.Type != tc.kind || got.MMapRequired {
				t.Errorf("plan = %s cache on %s, %s, mmap %v; want %s on %s, %s", got.KVType, got.KVPlacement, got.Type, got.MMapRequired, tc.kv, tc.at, tc.kind)
			}
			want := &ContextFit{ContextSize: before.ContextSize, KVType: before.KVType, Tier: before.ContextFitTier}
			if !got.ContextAuto || !reflect.DeepEqual(got.Fallback, want) {
				t.Errorf("fallback = %+v (automatic %v), want the plan without the minimum %+v", got.Fallback, got.ContextAuto, want)
			}
		})
	}
}

// What keeps the plan of before: RAM that does not hold the cache beside the
// launcher's reserve, one memory for GPU and host, an architecture whose cache
// must stay on the GPUs, and a recovery ceiling below the minimum.
func TestMinimumPerAgentKeepsThePlanItCannotImprove(t *testing.T) {
	fixed := func(opts *Options) { opts.KVQuality = "mid" }
	dense := func() *ModelProfile { return minimumTestDense(6000, 262144) }
	experts := func() *ModelProfile { return minimumTestMoE(40, 400) }
	for _, tc := range []struct {
		name   string
		model  func() *ModelProfile
		caps   *detect.Capabilities
		opts   func(*Options)
		raised bool
	}{
		{"RAM holds the cache and the reserve", dense, minimumTestCaps(20500, 16000), fixed, true},
		{"RAM holds the cache but not the reserve", dense, minimumTestCaps(19000, 16000), fixed, false},
		{"a smaller reserve of the launcher counts", dense, minimumTestCaps(19000, 16000), func(o *Options) { fixed(o); o.HostGrowthReserveMB = 2048 }, true},
		{"the GPU uses the host's RAM", dense, func() *detect.Capabilities {
			caps := minimumTestCaps(60000, 16000)
			caps.OS, caps.Arch = "darwin", "arm64"
			return caps
		}(), fixed, false},
		{"the cache may not leave the GPUs", func() *ModelProfile {
			m := experts()
			m.ModelArch = "deepseek4"
			return m
		}, minimumTestCaps(60000, 12000), func(*Options) {}, false},
		{"recovery ruled the minimum out", dense, minimumTestCaps(60000, 16000), func(o *Options) { o.AutoContextMax = AgentContextMinimum - 1 }, false},
		{"recovery allows exactly the minimum", dense, minimumTestCaps(60000, 16000), func(o *Options) { o.AutoContextMax = AgentContextMinimum }, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			opts := minimumTestOptions(t)
			tc.opts(&opts)
			got, before := planAndFallback(t, tc.caps, tc.model, opts)
			if before.ContextSize >= AgentContextMinimum {
				t.Fatalf("the case needs a plan below the minimum, got %d", before.ContextSize)
			}
			if raised := got.ContextSize >= AgentContextMinimum; raised != tc.raised {
				t.Fatalf("context %d (%s cache on %s), without the minimum %d; want raised = %v", got.ContextSize, got.KVType, got.KVPlacement, before.ContextSize, tc.raised)
			}
			if !tc.raised && !reflect.DeepEqual(got, before) {
				t.Errorf("the plan changed although the minimum does not fit:\n got %+v\nwant %+v", got, before)
			}
		})
	}
}

// No machine loses its plan: over many models, cards and RAM sizes the minimum
// only ever adds context, and only to a plan that had less than it.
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
	cards := [][]int{nil, {6000}, {8000}, {12000}, {16000}, {24000}, {12000, 24000, 12000}}
	raised := 0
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
					switch {
					case (err == nil) != (beforeErr == nil):
						t.Errorf("%s: error %v, without the minimum %v", at, err, beforeErr)
					case err != nil:
					case got.Fallback == nil:
						if !reflect.DeepEqual(got, before) {
							t.Errorf("%s: the plan changed without being raised", at)
						}
					default:
						raised++
						if got.ContextSize < MinimumContext(model()) || before.ContextSize >= MinimumContext(model()) || got.MMapRequired {
							t.Errorf("%s: context %d -> %d (mmap required %v)", at, before.ContextSize, got.ContextSize, got.MMapRequired)
						}
					}
				}
			}
		}
	}
	if raised < 30 {
		t.Fatalf("only %d plans were raised; the grid no longer covers the minimum", raised)
	}
}

// A saved plan keeps the note of what it stands for: the next launch starts it
// again and can still give it up. The launch that gives it up plans anew.
func TestSavedRaisedPlanCanBeGivenUp(t *testing.T) {
	model := func() *ModelProfile { return minimumTestMoE(40, 400) }
	caps, opts := minimumTestCaps(60000, 12000), minimumTestOptions(t)
	opts.VerifiedConfigScopeKey = "scope"
	raised, before := planAndFallback(t, caps, model, opts)
	if raised.Fallback == nil {
		t.Fatalf("the case needs a raised plan: %+v", raised)
	}
	record := VerifiedConfigToRecord("scope", model().Basename, raised, "engine", "/x/llama-server", "", "")
	if _, err := SaveVerifiedConfig(opts.CacheDir, record); err != nil {
		t.Fatal(err)
	}
	again, without := planAndFallback(t, caps, model, opts)
	if !again.VerifiedConfigReused || again.ContextSize != raised.ContextSize || !reflect.DeepEqual(again.Fallback, raised.Fallback) {
		t.Errorf("saved plan: reused %v, %d tokens, fallback %+v; want %d and %+v",
			again.VerifiedConfigReused, again.ContextSize, again.Fallback, raised.ContextSize, raised.Fallback)
	}
	if without.VerifiedConfigReused || without.ContextSize != before.ContextSize || without.KVType != before.KVType {
		t.Errorf("giving it up: reused %v, %d tokens in %s; want the plan of before, %d in %s",
			without.VerifiedConfigReused, without.ContextSize, without.KVType, before.ContextSize, before.KVType)
	}
}

// Plans of one model that keep its lookup tables in different places may end at
// the same context. The one that gave up least for it wins; the rest is as
// before.
func TestLookupTiersCompareWhatTheMinimumCost(t *testing.T) {
	at := func(context int, tier string, raised bool) *Strategy {
		s := &Strategy{ContextSize: context, ContextAuto: true, ContextFitTier: tier}
		if raised {
			s.Fallback = &ContextFit{ContextSize: context / 2}
		}
		return s
	}
	best := []*Strategy{
		at(2*AgentContextMinimum, "memory-resident", false),
		at(AgentContextMinimum, "memory-resident", false),
		at(AgentContextMinimum, "gpu-resident", true),
		at(AgentContextMinimum, "memory-resident", true),
		at(AgentContextMinimum/2, "gpu-resident", false),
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
// of the plan of before names it, and PlanFallback still plans that one.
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
			if want := (&ContextFit{ContextSize: tc.context, KVType: before.KVType, Tier: "memory-resident"}); !reflect.DeepEqual(got.Fallback, want) {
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
	for _, cards := range [][]int{{8000}, {12000}, {16000}, {24000}, {12000, 24000, 12000}} {
		for _, ram := range []int{14000, 30000, 120000} {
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
		return s.KVPlacement == "gpu" && !s.MMapRequired && s.Type != DenseCPUOffload && s.Type != CPUOnly
	}
	moved := 0
	for name, model := range models {
		for _, m := range machines {
			for _, quality := range []string{"auto", "mid"} {
				opts := minimumTestOptions(t)
				opts.KVQuality, opts.SparseLookupCapability = quality, SparseLookupFileBacked
				m.opts(&opts)
				at := fmt.Sprintf("%s, %s, cache %s", name, m.name, quality)
				longest := 0 // the longest context with its cache on the GPUs
				if s, err := Compute(m.caps, model(), opts); err == nil && onGPUs(s) {
					longest = s.ContextSize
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
					}
					if beforeErr == nil && s.MMapRequired && !before.MMapRequired {
						t.Errorf("%s: %d tokens need paging from disk now", at, contexts[i])
					}
					if onGPUs(s) {
						longest = max(longest, contexts[i])
					} else if contexts[i] <= longest {
						t.Errorf("%s: %d tokens on %s (%s, mmap %v), but %d stay on the GPUs", at, contexts[i], s.KVPlacement, s.Type, s.MMapRequired, longest)
					}
				}
			}
		}
	}
	if moved < 30 {
		t.Fatalf("only %d plans keep their cache on the GPUs now; the grid no longer covers the rule", moved)
	}
}
