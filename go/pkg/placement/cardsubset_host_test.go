package placement

import (
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/raketenkater/ggrun/pkg/detect"
)

// hostSubsetTest is a model of 48 layers with 4200 MiB of experts each, more
// than six cards hold, on cards of these widths.
func hostSubsetTest(t *testing.T, widths ...int) (*detect.Capabilities, *ModelProfile, Options) {
	caps := subsetTestCaps(widths...)
	caps.RAM = detect.RAMInfo{TotalMB: 262144, FreeMB: 235520}
	return caps, subsetTestModel(48, 4200), subsetTestOptions(t)
}

// recordSteps stores the buffers measured under a card plan, by ubatch. With
// experts in RAM the first card's also holds those of a layer, which it copies in.
func recordSteps(t *testing.T, caps *detect.Capabilities, model *ModelProfile, opts Options, s *Strategy, ownerMB map[int]int) {
	t.Helper()
	for step, mb := range ownerMB {
		buffers := map[int]int{}
		for _, dev := range s.Devices {
			buffers[dev] = mb
		}
		if s.NCPUMoE > 0 {
			buffers[s.Devices[0]] += bytesToMiBCeil(routedLayerBytes(model, 0))
		}
		if err := RecordMeasuredComputeBuffers(opts.CacheDir, model, s.ContextSize, step, s.KVQuality, s.KVPlacement,
			cardLayoutScopedTag(ScopedBackendCacheTag("rocm", ""), s.NCPUMoE), caps.GPUs, s.Parallel, buffers); err != nil {
			t.Fatal(err)
		}
	}
}

// saveServed files a plan as the one a start of the launch scope ended with.
func saveServed(t *testing.T, opts Options, model *ModelProfile, s *Strategy) {
	t.Helper()
	record := VerifiedConfigToRecord(VerifiedScopeKeyFor(opts.VerifiedConfigScopeKey, s), model.Basename, s, "engine-a", "/x/llama-server", "", "")
	if _, err := SaveVerifiedConfig(opts.CacheDir, record); err != nil {
		t.Fatal(err)
	}
}

// A start with a card in use or with little free RAM does not hold the later
// ones to its plan.
func TestHostExpertsForgetABadDay(t *testing.T) {
	caps, model, opts := hostSubsetTest(t, 8, 8, 4, 4, 16, 8)
	opts.VerifiedConfigScopeKey, opts.RAMLimitPercent = "launch-scope", 95
	reservedMB := caps.RAM.FreeMB - detect.ApplyRAMLimitPercent(caps, 95).RAM.FreeMB
	recordSteps(t, caps, model, opts, mustCompute(t, caps, model, opts), map[int]int{512: 400, 1024: 700, 2048: 1400})
	good := mustCompute(t, caps, model, opts)
	args := func(s *Strategy) string { return strings.Join(s.Args("m.gguf", 1), " ") }
	for name, day := range map[string]detect.Capabilities{
		"a card in use": {GPUs: slices.Clone(caps.GPUs), RAM: caps.RAM, CPU: caps.CPU},
		"little RAM":    {GPUs: caps.GPUs, RAM: detect.RAMInfo{TotalMB: caps.RAM.TotalMB, FreeMB: good.PlannedHostFootprintMB - 1 + reservedMB}, CPU: caps.CPU},
	} {
		saveServed(t, opts, model, good)
		if name == "a card in use" {
			day.GPUs[5].VRAMUsedMB = 27000
		}
		anew := opts
		anew.SkipVerifiedConfig = true // as after the memory check refused the good plan
		bad := mustCompute(t, &day, model, anew)
		if bad.NCPUMoE == 0 || len(bad.Devices) == len(good.Devices) && bad.UBatchSize == good.UBatchSize {
			t.Fatalf("%s changes nothing: %s", name, args(bad))
		}
		// The memory check moved that start to another split. Every further day like it
		// starts with this one.
		planned := bad
		for short := 500; args(bad) == args(planned); short += 500 {
			anew.CardSubset = &CardSubsetOptions{Refused: []CardSubsetRefusal{{Plan: planned, ShortMB: map[int]int{planned.Devices[len(planned.Devices)-1]: short}}}}
			bad = mustCompute(t, &day, model, anew)
		}
		if bad.NCPUMoE == 0 {
			t.Fatalf("%s: no plan with experts in RAM after a refusal: %s", name, args(bad))
		}
		for range 2 {
			saveServed(t, opts, model, bad)
			s := mustCompute(t, &day, model, opts)
			if !strings.Contains(s.LayoutNote, "as at the last start") || args(s) != args(bad) {
				t.Fatalf("%s, once more (%s)\n%s\nafter\n%s", name, s.LayoutNote, args(s), args(bad))
			}
			bad = s
		}
		if s := mustCompute(t, caps, model, opts); args(s) != args(good) {
			t.Errorf("%s is over, but (%s)\n%s\ninstead of\n%s", name, s.LayoutNote, args(s), args(good))
		}
	}
}

// A model whose weights fit, but by the estimate not its buffers: the memory
// check is asked with every expert on the cards, with one card and with three, at
// a typed batch size too. Only what it measures sends experts to RAM.
func TestCardSubsetAsksBeforeExpertsGoToRAM(t *testing.T) {
	const asks = "the memory check decides"
	for _, c := range []struct {
		widths   []int
		expertMB int64
	}{{[]int{8}, 500}, {[]int{8, 4, 16}, 1750}} {
		caps, model, opts := subsetTestCaps(c.widths...), subsetTestModel(48, c.expertMB), subsetTestOptions(t)
		s := mustCompute(t, caps, model, opts)
		if s.NCPUMoE != 0 || len(s.Devices) != len(c.widths) || s.ContextSize != cardSubsetContextFloor || !strings.Contains(s.LayoutNote, asks) {
			t.Fatalf("%d cards: %v with %d layers in RAM, %d tokens (%s)", len(c.widths), s.Devices, s.NCPUMoE, s.ContextSize, s.LayoutNote)
		}
		typed := opts
		typed.UBatchSize, typed.UBatchSizeExplicit = 2048, true
		if s := mustCompute(t, caps, model, typed); s.NCPUMoE != 0 || s.UBatchSize != 2048 || !strings.Contains(s.LayoutNote, asks) {
			t.Fatalf("typed step: %d of 2048 with %d layers in RAM (%s)", s.UBatchSize, s.NCPUMoE, s.LayoutNote)
		}

		// The next start knows the measured buffers: the same plan without a question.
		recordSteps(t, caps, model, opts, s, map[int]int{s.UBatchSize: 700})
		if again := mustCompute(t, caps, model, opts); strings.Contains(again.LayoutNote, asks) || !slices.Equal(again.Args("m.gguf", 1), s.Args("m.gguf", 1)) {
			t.Fatalf("measured (%s)\n%v\nafter\n%v", again.LayoutNote, again.Args("m.gguf", 1), s.Args("m.gguf", 1))
		}
		recordSteps(t, caps, model, opts, s, map[int]int{s.UBatchSize: 9000})
		if s := mustCompute(t, caps, model, opts); s.NCPUMoE == 0 || strings.Contains(s.LayoutNote, asks) {
			t.Fatalf("too large by measurement: %d layers in RAM (%s)", s.NCPUMoE, s.LayoutNote)
		}
		// Once it served, no price moves its experts, only the check itself.
		opts.VerifiedConfigScopeKey = "launch-scope"
		saveServed(t, opts, model, s)
		again := mustCompute(t, caps, model, opts)
		if !again.VerifiedConfigReused || !slices.Equal(again.Args("m.gguf", 1), s.Args("m.gguf", 1)) {
			t.Fatalf("%d layers in RAM after a start with none (%s)", again.NCPUMoE, again.LayoutNote)
		}
		opts.CardSubset.Refused = []CardSubsetRefusal{{Plan: again}}
		if s := mustCompute(t, caps, model, opts); s.NCPUMoE == 0 {
			t.Fatalf("refused and still without experts in RAM (%s)", s.LayoutNote)
		}
	}
}

// A refused question about a model that nearly fits is answered with one more cut
// of the same cards, then with the smaller batch pair; only then do experts go to
// RAM. What a plan with a larger context lacked does not count.
func TestCardSubsetNearFitAnswersRefusals(t *testing.T) {
	refuse := func(caps *detect.Capabilities, model *ModelProfile, opts *Options, plan *Strategy, short map[int]int) *Strategy {
		t.Helper()
		opts.CardSubset.Refused = append(opts.CardSubset.Refused, CardSubsetRefusal{Plan: plan, ShortMB: short})
		return mustCompute(t, caps, model, *opts)
	}
	caps, model, opts := subsetTestCaps(8, 4, 16), subsetTestModel(48, 1720), subsetTestOptions(t)
	first := mustCompute(t, caps, model, opts)
	larger := *first
	larger.ContextSize += 51200
	if s := refuse(caps, model, &opts, &larger, map[int]int{0: 9000}); !slices.Equal(s.Args("m.gguf", 1), first.Args("m.gguf", 1)) {
		t.Fatalf("after a refusal at %d tokens: %d with %d layers in RAM (%s)", larger.ContextSize, s.ContextSize, s.NCPUMoE, s.LayoutNote)
	}
	recordSteps(t, caps, model, opts, first, map[int]int{first.UBatchSize: 400})
	second := refuse(caps, model, &opts, first, map[int]int{2: 600})
	if second.NCPUMoE != 0 || second.ContextSize != first.ContextSize || second.TensorSplit[2] >= first.TensorSplit[2] {
		t.Fatalf("card 2 is short: split %v after %v, %d layers in RAM (%s)", second.TensorSplit, first.TensorSplit, second.NCPUMoE, second.LayoutNote)
	}
	inRAM := refuse(caps, model, &opts, second, map[int]int{2: 600})
	if inRAM.NCPUMoE == 0 {
		t.Fatalf("a third cut %v (%s)", inRAM.TensorSplit, inRAM.LayoutNote)
	}
	// How much those plans lacked does not price the ones with experts in RAM.
	opts.CardSubset.Refused[2].ShortMB = map[int]int{2: 20000}
	if s := mustCompute(t, caps, model, opts); s.NCPUMoE != inRAM.NCPUMoE {
		t.Fatalf("%d layers in RAM, not %d", s.NCPUMoE, inRAM.NCPUMoE)
	}

	caps, model, opts = subsetTestCaps(8), subsetTestModel(48, 400), subsetTestOptions(t)
	if err := RecordRuntimeGraphGrowth(opts.CacheDir, model, 4096, 512, "q8_0", "gpu", cardLayoutScopedTag(ScopedBackendCacheTag("rocm", ""), 0),
		caps.GPUs, 1, map[int]int{0: 5000}); err != nil {
		t.Fatal(err)
	}
	s := mustCompute(t, caps, model, opts)
	for _, step := range []int{1024, 512} {
		if s.UBatchSize != step || s.NCPUMoE != 0 {
			t.Fatalf("step %d with %d layers in RAM instead of %d with none (%s)", s.UBatchSize, s.NCPUMoE, step, s.LayoutNote)
		}
		s = refuse(caps, model, &opts, s, map[int]int{0: 2000})
	}
	if s.NCPUMoE == 0 {
		t.Fatalf("asked a third time (%s)", s.LayoutNote)
	}
}

// When nothing holds the minimum for every typed slot, the slots stay and share
// one: every expert stays on the cards, and the line says what a slot gets.
func TestCardSubsetSlotsShareTheMinimum(t *testing.T) {
	caps, model, opts := subsetTestCaps(8, 8, 16), subsetTestModel(48, 480), subsetTestOptions(t)
	model.MeasuredKVBytesPerTok = map[string]float64{"f16": 520 * 1024, "q8_0": 260 * 1024}
	opts.Parallel, opts.VerifiedConfigScopeKey = 2, "launch-scope"
	shared := func(s *Strategy) bool {
		return len(s.Devices) == 3 && s.NCPUMoE == 0 && s.Parallel == 2 && s.ContextSize >= cardSubsetContextFloor &&
			strings.Contains(s.LayoutNote, fmt.Sprintf("each of the 2 slots gets %d tokens, below the minimum of 204800", s.ContextSize/2))
	}
	first := mustCompute(t, caps, model, opts)
	if !shared(first) {
		t.Fatalf("%v with %d layers in RAM, %d tokens for %d slots (%s)", first.Devices, first.NCPUMoE, first.ContextSize, first.Parallel, first.LayoutNote)
	}
	// Buffers of plans with experts in RAM, which are tried before, do not price it.
	for _, ctx := range []int{32768, 65536, 131072} {
		if err := RecordMeasuredComputeBuffers(opts.CacheDir, model, ctx, 512, "q8_0", "gpu", cardLayoutScopedTag(ScopedBackendCacheTag("rocm", ""), 1),
			caps.GPUs, 2, map[int]int{0: 9000, 1: 9000, 2: 9000}); err != nil {
			t.Fatal(err)
		}
	}
	for range 2 {
		if s := mustCompute(t, caps, model, opts); !shared(s) || !slices.Equal(s.Args("m.gguf", 1), first.Args("m.gguf", 1)) {
			t.Fatalf("the next start: %v (%s)", s.Args("m.gguf", 1), s.LayoutNote)
		}
		saveServed(t, opts, model, first)
	}
	// Refused with the whole minimum, that plan is the next one; refused itself, it
	// gives up context.
	whole := *first
	whole.ContextSize, whole.NCPUMoE = 2*cardSubsetContextFloor, 3
	opts.CardSubset.Refused = []CardSubsetRefusal{{Plan: &whole, ShortMB: map[int]int{0: 60000}}}
	if s := mustCompute(t, caps, model, opts); !slices.Equal(s.Args("m.gguf", 1), first.Args("m.gguf", 1)) {
		t.Fatalf("after a refused %d tokens: %v (%s)", whole.ContextSize, s.Args("m.gguf", 1), s.LayoutNote)
	}
	opts.CardSubset.Refused = append(opts.CardSubset.Refused, CardSubsetRefusal{Plan: first, ShortMB: map[int]int{2: 1000}})
	if s := mustCompute(t, caps, model, opts); !shared(s) || s.ContextSize >= first.ContextSize {
		t.Fatalf("refused at %d tokens: %d on %v (%s)", first.ContextSize, s.ContextSize, s.Devices, s.LayoutNote)
	}

	// When every plan is refused, none comes back: first those with the whole
	// minimum, then the shared one, then the general planner.
	caps, model, opts = subsetTestCaps(8, 8, 16), subsetTestModel(48, 1200), subsetTestOptions(t)
	opts.Parallel = 2
	seen, last := map[string]bool{}, math.MaxInt
	for {
		s := mustCompute(t, caps, model, opts)
		argv := strings.Join(s.Args("m.gguf", 1), " ")
		if len(s.Devices) == 0 {
			break
		}
		if seen[argv] || len(seen) > 40 || s.ContextSize >= 2*cardSubsetContextFloor && last < 2*cardSubsetContextFloor {
			t.Fatalf("plan %d with %d tokens after %d comes back: %s", len(seen), s.ContextSize, last, argv)
		}
		seen[argv], last = true, s.ContextSize
		opts.CardSubset.Refused = append(opts.CardSubset.Refused, CardSubsetRefusal{Plan: s, ShortMB: map[int]int{s.Devices[0]: 2000}})
	}
	if last >= 2*cardSubsetContextFloor || last < cardSubsetContextFloor {
		t.Fatalf("the last of %d plans on the cards has %d tokens", len(seen), last)
	}
}

// The plan a start ended with is served again by the next one, step, layers and
// split, although that start's refusal is forgotten and it left other buffers.
// Much more free card memory plans anew.
func TestHostExpertsServeTheSavedPlan(t *testing.T) {
	for name, after := range map[string]map[int]int{"smaller buffers": {}, "another step": {2048: 16000}} {
		t.Run(name, func(t *testing.T) {
			caps, model, opts := hostSubsetTest(t, 8, 8, 4, 4, 16, 8)
			opts.VerifiedConfigScopeKey = "launch-scope"
			recordSteps(t, caps, model, opts, mustCompute(t, caps, model, opts), map[int]int{512: 400, 1024: 700, 2048: 1400})
			refused := opts
			refused.CardSubset = &CardSubsetOptions{Refused: []CardSubsetRefusal{{Plan: mustCompute(t, caps, model, opts), ShortMB: map[int]int{4: 5000}}}}
			served := mustCompute(t, caps, model, refused)
			saveServed(t, opts, model, served)
			recordSteps(t, caps, model, opts, served, after)
			if len(after) == 0 {
				live := map[int]int{}
				for _, dev := range served.Devices {
					live[dev] = 200
				}
				if !RunPostLaunchModelProbeMapped(opts.CacheDir, model, served.ContextSize, served.UBatchSize, served.KVQuality, served.KVPlacement,
					cardLayoutScopedTag(ScopedBackendCacheTag("rocm", ""), 1), caps.GPUs, served.Parallel, "log", live, nil) {
					t.Fatal("no live buffers recorded")
				}
			}

			args := func(s *Strategy) string { return strings.Join(s.Args("m.gguf", 1), " ") }
			anew := opts
			anew.SkipVerifiedConfig = true
			if s := mustCompute(t, caps, model, anew); args(s) == args(served) {
				t.Fatal("planned anew it is the same: the case shows nothing")
			}
			if s := mustCompute(t, caps, model, opts); !s.VerifiedConfigReused || args(s) != args(served) || !strings.Contains(s.LayoutNote, "as at the last start") {
				t.Fatalf("(%s)\n%s\nafter\n%s", s.LayoutNote, args(s), args(served))
			}
			for i := range caps.GPUs {
				caps.GPUs[i].VRAMTotalMB += 2048
			}
			if s := mustCompute(t, caps, model, opts); s.VerifiedConfigReused {
				t.Fatalf("kept with 2 GiB more on every card: %d layers in RAM (%s)", s.NCPUMoE, s.LayoutNote)
			}
		})
	}
}

// Every selected card carries layers, the one with the best link first, and no
// split in that order would do with one layer fewer in RAM.
func TestHostExpertsUseEveryCardAndFewLayers(t *testing.T) {
	widths, last := []int{8, 4, 16, 8, 4, 4}, math.MaxInt
	for n := 1; n <= len(widths); n++ {
		caps, model, opts := hostSubsetTest(t, widths[:n]...)
		s := mustCompute(t, caps, model, opts)
		want := []int{0, 1, 2, 3, 4, 5}[:n]
		if n > 2 {
			want = slices.Concat([]int{2, 0, 1}, want[3:])
		}
		if !slices.Equal(s.Devices, want) || s.NCPUMoE < 1 || s.NCPUMoE >= last || s.ContextSize != cardSubsetContextFloor || !s.ContextAuto || s.KVPlacement != "gpu" {
			t.Fatalf("%d cards: devices %v, %d layers in RAM after %d, %d tokens (%s)", n, s.Devices, s.NCPUMoE, last, s.ContextSize, s.LayoutNote)
		}
		last = s.NCPUMoE

		slotMB := func(il, inRAM int) float64 {
			switch {
			case il == model.NumLayers:
				return 500
			case il < inRAM:
				return 65 + 13.0/1024*float64(s.ContextSize)/48
			}
			return 4265 + 13.0/1024*float64(s.ContextSize)/48
		}
		view, _ := deviceView(s, nil)
		cut, _ := residentCutOfSplit(view.TensorSplit, model.NumLayers)
		// Fill card after card with what each has beside its fixed need.
		slot := 0
		for i, dev := range s.Devices {
			room := float64(s.PlanFreeVRAM[dev] - s.subsetNeedMB[dev])
			for il := cut[i]; il < cut[i+1]; il++ {
				room += slotMB(il, s.NCPUMoE)
			}
			for ; slot <= model.NumLayers && slotMB(slot, s.NCPUMoE-1) <= room; slot++ {
				room -= slotMB(slot, s.NCPUMoE-1)
			}
		}
		if s.NCPUMoE > 1 && slot > model.NumLayers {
			t.Errorf("%d cards hold the model with %d layers in RAM, planned %d", n, s.NCPUMoE-1, s.NCPUMoE)
		}
	}
}

// Without measurements the buffers of a large step look several times too big.
// Measured, the largest step wins unless it moves too many experts into RAM.
func TestHostExpertsWeighTheSteps(t *testing.T) {
	for name, c := range map[string]struct {
		ownerMB map[int]int
		want    int
	}{
		"all measured":              {map[int]int{512: 400, 1024: 700, 2048: 1400}, 2048},
		"the largest is too costly": {map[int]int{512: 400, 1024: 700, 2048: 16000}, 1024},
	} {
		t.Run(name, func(t *testing.T) {
			caps, model, opts := hostSubsetTest(t, 8, 8, 4, 4, 16, 8)
			cold := mustCompute(t, caps, model, opts)
			recordSteps(t, caps, model, opts, cold, c.ownerMB)
			s := mustCompute(t, caps, model, opts)
			if s.UBatchSize != c.want || s.BatchSize != 2048 || s.NCPUMoE >= cold.NCPUMoE || !strings.Contains(s.LayoutNote, "stay in RAM") {
				t.Fatalf("step %d of %d with %d layers in RAM, cold step %d with %d (%s)", s.UBatchSize, s.BatchSize, s.NCPUMoE, cold.UBatchSize, cold.NCPUMoE, s.LayoutNote)
			}
			if left := UnmeasuredHostExpertSteps(opts.CacheDir, model, s, cardLayoutScopedTag(ScopedBackendCacheTag("rocm", ""), 1), caps.GPUs); len(left) != 0 {
				t.Fatalf("steps %v count as unmeasured", left)
			}
		})
	}
}

// The launch loads a plan only with room beside it in RAM, more for a typed prompt
// cache. A step that would leave less is not planned.
func TestHostExpertsLeaveTheLaunchItsRoom(t *testing.T) {
	caps, model, opts := hostSubsetTest(t, 8, 8, 4, 4, 16, 8)
	recordSteps(t, caps, model, opts, mustCompute(t, caps, model, opts), map[int]int{512: 400, 1024: 700, 2048: 1400})
	largest := mustCompute(t, caps, model, opts)
	for _, c := range []struct{ headroomMB, cacheMB, wantMB int }{{4096, 0, 4096}, {4096, 9000, 9000}} {
		opts.HostGrowthReserveMB, opts.CacheRAMMB = c.headroomMB, c.cacheMB
		caps.RAM.FreeMB = largest.PlannedHostFootprintMB + c.wantMB - 1
		s := mustCompute(t, caps, model, opts)
		if len(s.Devices) == 0 || s.NCPUMoE == 0 || s.UBatchSize >= largest.UBatchSize || s.PlannedHostFootprintMB+c.wantMB > caps.RAM.FreeMB {
			t.Errorf("%+v: step %d with %d layers and %d MiB in RAM of %d (%s)", c, s.UBatchSize, s.NCPUMoE, s.PlannedHostFootprintMB, caps.RAM.FreeMB, s.LayoutNote)
		}
		caps.RAM.FreeMB++
		if s := mustCompute(t, caps, model, opts); s.UBatchSize != largest.UBatchSize || s.NCPUMoE != largest.NCPUMoE {
			t.Errorf("%+v: step %d with %d layers in RAM, though the largest step fits (%s)", c, s.UBatchSize, s.NCPUMoE, s.LayoutNote)
		}
	}
}

// A card with little memory goes on below the ordinary steps.
func TestHostExpertsTakeASmallStep(t *testing.T) {
	caps, model, opts := hostSubsetTest(t, 8)
	caps.GPUs[0].VRAMUsedMB = caps.GPUs[0].VRAMTotalMB - 13000
	if s := mustCompute(t, caps, model, opts); s.UBatchSize != 256 || len(s.Devices) != 1 || s.ContextSize != cardSubsetContextFloor {
		t.Fatalf("step %d on %v with %d tokens (%s)", s.UBatchSize, s.Devices, s.ContextSize, s.LayoutNote)
	}
}

// An estimated buffer does not know the layer of experts that the first card
// copies in: it is added to that card's price, once, and not to a measured one.
func TestHostExpertsLeaveRoomForTheCopy(t *testing.T) {
	caps, model, opts := hostSubsetTest(t, 8, 8, 4, 4, 16, 8)
	opts.UBatchSize, opts.UBatchSizeExplicit = 128, true
	cold := mustCompute(t, caps, model, opts)
	recordSteps(t, caps, model, opts, cold, map[int]int{128: firstLaunchComputeBufMB(model, 128)})
	measured := mustCompute(t, caps, model, opts)
	if cold.NCPUMoE == 0 || !slices.Equal(cold.Args("m.gguf", 8081), measured.Args("m.gguf", 8081)) {
		t.Fatalf("estimated\n%v\nmeasured\n%v", cold.Args("m.gguf", 8081), measured.Args("m.gguf", 8081))
	}
}

// Of two plans at most one is better: a larger step may need up to one and a half
// times the expert memory in RAM, with the same step less is better.
func TestBetterHostExpertPlan(t *testing.T) {
	plan := func(step, ramMB int) *Strategy { return &Strategy{UBatchSize: step, ReclaimableHostWeightsMB: ramMB} }
	for _, c := range []struct {
		a, b   *Strategy
		better bool
	}{
		{plan(2048, 15000), plan(1024, 10000), true},
		{plan(2048, 15001), plan(1024, 10000), false},
		{plan(1024, 10000), plan(2048, 15001), true},
		{plan(1024, 10000), plan(2048, 15000), false},
		{plan(1024, 10000), plan(1024, 14000), true},
		{plan(1024, 10000), plan(1024, 10000), false},
	} {
		if got := BetterHostExpertPlan(c.a, c.b); got != c.better || got && BetterHostExpertPlan(c.b, c.a) {
			t.Errorf("step %d with %d MiB against step %d with %d MiB: %v", c.a.UBatchSize, c.a.ReclaimableHostWeightsMB, c.b.UBatchSize, c.b.ReclaimableHostWeightsMB, got)
		}
	}
}

// The minimum context is one agent's. A typed slot count is kept and gets it for
// every slot, on more cards or with experts in RAM; an automatic one costs
// neither.
func TestCardSubsetMinimumCountsPerSlot(t *testing.T) {
	for _, c := range []struct {
		expertMB     int64
		typed, auto  int
		cards, slots int
		inRAM        bool
	}{
		{1680, 1, 0, 3, 1, false},
		{1680, 4, 0, 4, 4, false},
		{1680, 0, 4, 3, 4, false},
		{2950, 1, 0, 5, 1, false},
		{2950, 4, 0, 5, 4, true},
		{2950, 0, 4, 5, 1, false},
	} {
		caps, model, opts := subsetTestCaps(8, 8, 4, 4, 16), subsetTestModel(48, c.expertMB), subsetTestOptions(t)
		opts.Parallel, opts.AutoParallel, opts.ParallelSlotTarget = max(c.typed, c.auto), c.auto > 0, 65536
		s := mustCompute(t, caps, model, opts)
		if len(s.Devices) != c.cards || s.Parallel != c.slots || s.ContextSize < max(1, c.typed)*cardSubsetContextFloor || s.NCPUMoE > 0 != c.inRAM {
			t.Errorf("%d MiB for %d typed or %d automatic slots: %d cards, %d slots, %d tokens, %d layers in RAM (%s)", c.expertMB, c.typed, c.auto,
				len(s.Devices), s.Parallel, s.ContextSize, s.NCPUMoE, s.LayoutNote)
		}
	}
}

// What the user typed stays as typed.
func TestHostExpertsKeepTypedValues(t *testing.T) {
	caps, model, opts := hostSubsetTest(t, 8, 8, 4, 4, 16, 8)
	opts.ContextSize = 65536
	opts.UBatchSize, opts.UBatchSizeExplicit = 768, true
	opts.BatchSize, opts.BatchSizeExplicit = 1536, true
	s := mustCompute(t, caps, model, opts)
	if s.NCPUMoE == 0 || s.ContextSize != 65536 || s.ContextAuto || s.UBatchSize != 768 || s.BatchSize != 1536 || s.KVPlacement != "gpu" {
		t.Fatalf("%d layers in RAM, %d tokens (auto %v), batch %d/%d, KV %s (%s)", s.NCPUMoE, s.ContextSize, s.ContextAuto, s.BatchSize, s.UBatchSize, s.KVPlacement, s.LayoutNote)
	}
	opts = subsetTestOptions(t)
	opts.CardSubset.Mode, opts.CardSubset.Cards = "layer", 3
	if s := mustCompute(t, caps, model, opts); s.NCPUMoE == 0 || !slices.Equal(s.Devices, []int{4, 0, 1}) {
		t.Fatalf("restricted to three cards: %v with %d layers in RAM (%s)", s.Devices, s.NCPUMoE, s.LayoutNote)
	}
}

// A card that was short leaves more experts in RAM, not less context.
func TestHostExpertsAnswerAShortage(t *testing.T) {
	caps, model, opts := hostSubsetTest(t, 8, 8, 4, 4, 16, 8)
	opts.UBatchSize, opts.UBatchSizeExplicit = 1024, true
	recordSteps(t, caps, model, opts, mustCompute(t, caps, model, opts), map[int]int{1024: 700})
	first := mustCompute(t, caps, model, opts)
	short := 1
	for _, dev := range first.Devices {
		short += first.PlanFreeVRAM[dev] - first.subsetNeedMB[dev]
	}
	opts.CardSubset.Refused = []CardSubsetRefusal{{Plan: first, ShortMB: map[int]int{2: short}}}
	next := mustCompute(t, caps, model, opts)
	if more := next.NCPUMoE - first.NCPUMoE; more < 1 || more > 2 || next.ContextSize != first.ContextSize {
		t.Fatalf("%d layers in RAM with %d tokens after %d with %d", next.NCPUMoE, next.ContextSize, first.NCPUMoE, first.ContextSize)
	}

	// One refusal teaches every card it names: each gives up a layer at once.
	every := map[int]int{}
	for _, dev := range first.Devices {
		every[dev] = 4300
	}
	opts.CardSubset.Refused = []CardSubsetRefusal{{Plan: first, ShortMB: every}}
	next = mustCompute(t, caps, model, opts)
	full := func(s *Strategy, dev int) float64 { // layers with their experts
		if dev == s.Devices[0] {
			return s.TensorSplit[dev] - float64(s.NCPUMoE)
		}
		return s.TensorSplit[dev]
	}
	for _, dev := range first.Devices {
		if full(next, dev) > full(first, dev)-1 {
			t.Errorf("card %d keeps %.1f of %.1f layers after a shortage of 4300 MiB", dev, full(next, dev), full(first, dev))
		}
	}
}

// What was measured with experts in RAM prices no plan without them.
func TestHostExpertsEvidenceHasItsOwnScope(t *testing.T) {
	caps, _, opts := hostSubsetTest(t, 8, 8, 4, 4, 16)
	model := subsetTestModel(48, 1200) // fits
	s := mustCompute(t, caps, model, opts)
	host := *s
	host.NCPUMoE = 3
	recordSteps(t, caps, model, opts, &host, map[int]int{s.UBatchSize: 12000})
	tag := cardLayoutScopedTag(ScopedBackendCacheTag("rocm", ""), host.NCPUMoE)
	if err := RecordRuntimeGraphGrowth(opts.CacheDir, model, 4096, s.UBatchSize, s.KVQuality, s.KVPlacement, tag, caps.GPUs, s.Parallel, map[int]int{0: 9000}); err != nil {
		t.Fatal(err)
	}
	if _, o := strategyAccounting(model, &host, opts); backendCacheTag(o) != tag {
		t.Fatalf("a plan with experts in RAM reads the evidence of %q, not %q", backendCacheTag(o), tag)
	}
	if sameCardLayout(&host, s) || LayoutResultFor(model, &host, "engine-a", caps.GPUs) != nil {
		t.Fatal("experts in RAM count as the same layout, or as a layout result")
	}
	same := mustCompute(t, caps, model, opts)
	if s.NCPUMoE != 0 || !slices.Equal(same.Args("m.gguf", 8081), s.Args("m.gguf", 8081)) {
		t.Fatalf("changed\n%v\nto\n%v", s.Args("m.gguf", 8081), same.Args("m.gguf", 8081))
	}
	if a, b := VerifiedScopeKeyFor("key", s), VerifiedScopeKeyFor("key", &host); a == b || a == "key" || b == "key" {
		t.Fatalf("verified records share a key: %q %q", a, b)
	}
}
