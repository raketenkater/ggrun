package placement

import (
	"cmp"
	"fmt"
	"math/rand"
	"path/filepath"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/raketenkater/ggrun/pkg/detect"
)

const argvMiB = int64(1 << 20)

// subsetTestModel is an MoE of layers blocks with expertMB of routed experts
// each, a small backbone and 13 KiB of q8_0 KV per token.
func subsetTestModel(layers int, expertMB int64) *ModelProfile {
	m := &ModelProfile{
		Path: "subset-moe.gguf", Name: "subset-moe", Basename: "subset-moe", ModelArch: "qwen3moe",
		NumLayers: layers, IsMoE: true, HiddenSize: 2048, EmbeddingLength: 2048,
		HeadCountKV: 4, KeyLength: 128, ValueLength: 128, ContextSize: 262144, CTXTrain: 262144,
		MeasuredKVBytesPerTok: map[string]float64{"f16": 26 * 1024, "q8_0": 13 * 1024},
	}
	for range layers {
		m.NonExpertLayerBytes = append(m.NonExpertLayerBytes, 60*argvMiB)
		m.RoutedExpertLayerBytes = append(m.RoutedExpertLayerBytes, expertMB*argvMiB)
		m.ExpertAuxLayerBytes = append(m.ExpertAuxLayerBytes, 5*argvMiB)
		m.ExpertLayerBytes = append(m.ExpertLayerBytes, expertMB*argvMiB)
	}
	n := int64(layers)
	m.TokenEmbdBytes, m.OutputBytes = 300*argvMiB, 500*argvMiB
	m.ExpertBytes, m.ExpertAuxBytes = n*expertMB*argvMiB, n*5*argvMiB
	m.NonExpertBytes = n*65*argvMiB + 800*argvMiB
	m.SizeBytes = m.NonExpertBytes + m.ExpertBytes
	m.TotalSizeMB = int(m.SizeBytes >> 20)
	return m
}

func subsetTestCaps(widths ...int) *detect.Capabilities {
	caps := &detect.Capabilities{RAM: detect.RAMInfo{TotalMB: 131072, FreeMB: 120000}, CPU: detect.CPUInfo{Cores: 16}}
	for i, width := range widths {
		caps.GPUs = append(caps.GPUs, detect.GPU{
			Index: i, Name: "AMD Test Card", Driver: "amdgpu", VRAMTotalMB: 32752, PCIBusID: fmt.Sprintf("0000:%02x:00.0", i+1),
			PCIGen: 3, PCILanes: width, BandwidthMBps: detect.PCIeLinkMBps(3, width),
		})
	}
	return caps
}

func subsetTestOptions(t *testing.T) Options {
	return Options{Parallel: 1, KVQuality: "q8_0", BackendTag: "rocm", BackendCacheTag: "rocm", BackendIdentity: "engine-a",
		CacheDir: t.TempDir(), CardSubset: &CardSubsetOptions{}}
}

func mustCompute(t *testing.T, caps *detect.Capabilities, model *ModelProfile, opts Options) *Strategy {
	t.Helper()
	s, err := Compute(caps, model, opts)
	if err != nil {
		t.Fatal(err)
	}
	return s
}

func argvValueOf(argv []string, flag string) string {
	if i := slices.Index(argv, flag); i >= 0 && i+1 < len(argv) {
		return argv[i+1]
	}
	return ""
}

// The cards are chosen for the minimum context the user chose.
func TestCardSubsetTakesTheChosenMinimum(t *testing.T) {
	model, caps := subsetTestModel(48, 1200), subsetTestCaps(8, 8, 8, 4, 16)
	for chosen, want := range map[int]string{0: "hold 204800 tokens", 65536: "hold 65536 tokens", 1 << 40: "hold 262144 tokens"} {
		opts := subsetTestOptions(t)
		opts.ContextMinimum = chosen
		if s := mustCompute(t, caps, model, opts); !strings.Contains(s.LayoutNote, want) {
			t.Errorf("minimum %d: %q, want %q", chosen, s.LayoutNote, want)
		}
	}
}

func TestCardSubsetTakesTheFewestCardsWithTheBestLinks(t *testing.T) {
	model := subsetTestModel(48, 1200)
	for _, c := range []struct {
		name   string
		widths []int
		change func([]detect.GPU)
		want   []int
	}{
		{name: "widths", widths: []int{8, 8, 4, 4, 16, 1}, want: []int{0, 1, 4}},
		{name: "equal links go by address", widths: []int{8, 8, 8, 8}, want: []int{0, 1, 2}},
		{name: "the narrowest hop to the root counts", widths: []int{16, 16, 16, 16}, want: []int{1, 2, 3},
			change: func(g []detect.GPU) { g[0].RootLinkGen, g[0].RootLinkWidth = 3, 1 }},
		{name: "generation counts too", widths: []int{8, 8, 8, 4}, want: []int{1, 2, 3},
			change: func(g []detect.GPU) { g[3].PCIGen, g[0].PCIGen = 5, 2 }},
		{name: "then free memory", widths: []int{8, 8, 8, 8}, want: []int{0, 2, 3},
			change: func(g []detect.GPU) { g[1].VRAMUsedMB = 3000 }},
		{name: "a few MiB do not reorder equal cards", widths: []int{8, 8, 8, 8}, want: []int{0, 1, 2},
			change: func(g []detect.GPU) { g[0].VRAMUsedMB = 20 }},
		{name: "a full card is passed over", widths: []int{8, 16, 8, 8}, want: []int{0, 2, 3},
			change: func(g []detect.GPU) { g[1].VRAMUsedMB = 30000 }},
	} {
		t.Run(c.name, func(t *testing.T) {
			caps := subsetTestCaps(c.widths...)
			if c.change != nil {
				c.change(caps.GPUs)
			}
			s := mustCompute(t, caps, model, subsetTestOptions(t))
			if !slices.Equal(s.Devices, c.want) {
				t.Fatalf("devices %v, want %v (%s)", s.Devices, c.want, s.LayoutNote)
			}
			if s.ContextSize < AgentContextMinimum || !s.ContextAuto || s.KVPlacement != "gpu" || s.NCPUMoE != 0 || s.OTString != "" {
				t.Fatalf("plan ctx=%d auto=%v kv=%s ncpumoe=%d ot=%q", s.ContextSize, s.ContextAuto, s.KVPlacement, s.NCPUMoE, s.OTString)
			}
			if want := fmt.Sprintf("%d of %d cards", len(c.want), len(c.widths)); !strings.Contains(s.LayoutNote, want) {
				t.Fatalf("note %q lacks %q", s.LayoutNote, want)
			}
		})
	}
}

// Whatever the model, the cards and the context: the emitted split covers all
// layers on exactly the chosen cards, no card is over its budget, and every
// other card has zero use. Only a plan the memory check still decides may lack
// room for its estimated buffer. Experts in RAM are those of the first card's
// first layers, at exactly the context asked for.
func TestCardSubsetPlanProperties(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	planned, inRAM, unproven := 0, 0, 0
	for range 60 {
		widths := make([]int, 1+rng.Intn(6))
		for i := range widths {
			widths[i] = []int{1, 4, 8, 16}[rng.Intn(4)]
		}
		caps := subsetTestCaps(widths...)
		for i := range caps.GPUs {
			caps.GPUs[i].VRAMUsedMB = rng.Intn(9000)
		}
		model := subsetTestModel(20+rng.Intn(40), int64(300+rng.Intn(1800)))
		opts := subsetTestOptions(t)
		if rng.Intn(2) == 0 {
			opts.ContextSize = 1024 * (1 + rng.Intn(256))
		}
		s, note := planCardSubset(caps, model, opts)
		if s == nil {
			if !strings.Contains(note, "the general planner runs") {
				t.Fatalf("no plan and no reason: %q", note)
			}
			continue
		}
		planned++
		if opts.ContextSize > 0 && s.ContextSize != opts.ContextSize || opts.ContextSize == 0 && s.ContextSize < AgentContextMinimum {
			t.Fatalf("context %d for request %d", s.ContextSize, opts.ContextSize)
		}
		AnalyzeStrategy(caps, model, s, opts)
		ledger := s.ResourceLedger
		argv := s.Args(model.Path, 8081)
		names := strings.Split(argvValueOf(argv, "--device"), ",")
		split := parseTensorSplit(argvValueOf(argv, "--tensor-split"))
		if len(names) != len(s.Devices) || len(split) != len(s.Devices) || argvValueOf(argv, "--split-mode") != "layer" ||
			argvValueOf(argv, "-ot") != "" || (argvValueOf(argv, "--n-cpu-moe") != "") != (s.NCPUMoE > 0) {
			t.Fatalf("devices %v argv %v", s.Devices, argv)
		}
		cut, ok := residentCutOfSplit(split, model.NumLayers)
		if !ok || cut[len(cut)-1] != model.NumLayers+1 {
			t.Fatalf("split %v does not cover %d layers and the output", split, model.NumLayers)
		}
		if n := s.NCPUMoE; n > 0 {
			inRAM++
			best := slices.IndexFunc(rankCards(caps.GPUs), func(dev int) bool { return slices.Contains(s.Devices, dev) })
			expertsMB := n * int(model.RoutedExpertLayerBytes[0]>>20)
			if cut[1] < n || s.Devices[0] != rankCards(caps.GPUs)[best] || !slices.IsSorted(s.Devices[1:]) ||
				s.ContextSize != cmp.Or(opts.ContextSize, AgentContextMinimum) || argvValueOf(argv, "--n-cpu-moe") != strconv.Itoa(n) {
				t.Fatalf("%d layers in RAM, cut %v, devices %v at %d tokens: %v", n, cut, s.Devices, s.ContextSize, argv)
			}
			if s.ReclaimableHostWeightsMB != expertsMB || s.PlannedHostFootprintMB < expertsMB || s.PlannedHostFootprintMB > caps.RAM.FreeMB || s.MMap {
				t.Fatalf("%d MiB of experts, host footprint %d of %d MiB, mmap %v", expertsMB, s.PlannedHostFootprintMB, caps.RAM.FreeMB, s.MMap)
			}
		}
		asks := strings.Contains(note, "the memory check decides")
		if asks {
			unproven++
		}
		for i := range caps.GPUs {
			used, row := slices.Contains(s.Devices, i), ledger.Devices[i]
			if asks {
				row.SlackMB += row.GraphMB
			}
			if used != slices.Contains(names, fmt.Sprintf("ROCm%d", i)) || used != (s.TensorSplit[i] > 0) || used != row.Active {
				t.Fatalf("card %d used=%v names=%v split=%v row=%+v", i, used, names, s.TensorSplit, row)
			}
			if used && (row.SlackMB < 0 || s.subsetNeedMB[i] > caps.GPUs[i].VRAMFreeMB()) || !used && row.RequiredMB != 0 {
				t.Fatalf("card %d of %v: need %d of %d MiB, row %+v", i, s.Devices, s.subsetNeedMB[i], caps.GPUs[i].VRAMFreeMB(), row)
			}
		}
	}
	if planned < 40 || inRAM < 10 || planned-inRAM < 20 || unproven < 1 {
		t.Fatalf("only %d plans, %d with experts in RAM, %d for the memory check to decide", planned, inRAM, unproven)
	}
}

// The class gate: every other request gets exactly the general planner's plan.
// An MoE model on AMD cards is told why.
func TestCardSubsetLeavesOtherRequestsAlone(t *testing.T) {
	for _, c := range []struct {
		name, note string
		change     func(*detect.Capabilities, *ModelProfile, *Options)
	}{
		{"dense", "", func(_ *detect.Capabilities, m *ModelProfile, _ *Options) {
			m.IsMoE, m.ExpertBytes, m.ExpertLayerBytes, m.RoutedExpertLayerBytes = false, 0, nil, nil
			m.SizeBytes, m.TotalSizeMB = m.NonExpertBytes, int(m.NonExpertBytes>>20)
		}},
		{"another vendor", "", func(c *detect.Capabilities, _ *ModelProfile, _ *Options) { c.GPUs[2].Driver = "nvidia" }},
		{"no AMD card", "", func(c *detect.Capabilities, _ *ModelProfile, _ *Options) {
			for i := range c.GPUs {
				c.GPUs[i].Driver = "nvidia"
			}
		}},
		{"no GPU", "", func(c *detect.Capabilities, _ *ModelProfile, _ *Options) { c.GPUs = nil }},
		{"CPU mode", "", func(_ *detect.Capabilities, _ *ModelProfile, o *Options) { o.CPUMode = true }},
		{"typed placement", "the command line places the layers", func(_ *detect.Capabilities, _ *ModelProfile, o *Options) { o.CardSubset.UserPlaced = true }},
		{"KV on the CPU", "the KV cache is not on the cards", func(_ *detect.Capabilities, _ *ModelProfile, o *Options) { o.KVPlacement = "cpu" }},
		{"companion", "a companion model", func(_ *detect.Capabilities, _ *ModelProfile, o *Options) {
			o.Companions = []CompanionReservation{{Name: "reviewer", VRAMMB: 2000}}
		}},
		{"an MTP head found in the model", "a draft model or MTP head (--spec off drops it)", func(_ *detect.Capabilities, m *ModelProfile, o *Options) {
			m.NextNPredictLayers = 1
			o.SpecMode, o.BackendHelp = "mtp", "--spec-type draft-mtp --spec-draft-model"
		}},
		{"unknown layer sizes", "known sizes", func(_ *detect.Capabilities, m *ModelProfile, _ *Options) { m.NonExpertLayerBytes = nil }},
		{"context ceiling", "limited to 131072 tokens, below the 204800", func(_ *detect.Capabilities, _ *ModelProfile, o *Options) { o.AutoContextMax = 131072 }},
		{"tensor split", "tensor split is not usable yet", func(_ *detect.Capabilities, _ *ModelProfile, o *Options) {
			o.CardSubset.Mode, o.CardSubset.Cards = "tensor", 3
		}},
		{"neither the cards nor the RAM hold it", "do not hold 204800 tokens", func(c *detect.Capabilities, _ *ModelProfile, _ *Options) {
			c.GPUs, c.RAM.FreeMB = c.GPUs[:2], 7000
		}},
	} {
		t.Run(c.name, func(t *testing.T) {
			caps, model, opts := subsetTestCaps(8, 8, 4, 16), subsetTestModel(48, 1200), subsetTestOptions(t)
			c.change(caps, model, &opts)
			if c.note == "" {
				model.MeasuredComputeCoefficient = 20 // read by an earlier plan
			}
			got := mustCompute(t, caps, model, opts)
			if c.note == "" && model.MeasuredComputeCoefficient != 20 {
				t.Errorf("the profile's graph coefficient is now %g", model.MeasuredComputeCoefficient)
			}
			opts.CardSubset = nil
			want := mustCompute(t, caps, model, opts)
			note := got.LayoutNote
			if (note == "") != (c.note == "") || !strings.Contains(note, c.note) || note != "" && !strings.Contains(note, "the general planner runs") {
				t.Errorf("note %q, want %q", note, c.note)
			}
			got.LayoutNote = ""
			if len(got.Devices) != 0 || !reflect.DeepEqual(got, want) {
				t.Fatalf("got  %+v\nwant %+v", got, want)
			}
		})
	}
	opts := subsetTestOptions(t)
	opts.MMProjPath = "mmproj.gguf" // decided before the file is read
	if s, note := planCardSubset(subsetTestCaps(8, 8, 4, 16), subsetTestModel(48, 1200), opts); s != nil || !strings.Contains(note, "a vision projector") {
		t.Fatalf("projector: plan %v, note %q", s, note)
	}
}

func TestCardSubsetStatesTheLargestContextThatWouldFit(t *testing.T) {
	model := subsetTestModel(48, 1112) // two cards hold it at a small context
	largest := 0
	for ram, after := range map[int]string{120000: "stay in RAM; ", 2500: "planner runs; "} {
		caps, said, opts := subsetTestCaps(8, 8), 0, subsetTestOptions(t)
		caps.RAM.FreeMB = ram
		// The memory check says no to the plan that keeps every expert on the cards.
		opts.CardSubset.Refused = []CardSubsetRefusal{{Plan: mustCompute(t, caps, model, opts)}}
		s := mustCompute(t, caps, model, opts)
		_, tail, _ := strings.Cut(s.LayoutNote, after)
		if _, err := fmt.Sscanf(tail, "%d tokens is the largest", &said); err != nil || said <= 0 || said >= AgentContextMinimum {
			t.Fatalf("note %q: %v", s.LayoutNote, err)
		}
		if largest = cmp.Or(largest, said); said != largest {
			t.Fatalf("%d and %d tokens are the largest context", largest, said)
		}
	}
	for ctx, fits := range map[int]bool{largest: true, largest + contextGranularity: false} {
		opts := subsetTestOptions(t)
		opts.ContextSize = ctx
		if s := mustCompute(t, subsetTestCaps(8, 8), model, opts); len(s.Devices) != 2 || s.NCPUMoE != 0 || strings.Contains(s.LayoutNote, "memory check decides") == fits {
			t.Errorf("ctx %d: devices %v, %d layers in RAM (%s)", ctx, s.Devices, s.NCPUMoE, s.LayoutNote)
		}
	}
}

// A refused plan loses context on the same cards down to the floor, then gets a
// larger card set, then a last question at the floor, then leaves experts in
// RAM, more after each refusal, then gets the general planner; no plan comes back.
func TestCardSubsetAnswersRefusals(t *testing.T) {
	model, caps := subsetTestModel(48, 1200), subsetTestCaps(8, 8, 4, 4, 16)
	// inRAM are the layers with experts in RAM of the plans that have any; cards
	// and contexts are those of the others.
	run := func(opts Options, device, deficitMB int) (cards, contexts, inRAM []int) {
		t.Helper()
		seen, asked := map[string]bool{}, 0
		for range 60 {
			s := mustCompute(t, caps, model, opts)
			id := strings.Join(s.Args(model.Path, 1), " ")
			if seen[id] {
				t.Fatalf("a refused plan came back: %s", id)
			}
			seen[id] = true
			switch {
			case len(s.Devices) == 0:
				return append(cards, 0), append(contexts, s.ContextSize), inRAM
			case s.NCPUMoE > 0:
				if s.ContextSize != AgentContextMinimum {
					t.Fatalf("%d tokens with experts in RAM", s.ContextSize)
				}
				inRAM = append(inRAM, s.NCPUMoE)
			case len(inRAM) > 0:
				t.Fatalf("every expert back on the cards after %v layers in RAM", inRAM)
			case strings.Contains(s.LayoutNote, "the memory check decides"), strings.Contains(s.LayoutNote, "another split of the same cards"):
				if asked++; asked > 2 || s.ContextSize != AgentContextMinimum {
					t.Fatalf("question %d to the memory check, %d tokens", asked, s.ContextSize)
				}
			case len(cards) > 0 && cards[len(cards)-1] == len(s.Devices) && s.ContextSize >= contexts[len(contexts)-1]:
				t.Fatalf("the same number of cards with %d tokens after %d", s.ContextSize, contexts[len(contexts)-1])
			default:
				cards, contexts = append(cards, len(s.Devices)), append(contexts, s.ContextSize)
			}
			refusal := CardSubsetRefusal{Plan: s}
			if device >= 0 {
				refusal.ShortMB = map[int]int{s.Devices[min(device, len(s.Devices)-1)]: deficitMB}
			}
			opts.CardSubset.Refused = append(opts.CardSubset.Refused, refusal)
		}
		t.Fatalf("no end: cards %v contexts %v layers in RAM %v", cards, contexts, inRAM)
		return nil, nil, nil
	}

	t.Run("automatic context", func(t *testing.T) {
		cards, contexts, inRAM := run(subsetTestOptions(t), 2, 700)
		if !slices.IsSorted(append([]int{}, cards[:len(cards)-1]...)) || cards[0] != 3 || cards[1] != 3 || cards[len(cards)-1] != 0 || !slices.Contains(cards, 4) || !slices.Contains(cards, 5) {
			t.Fatalf("cards %v contexts %v", cards, contexts)
		}
		if low := slices.Min(contexts[:len(contexts)-1]); low < AgentContextMinimum {
			t.Fatalf("went below the floor: %v", contexts)
		}
		// One context step for the learnt shortage, one halfway, one at the floor.
		if cards[3] != 3 || cards[4] == 3 || contexts[1] != 261120 || contexts[3] != AgentContextMinimum {
			t.Fatalf("cards %v contexts %v", cards, contexts)
		}
		// The other cards take what the refused one has no room for.
		if len(inRAM) != hostExpertRefusals+1 || !slices.IsSorted(inRAM) {
			t.Fatalf("layers in RAM %v", inRAM)
		}
	})
	t.Run("nothing known about the shortage", func(t *testing.T) {
		cards, contexts, inRAM := run(subsetTestOptions(t), -1, 0)
		steps := []int{262144, 233472, 219136, 204800}
		want := append(append(append([]int{}, steps...), steps...), steps...)
		if !slices.Equal(cards, []int{3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0}) || !slices.Equal(contexts[:12], want) {
			t.Fatalf("cards %v contexts %v", cards, contexts)
		}
		for i, n := range inRAM {
			if len(inRAM) != hostExpertRefusals+1 || n != inRAM[0]+i {
				t.Fatalf("layers in RAM %v, want one more after each refusal", inRAM)
			}
		}
	})
	t.Run("typed context", func(t *testing.T) {
		opts := subsetTestOptions(t)
		opts.ContextSize = 204800
		if cards, contexts, inRAM := run(opts, 0, 700); !slices.Equal(cards, []int{3, 4, 5, 0}) || contexts[1] != 204800 || len(inRAM) != hostExpertRefusals+1 {
			t.Fatalf("cards %v contexts %v layers in RAM %v", cards, contexts, inRAM)
		}
	})
	t.Run("the shortage moves layers off the card", func(t *testing.T) {
		opts := subsetTestOptions(t)
		first := mustCompute(t, caps, model, opts)
		slack := first.PlanFreeVRAM[4] - first.subsetNeedMB[4]
		opts.CardSubset.Refused = []CardSubsetRefusal{{Plan: first, ShortMB: map[int]int{4: 700}}}
		next := mustCompute(t, caps, model, opts)
		if !slices.Equal(next.Devices, first.Devices) || next.ContextSize != first.ContextSize-contextGranularity {
			t.Fatalf("devices %v ctx %d after %v ctx %d", next.Devices, next.ContextSize, first.Devices, first.ContextSize)
		}
		cut := func(s *Strategy) int {
			view, _ := deviceView(s, nil)
			bounds, _ := residentCutOfSplit(view.TensorSplit, model.NumLayers)
			return bounds[3] - bounds[2]
		}
		if cut(next) >= cut(first) {
			t.Fatalf("card 4 kept %d of %d slots after a shortage of 700 MiB beyond %d MiB of slack", cut(next), cut(first), slack)
		}
	})
	t.Run("the limits hold", func(t *testing.T) {
		opts := subsetTestOptions(t)
		opts.AutoContextMax = 220000
		opts.UBatchSize, opts.UBatchSizeExplicit = 256, true
		s := mustCompute(t, caps, model, opts)
		if len(s.Devices) == 0 || s.ContextSize > 220000 || s.UBatchSize != 256 {
			t.Fatalf("devices %v ctx %d ubatch %d", s.Devices, s.ContextSize, s.UBatchSize)
		}
		opts.AutoContextMax = 100000 // below the floor: not this planner's
		if s := mustCompute(t, caps, model, opts); len(s.Devices) != 0 || s.ContextSize > 100000 {
			t.Fatalf("devices %v ctx %d under a ceiling below the floor", s.Devices, s.ContextSize)
		}
		penalized, err := ReplanAfterOOM(caps, model, subsetTestOptions(t), map[int]int{4: 25000})
		if err != nil || slices.Contains(penalized.Devices, 4) || len(penalized.Devices) == 0 {
			t.Fatalf("a penalized card: %+v %v", penalized, err)
		}
	})
}

// The planner's verified record is replayed only for the decision it was made
// for, and neither planner sees the other's record.
func TestCardSubsetVerifiedRecord(t *testing.T) {
	model, caps, opts := subsetTestModel(48, 1200), subsetTestCaps(8, 8, 4, 4, 16), subsetTestOptions(t)
	opts.VerifiedConfigScopeKey = "launch-scope"
	s := mustCompute(t, caps, model, opts)
	s.CRAM, s.Threads = 1234, 7
	key := VerifiedScopeKeyFor("launch-scope", s)
	if key == "launch-scope" || key == "" {
		t.Fatalf("scope key %q", key)
	}
	if _, err := SaveVerifiedConfig(opts.CacheDir, VerifiedConfigToRecord(key, model.Basename, s, "engine-a", "/x/llama-server", "", "")); err != nil {
		t.Fatal(err)
	}
	again := mustCompute(t, caps, model, opts)
	if !again.VerifiedConfigReused || !slices.Equal(again.Devices, s.Devices) || again.Threads != 7 ||
		!slices.Equal(again.SplitArgs(), s.SplitArgs()) || again.ContextSize != s.ContextSize || !again.ContextAuto {
		t.Fatalf("not replayed: %+v", again)
	}

	restricted := opts
	restricted.CardSubset = &CardSubsetOptions{Mode: "layer", Cards: 4}
	if s := mustCompute(t, caps, model, restricted); s.VerifiedConfigReused || len(s.Devices) != 4 {
		t.Fatalf("another decision replayed the record: %v reused=%v", s.Devices, s.VerifiedConfigReused)
	}
	plain := opts
	plain.CardSubset = nil
	theirs := mustCompute(t, caps, model, plain)
	if theirs.VerifiedConfigReused || len(theirs.Devices) != 0 {
		t.Fatalf("the general planner replayed the record: %+v", theirs)
	}
	if VerifiedScopeKeyFor("launch-scope", theirs) != "launch-scope" {
		t.Fatal("the general planner's key changed")
	}
	if _, err := SaveVerifiedConfig(opts.CacheDir, VerifiedConfigToRecord("launch-scope", model.Basename, theirs, "engine-a", "/x/llama-server", "", "")); err != nil {
		t.Fatal(err)
	}
	if again := mustCompute(t, caps, model, opts); !again.VerifiedConfigReused || !slices.Equal(again.Devices, s.Devices) {
		t.Fatalf("the general planner's record disturbed the planner's: %+v", again)
	}
}

func TestCardSubsetPlacementCacheRoundTrip(t *testing.T) {
	model, caps, opts := subsetTestModel(48, 1200), subsetTestCaps(8, 8, 4, 4, 16), subsetTestOptions(t)
	s := mustCompute(t, caps, model, opts)
	path := filepath.Join(opts.CacheDir, "plan.place")
	if err := SavePlacementCache(path, StrategyToCacheEntry(s)); err != nil {
		t.Fatal(err)
	}
	entry, err := LoadPlacementCache(path, caps, 0)
	if err != nil || !slices.Equal(entry.Devices, s.Devices) || splitCompactKey(entry.TensorSplit) != splitCompactKey(s.TensorSplit) {
		t.Fatalf("entry %+v, plan devices %v split %v: %v", entry, s.Devices, s.TensorSplit, err)
	}
	opts.CardSubset = nil
	want := mustCompute(t, caps, model, opts)
	opts.CacheFile = path
	if got := mustCompute(t, caps, model, opts); len(got.Devices) != 0 || got.OTString != want.OTString || !slices.Equal(got.TensorSplit, want.TensorSplit) {
		t.Fatalf("the general planner read a card-subset record: split %v, want %v", got.TensorSplit, want.TensorSplit)
	}
}

// Buffers measured under one planner's plans never price the other's.
func TestCardSubsetEvidenceHasItsOwnScope(t *testing.T) {
	model, caps, opts := subsetTestModel(48, 1200), subsetTestCaps(8, 8, 4, 4, 16), subsetTestOptions(t)
	s := mustCompute(t, caps, model, opts)
	record := func(tag string) {
		t.Helper()
		if err := RecordMeasuredComputeBuffers(opts.CacheDir, model, s.ContextSize, s.UBatchSize, s.KVQuality, s.KVPlacement, tag, caps.GPUs, s.Parallel,
			map[int]int{0: 12000, 1: 12000, 2: 12000, 3: 12000, 4: 12000}); err != nil {
			t.Fatal(err)
		}
	}
	record(ScopedBackendCacheTag("rocm", ""))
	if same := mustCompute(t, caps, model, opts); same.ContextSize != s.ContextSize || !slices.Equal(same.TensorSplit, s.TensorSplit) {
		t.Fatalf("the general planner's evidence moved the plan to %d tokens, %v", same.ContextSize, same.TensorSplit)
	}
	record(CardSubsetScopedTag(ScopedBackendCacheTag("rocm", ""), s))
	if moved := mustCompute(t, caps, model, opts); moved.ContextSize >= s.ContextSize {
		t.Fatalf("the planner ignored its own evidence at %d tokens", moved.ContextSize)
	}
}

// Runtime growth is carried between contexts, but never between the planners:
// neither an abort's estimate nor a measurement, also when it is newer than the
// reader's own record.
func TestCardSubsetGrowthHasItsOwnScope(t *testing.T) {
	plain := ScopedBackendCacheTag("rocm", "")
	subset := cardLayoutScopedTag(plain, 0)
	for _, c := range []struct {
		name                 string
		on                   bool
		own, other           string
		expertMB, used, grow int
		widths               []int
	}{
		{"the general planner's growth and a card-subset plan", true, subset, plain, 1200, 0, 6000, []int{8, 8, 4, 4, 16}},
		{"a card-subset plan's growth and the general planner", false, plain, subset, 1500, 12000, 2048, []int{8, 8, 4}},
	} {
		for _, estimated := range []bool{true, false} {
			t.Run(fmt.Sprintf("%s, estimated %v", c.name, estimated), func(t *testing.T) {
				model, caps, opts := subsetTestModel(48, int64(c.expertMB)), subsetTestCaps(c.widths...), subsetTestOptions(t)
				for i := range caps.GPUs {
					caps.GPUs[i].VRAMUsedMB = c.used
				}
				if !c.on {
					opts.CardSubset = nil
				}
				record := func(s *Strategy, tag string, ctx, mb int, estimated bool) {
					t.Helper()
					var err error
					if estimated {
						err = RecordRuntimeGraphGrowthAfterAbort(opts.CacheDir, model, ctx, s.UBatchSize, s.KVQuality, s.KVPlacement, tag, caps.GPUs, s.Parallel, 0, mb, 0)
					} else {
						err = RecordRuntimeGraphGrowth(opts.CacheDir, model, ctx, s.UBatchSize, s.KVQuality, s.KVPlacement, tag, caps.GPUs, s.Parallel, map[int]int{0: mb})
					}
					if err != nil {
						t.Fatal(err)
					}
				}
				argv := func() string {
					t.Helper()
					return strings.Join(mustCompute(t, caps, model, opts).Args("m.gguf", 8081), " ")
				}
				s := mustCompute(t, caps, model, opts)
				cold := argv()
				record(s, c.other, 4096, c.grow, estimated)
				if got := argv(); got != cold {
					t.Fatalf("another planner's growth changed a cold plan:\n%s\n%s", cold, got)
				}
				// With a measurement of its own the plan still listens to newer aborts.
				record(s, c.own, s.ContextSize, 1, false)
				own := argv()
				record(s, c.other, 8192, c.grow, estimated)
				if got := argv(); got != own {
					t.Fatalf("another planner's growth changed a measured plan:\n%s\n%s", own, got)
				}
				record(s, c.own, 4096, c.grow, estimated)
				if got := RelatedModelRuntimeGraphGrowth(opts.CacheDir, model, caps.GPUs, s.Parallel, c.own)[0]; got != c.grow {
					t.Fatalf("own growth %d MiB, want %d", got, c.grow)
				}
				if got := RelatedMeasuredRuntimeGraphGrowth(opts.CacheDir, model, caps.GPUs, s.Parallel, c.own)[0]; (got == c.grow) == estimated {
					t.Fatalf("own measured growth %d MiB, estimated %v", got, estimated)
				}
			})
		}
	}
}

// The graph coefficient is read once per profile, so a request that falls back
// to the general planner must not keep the card-subset plans' one.
func TestCardSubsetFallbackReadsItsOwnCoefficient(t *testing.T) {
	model, caps, opts := subsetTestModel(48, 2600), subsetTestCaps(8, 8, 4), subsetTestOptions(t)
	caps.RAM.FreeMB = 30000 // not enough for the experts the cards cannot hold
	off := opts
	off.CardSubset = nil
	want := mustCompute(t, caps, model, off)
	for _, ctx := range []int{32768, 65536, 131072} {
		if err := RecordMeasuredComputeBuffers(opts.CacheDir, model, ctx, 512, "q8_0", "gpu", cardLayoutScopedTag(ScopedBackendCacheTag("rocm", ""), 0),
			caps.GPUs, 1, map[int]int{0: 9000, 1: 9000, 2: 9000}); err != nil {
			t.Fatal(err)
		}
	}
	got := mustCompute(t, caps, model, opts)
	if len(got.Devices) != 0 || !strings.Contains(got.LayoutNote, "general planner") {
		t.Fatalf("not a fallback: devices %v, %s", got.Devices, got.LayoutNote)
	}
	if model.MeasuredComputeCoefficient != 0 || !slices.Equal(got.Args("m.gguf", 8081), want.Args("m.gguf", 8081)) {
		t.Fatalf("coefficient %.0f, argv\n%v\nwant\n%v", model.MeasuredComputeCoefficient, got.Args("m.gguf", 8081), want.Args("m.gguf", 8081))
	}
}

func TestCardSubsetIsNotCalibrated(t *testing.T) {
	model, caps, opts := subsetTestModel(48, 1200), subsetTestCaps(8, 8, 4, 4, 16), subsetTestOptions(t)
	s := mustCompute(t, caps, model, opts)
	if got := CalibrationCandidates(caps, model, s, opts); len(got) != 1 || got[0].Strategy != s {
		t.Fatalf("%d candidates", len(got))
	}
}

func TestParseCardSubsetLayout(t *testing.T) {
	if mode, cards, err := ParseCardSubsetLayout(" Layer:3 "); err != nil || mode != "layer" || cards != 3 {
		t.Fatalf("%s %d %v", mode, cards, err)
	}
	for _, bad := range []string{"", "layer", "layer:", "layer:0", "layer:x", "graph:2", "3"} {
		if _, _, err := ParseCardSubsetLayout(bad); err == nil {
			t.Errorf("%q accepted", bad)
		}
	}
}
