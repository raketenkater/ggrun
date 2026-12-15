package main

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"sort"
	"strconv"
	"strings"
	"sync"

	"github.com/raketenkater/ggrun/pkg/detect"
	"github.com/raketenkater/ggrun/pkg/placement"
)

// Placement flags of the mixed-vendor mode (opt-in, only with the mode on):
//
//	--mixed-tensor-split a,b,c       the -ts value, one weight per selected card
//	--mixed-expert-layers a-b,c-d,-  the expert layers each card holds ("-": none);
//	                                 expert layers outside the ranges go to the CPU
//	--mixed-split-mode layer         -sm layer (tensor and row are refused)
//	--mixed-placement dense-fast     every non-expert tensor, the KV cache and the
//	                                 compute on the fastest card, expert layers
//	                                 shared by the others (default: plan)
//
// Cards are in the backend's device order (Vulkan0, Vulkan1, ...), the order
// the selection line prints. Each flag replaces the planner's value in the
// server argv; the argv the memory oracle prices is derived from that same
// argv (fitPreflightArgs), so an override is admitted or refused like any
// other placement, never assumed to fit. The strategy itself is not changed:
// caches and recovery keep the planner's own split.

// mixedSplitFlags are the placement flags as given.
type mixedSplitFlags struct {
	TensorSplit, ExpertLayers, SplitMode, Placement string
}

func (f mixedSplitFlags) any() bool {
	return strings.TrimSpace(f.TensorSplit+f.ExpertLayers+f.SplitMode+f.Placement) != ""
}

// mixedSplitFlagsOnlyInLaunch refuses the placement flags in a command that
// builds a server argv without them (a memory or KV probe): it would measure
// the plan's argv and file that under the override's evidence scope.
func mixedSplitFlagsOnlyInLaunch(req *launchRequest, command string) error {
	if req == nil || !req.mixedSplitFlags().any() {
		return nil
	}
	return fmt.Errorf("ggrun %s does not take --mixed-tensor-split, --mixed-expert-layers, --mixed-split-mode or --mixed-placement; they apply to a launch and its dry run", command)
}

// mixedSplitEvidenceScope is the evidence namespace of a launch that gives a
// placement flag: memory measured under an override describes that argv, not
// the planner's placement, so its probe records, placement cache and verified
// config must never answer a launch without the same flags. Empty without a
// flag, which leaves every existing key unchanged.
func mixedSplitEvidenceScope(req *launchRequest) string {
	if req == nil || !req.mixedSplitFlags().any() {
		return ""
	}
	f := req.mixedSplitFlags()
	sum := sha256.Sum256([]byte(strings.Join([]string{"mixed-split-v1", f.TensorSplit, f.ExpertLayers, f.SplitMode, f.Placement}, "\x00")))
	return "mixed-split-" + hex.EncodeToString(sum[:6])
}

func (req *launchRequest) mixedSplitFlags() mixedSplitFlags {
	return mixedSplitFlags{req.MixedTensorSplit, req.MixedExpertLayers, req.MixedSplitMode, req.MixedPlacement}
}

const (
	mixedPlacementDense = "dense-fast"
	mixedPlacementPlan  = "plan"
	// Starting guesses, not measurements: they only shape the dense-fast
	// split, whose argv the memory oracle still prices before any load.
	mixedFastComputeMB  = 2048 // compute buffers on the card that runs every dense op
	mixedOtherComputeMB = 512  // compute buffers on a card that holds only expert layers
)

// mixedSplit is a prepared override; nil leaves the plan as it is.
type mixedSplit struct {
	ts        []float64 // per backend device ordinal
	ot        string
	splitMode string
	dense     []splitCard // set for --mixed-placement dense-fast
	model     *placement.ModelProfile
	out       func(string)
	once      sync.Once
	// err is set once a dense-fast split cannot be built for a plan. It is
	// sticky: the user asked for dense-fast, so the launch refuses (in the
	// gated admission and in the dry run) instead of serving another split.
	err error
}

// mixedSplitError is the refusal a prepared override recorded, if any.
func mixedSplitError(req *launchRequest) error {
	if req == nil || req.mixedSplit == nil {
		return nil
	}
	return req.mixedSplit.err
}

// mixedSelectionRows are the selected cards in backend device order. Their
// rows must be prefix0..prefixN-1, so position i is device i of -ts.
func mixedSelectionRows(req *launchRequest) ([]vendorDevice, error) {
	if req == nil || req.vendorSelection == nil || !req.vendorSelection.Mixed {
		return nil, fmt.Errorf("the mixed placement flags need a mixed-vendor selection")
	}
	devs := append([]vendorDevice(nil), req.vendorSelection.Devices...)
	ordinal := func(row string) int {
		i := len(row)
		for i > 0 && row[i-1] >= '0' && row[i-1] <= '9' {
			i--
		}
		n, err := strconv.Atoi(row[i:])
		if err != nil || i == 0 {
			return -1
		}
		return n
	}
	sort.SliceStable(devs, func(a, b int) bool { return ordinal(devs[a].Row) < ordinal(devs[b].Row) })
	for i, d := range devs {
		if ordinal(d.Row) != i {
			return nil, fmt.Errorf("the selected cards are not backend devices 0..%d in order (%s is position %d)", len(devs)-1, d.Row, i)
		}
	}
	return devs, nil
}

// prepareMixedSplit checks the placement flags against the selection and the
// model and stores the override on req. It runs at plan time (dry run and
// launch alike), so a bad flag is refused before anything starts.
func prepareMixedSplit(req *launchRequest, model *placement.ModelProfile, caps *detect.Capabilities, out func(string)) error {
	req.mixedSplit = nil
	f := req.mixedSplitFlags()
	if !f.any() {
		return nil
	}
	if !req.MixedVendorVulkan {
		return errMixedFlagsWithoutMode
	}
	devs, err := mixedSelectionRows(req)
	if err != nil {
		return err
	}
	s := &mixedSplit{model: model, out: out}
	var notes []string
	switch mode := strings.ToLower(strings.TrimSpace(f.SplitMode)); mode {
	case "":
	case "layer":
		s.splitMode = "layer"
		notes = append(notes, "-sm layer")
	case "tensor":
		return fmt.Errorf("--mixed-split-mode tensor: %w", errTensorSplitUnadmitted)
	case "row":
		return fmt.Errorf("--mixed-split-mode row: -sm row needs a split buffer type, which the Vulkan backend does not have; use layer")
	default:
		return fmt.Errorf("--mixed-split-mode %s: use layer", f.SplitMode)
	}
	if raw := strings.TrimSpace(f.TensorSplit); raw != "" {
		parts := strings.Split(raw, ",")
		if len(parts) != len(devs) {
			return fmt.Errorf("--mixed-tensor-split %s: %d values for %d cards", raw, len(parts), len(devs))
		}
		sum := 0.0
		for _, p := range parts {
			v, err := strconv.ParseFloat(strings.TrimSpace(p), 64)
			if err != nil || v < 0 {
				return fmt.Errorf("--mixed-tensor-split %s: %q is not a non-negative number", raw, p)
			}
			s.ts = append(s.ts, v)
			sum += v
		}
		if sum <= 0 {
			return fmt.Errorf("--mixed-tensor-split %s: all values are zero", raw)
		}
		notes = append(notes, "-ts "+raw)
	}
	if raw := strings.TrimSpace(f.ExpertLayers); raw != "" {
		ot, err := mixedExpertLayersOT(raw, devs, model)
		if err != nil {
			return err
		}
		s.ot = ot
		notes = append(notes, "-ot "+ot)
	}
	switch p := strings.ToLower(strings.TrimSpace(f.Placement)); p {
	case "", mixedPlacementPlan:
	case mixedPlacementDense:
		if s.ts != nil || s.ot != "" {
			return fmt.Errorf("--mixed-placement dense-fast sets -ts and -ot itself; drop --mixed-tensor-split and --mixed-expert-layers, or use --mixed-placement plan")
		}
		if model == nil || !model.IsMoE || model.NumLayers <= 0 {
			return fmt.Errorf("--mixed-placement dense-fast: the model has no expert layers to place; drop the flag or use --mixed-placement plan")
		}
		for _, d := range devs {
			free, _ := mixedPlannedVRAM(d, capsGPUs(caps))
			s.dense = append(s.dense, splitCard{Row: d.Row, Vendor: d.Display.Vendor, FreeMB: free})
		}
	default:
		return fmt.Errorf("--mixed-placement %s: use dense-fast or plan", f.Placement)
	}
	if s.ts == nil && s.ot == "" && s.splitMode == "" && s.dense == nil {
		return nil
	}
	if len(notes) > 0 {
		out("split override: " + strings.Join(notes, "; ") + " (the memory oracle prices this argv before the load)")
	}
	req.mixedSplit = s
	return nil
}

var errMixedFlagsWithoutMode = fmt.Errorf("--mixed-tensor-split, --mixed-expert-layers, --mixed-split-mode and --mixed-placement need the mixed-vendor mode (--mixed-vendor-vulkan, --mixed-cards or MIXED_VENDOR_VULKAN)")

func capsGPUs(caps *detect.Capabilities) []detect.GPU {
	if caps == nil {
		return nil
	}
	return caps.GPUs
}

// mixedExpertLayersOT turns --mixed-expert-layers into -ot rules, one range
// per card in device order, with every other expert layer on the CPU.
func mixedExpertLayersOT(raw string, devs []vendorDevice, model *placement.ModelProfile) (string, error) {
	layers := 0
	if model != nil {
		layers = model.NumLayers
	}
	if layers <= 0 {
		return "", fmt.Errorf("--mixed-expert-layers: the model's layer count is unknown")
	}
	parts := strings.Split(raw, ",")
	if len(parts) != len(devs) {
		return "", fmt.Errorf("--mixed-expert-layers %s: %d ranges for %d cards", raw, len(parts), len(devs))
	}
	given := map[int]bool{}
	var rules []string
	for k, p := range parts {
		p = strings.TrimSpace(p)
		if p == "-" {
			continue
		}
		lo, hi, isRange := strings.Cut(p, "-")
		a, errA := strconv.Atoi(lo)
		b, errB := a, error(nil)
		if isRange {
			b, errB = strconv.Atoi(hi)
		}
		if errA != nil || errB != nil || a < 0 || b < a {
			return "", fmt.Errorf("--mixed-expert-layers %s: %q is not a range a-b", raw, p)
		}
		if b >= layers {
			return "", fmt.Errorf("--mixed-expert-layers %s: %q exceeds the model's %d layers (0-%d)", raw, p, layers, layers-1)
		}
		list := make([]string, 0, b-a+1)
		for l := a; l <= b; l++ {
			if given[l] {
				return "", fmt.Errorf("--mixed-expert-layers %s: layer %d is given twice", raw, l)
			}
			given[l] = true
			list = append(list, strconv.Itoa(l))
		}
		rules = append(rules, fmt.Sprintf(`blk\.(%s)\.%s.*=%s`, strings.Join(list, "|"), placement.ExpertTensorPattern, devs[k].Row))
	}
	return strings.Join(append(rules, "exps=CPU"), ","), nil
}

// mixedArgsStrategy is the strategy the server argv is built from: the plan
// itself without an override (the same pointer), otherwise a copy carrying
// the override's -ts, -ot and -sm.
func mixedArgsStrategy(req *launchRequest, s *placement.Strategy) *placement.Strategy {
	if req == nil || req.mixedSplit == nil || s == nil {
		return s
	}
	o := req.mixedSplit
	c := *s
	if mixedPlacementOverridden(req) {
		// A hand placement is not the planner's whole-layer cut.
		c.ResidentLayers = false
	}
	if o.dense != nil {
		r, err := denseFastPlan(denseFastInputFor(o.model, s, o.dense))
		if err != nil {
			if o.err == nil {
				o.err = fmt.Errorf("--mixed-placement dense-fast: %w; drop the flag or free memory on the fast card", err)
			}
		} else {
			var note string
			c.TensorSplit, c.OTString, note = denseFastArgs(o.dense, r)
			o.once.Do(func() { o.out(note + " (the memory oracle prices this argv before the load)") })
		}
	}
	if o.ts != nil {
		c.TensorSplit = append([]float64(nil), o.ts...)
	}
	if o.ot != "" {
		c.OTString = o.ot
	}
	if o.splitMode != "" {
		c.SplitMode = o.splitMode
	}
	return &c
}

// mixedPlacementOverridden reports whether the launch's argv carries a hand
// placement (split, expert layers, split mode or dense-fast) instead of the
// planner's.
func mixedPlacementOverridden(req *launchRequest) bool {
	if req == nil || req.mixedSplit == nil {
		return false
	}
	o := req.mixedSplit
	return o.ts != nil || o.ot != "" || o.splitMode != "" || o.dense != nil
}

// splitCard is one selected card as dense-fast sees it.
type splitCard struct {
	Row    string
	Vendor string
	FreeMB int
}

// mixedFastRank orders the cards for dense-fast: an NVIDIA card runs the
// dense, always-active ops before an AMD card; within a vendor the card with
// more free memory wins.
var mixedFastRank = map[string]int{"nvidia": 2, "amd": 1}

// denseFastInput is everything dense-fast needs, in MiB.
type denseFastInput struct {
	Cards      []splitCard
	LayerMB    []int // per model layer: the expert tensors an -ot rule moves (0 for dense layers)
	Start      int   // first expert layer
	DenseMB    int   // non-expert weights the fast card holds (host-resident embeddings excluded)
	KVMB       int   // KV cache when it is on the cards (all of it on the fast card)
	MarginMB   int   // held back per card
	FastCompMB int
	OtherComp  int
}

// denseFastResult is the split: the fast card's index and each card's expert
// layer range (lo > hi when a card has none); layers after the last range
// stay on the CPU.
type denseFastResult struct {
	Fast   int
	Ranges [][2]int
	CPU    [2]int // lo > hi when nothing is on the CPU
}

// denseFastPlan puts every dense tensor, the KV cache and the compute buffers
// on the fastest card, gives it as many whole expert layers as still fit, and
// shares the remaining expert layers among the other cards in proportion to
// their room; what is left goes to the CPU.
func denseFastPlan(in denseFastInput) (denseFastResult, error) {
	n := len(in.Cards)
	if n == 0 {
		return denseFastResult{}, fmt.Errorf("placement dense-fast: no cards")
	}
	fast := 0
	for i, c := range in.Cards {
		f := in.Cards[fast]
		if mixedFastRank[c.Vendor] > mixedFastRank[f.Vendor] || (mixedFastRank[c.Vendor] == mixedFastRank[f.Vendor] && c.FreeMB > f.FreeMB) {
			fast = i
		}
	}
	room := make([]int, n)
	for i, c := range in.Cards {
		room[i] = c.FreeMB - in.MarginMB - in.OtherComp
		if i == fast {
			room[i] = c.FreeMB - in.MarginMB - in.FastCompMB - in.DenseMB - in.KVMB
		}
	}
	if room[fast] < 0 {
		return denseFastResult{}, fmt.Errorf("placement dense-fast: the dense weights (%d MiB), KV cache (%d MiB) and compute buffers (%d MiB) do not fit on %s (%d MiB free, %d MiB margin)",
			in.DenseMB, in.KVMB, in.FastCompMB, in.Cards[fast].Row, in.Cards[fast].FreeMB, in.MarginMB)
	}
	res := denseFastResult{Fast: fast, Ranges: make([][2]int, n), CPU: [2]int{1, 0}}
	for i := range res.Ranges {
		res.Ranges[i] = [2]int{1, 0}
	}
	next := in.Start
	end := len(in.LayerMB)
	take := func(i, want int) {
		lo, used := next, 0
		for next < end && next-lo < want && used+in.LayerMB[next] <= room[i] {
			used += in.LayerMB[next]
			next++
		}
		if next > lo {
			res.Ranges[i] = [2]int{lo, next - 1}
		}
	}
	take(fast, end)
	// The rest: proportional targets over the other cards, in card order.
	sumRoom, others := 0, 0
	for i := range in.Cards {
		if i != fast && room[i] > 0 {
			sumRoom += room[i]
			others++
		}
	}
	remaining := end - next
	assigned, seen := 0, 0
	for i := range in.Cards {
		if i == fast || room[i] <= 0 || next >= end {
			continue
		}
		seen++
		want := remaining * room[i] / sumRoom
		if seen == others {
			want = remaining - assigned // the last card takes the rounding
		}
		before := next
		take(i, want)
		assigned += next - before
	}
	// A card that could take more (its share was capped elsewhere) fills up
	// before the CPU gets anything.
	for i := range in.Cards {
		if i == fast || room[i] <= 0 || next >= end || res.Ranges[i][0] > res.Ranges[i][1] {
			continue
		}
		if res.Ranges[i][1] == next-1 {
			used := 0
			for l := res.Ranges[i][0]; l <= res.Ranges[i][1]; l++ {
				used += in.LayerMB[l]
			}
			for next < end && used+in.LayerMB[next] <= room[i] {
				used += in.LayerMB[next]
				next++
			}
			res.Ranges[i][1] = next - 1
		}
	}
	if next < end {
		res.CPU = [2]int{next, end - 1}
	}
	return res, nil
}

// denseFastArgs turns the split into -ts (1 on the fast card) and -ot ranges.
func denseFastArgs(cards []splitCard, r denseFastResult) ([]float64, string, string) {
	ts := make([]float64, len(cards))
	ts[r.Fast] = 1
	var rules, parts []string
	for i, rg := range r.Ranges {
		if rg[0] > rg[1] {
			parts = append(parts, cards[i].Row+" -")
			continue
		}
		list := make([]string, 0, rg[1]-rg[0]+1)
		for l := rg[0]; l <= rg[1]; l++ {
			list = append(list, strconv.Itoa(l))
		}
		rules = append(rules, fmt.Sprintf(`blk\.(%s)\.%s.*=%s`, strings.Join(list, "|"), placement.ExpertTensorPattern, cards[i].Row))
		parts = append(parts, fmt.Sprintf("%s %d-%d", cards[i].Row, rg[0], rg[1]))
	}
	cpu := "CPU -"
	if r.CPU[0] <= r.CPU[1] {
		cpu = fmt.Sprintf("CPU %d-%d", r.CPU[0], r.CPU[1])
	}
	note := fmt.Sprintf("placement dense-fast: fast=%s experts %s / %s", cards[r.Fast].Row, strings.Join(parts, " / "), cpu)
	return ts, strings.Join(append(rules, "exps=CPU"), ","), note
}

// denseFastInputFor reads the sizes from the model profile and the strategy.
func denseFastInputFor(model *placement.ModelProfile, s *placement.Strategy, cards []splitCard) denseFastInput {
	mib := func(b int64) int { return int((b + (1 << 20) - 1) >> 20) }
	in := denseFastInput{Cards: cards, MarginMB: mixedHeadroomPerCardMB, FastCompMB: mixedFastComputeMB, OtherComp: mixedOtherComputeMB}
	layers := model.NumLayers
	start := 0
	if model.LeadingDense > 0 && model.LeadingDense < layers {
		start = model.LeadingDense
	}
	in.Start = start
	in.LayerMB = make([]int, layers)
	moe := layers - start
	for l := start; l < layers; l++ {
		var b int64
		if l < len(model.ExpertLayerBytes) && model.ExpertLayerBytes[l] > 0 {
			b = model.ExpertLayerBytes[l]
			if l < len(model.ExpertAuxLayerBytes) {
				b += model.ExpertAuxLayerBytes[l]
			}
		} else if moe > 0 {
			b = (model.ExpertBytes + model.ExpertAuxBytes) / int64(moe)
		}
		in.LayerMB[l] = mib(b)
	}
	in.DenseMB = mib(model.NonExpertBytes - model.TokenEmbdBytes - model.ExpertAuxBytes)
	if s != nil && s.KVPlacement != "cpu" {
		// The whole cache on one device: no split to apportion.
		whole := *s
		whole.TensorSplit = nil
		in.KVMB = placement.StrategyDeviceKVCacheMB(model, &whole, s.KVType, s.SWAFull, 0)
	}
	return in
}
