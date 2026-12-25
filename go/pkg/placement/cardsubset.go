package placement

import (
	"cmp"
	"errors"
	"fmt"
	"math"
	"os"
	"slices"
	"strconv"
	"strings"

	"github.com/raketenkater/ggrun/pkg/detect"
)

// The card-subset planner. GGRUN_PLANNER=general switches it off.
//
// For an MoE whose weights and KV fit in the memory of the selected AMD cards
// it decides which cards carry the model and how the layers are split, instead
// of spreading the model over every selected card. A saved measurement of this
// model, engine build and kind of cards wins; without one the rule is a layer
// split on the fewest cards that hold the context floor, best links first.
// When the cards do not hold it, the experts of the first layers stay in RAM
// (cardsubset_host.go). Every other request is "not mine" and keeps the general
// planner.
//
// The planner only chooses the layout. Each candidate is priced by one ordinary
// exact-context pass (computeResolvedStrategyCore calls planCardSubsetLayout),
// so headroom, KV type, batch and host policy are the ones of every other plan.

// cardSubsetTag scopes evidence measured under a card-subset plan. Another set
// of cards and a split without overrides size buffers differently, so these
// records and the general planner's must not price or replay each other.
const cardSubsetTag = "|layout=subset-v1"

// layoutTieMargin is how much slower than the fastest usable saved result
// another one may be and still count as equally fast.
const layoutTieMargin = 0.03

// CardSubsetOptions switches the planner on for one launch.
type CardSubsetOptions struct {
	// UserPlaced marks a request with its own placement flags (tensor split,
	// overrides, devices, CPU experts); it is never the planner's.
	UserPlaced bool
	// Mode and Cards restrict the candidates to one split mode and card count
	// (GGRUN_PLANNER_LAYOUT); empty and 0 leave the choice open.
	Mode  string
	Cards int
	// Results are the saved layout measurements.
	Results []LayoutResult
	// Refused lists this launch's plans that a memory check or an allocation
	// turned down, oldest first.
	Refused []CardSubsetRefusal
}

// CardSubsetRefusal is one refused plan and what each card that was short
// lacked, by its index into the selected GPUs; empty when unknown.
type CardSubsetRefusal struct {
	Plan    *Strategy
	ShortMB map[int]int
}

// ParseCardSubsetLayout reads a "MODE:CARDS" restriction such as "layer:3".
func ParseCardSubsetLayout(value string) (mode string, cards int, err error) {
	mode, count, ok := strings.Cut(strings.ToLower(strings.TrimSpace(value)), ":")
	cards, convErr := strconv.Atoi(count)
	if !ok || convErr != nil || cards < 1 || !slices.Contains(layoutSplitModes, mode) {
		return "", 0, fmt.Errorf("%q is not a layout; use MODE:CARDS with mode %s, such as layer:3", value, strings.Join(layoutSplitModes, ", "))
	}
	return mode, cards, nil
}

// CardSubsetScopedTag adds the scope of a card-subset plan to an evidence tag.
func CardSubsetScopedTag(tag string, s *Strategy) string {
	if s == nil || len(s.Devices) == 0 {
		return tag
	}
	return cardLayoutScopedTag(tag, s.NCPUMoE)
}

func cardLayoutScopedTag(tag string, hostLayers int) string {
	scope := cardLayoutTag(hostLayers)
	if strings.Contains(tag, scope) {
		return tag
	}
	return tag + scope
}

// cardLayoutTag is the evidence scope of this planner's plans with the experts
// of so many layers in RAM.
func cardLayoutTag(hostLayers int) string {
	if hostLayers > 0 {
		return cardSubsetHostTag
	}
	return cardSubsetTag
}

// cardLayoutTagIn is the scope an evidence tag or record names, "" for the
// general planner's.
func cardLayoutTagIn(text string) string {
	for _, tag := range []string{cardSubsetTag, cardSubsetHostTag} {
		if strings.Contains(text, tag) {
			return tag
		}
	}
	return ""
}

// VerifiedScopeKeyFor is the verified-config key a plan is stored under: the
// launch's own, or one derived from it for a card-subset plan, so neither
// planner replays or overwrites the other's record.
func VerifiedScopeKeyFor(scopeKey string, s *Strategy) string {
	if s == nil || len(s.Devices) == 0 {
		return scopeKey
	}
	return cardSubsetScopeKey(scopeKey, s.NCPUMoE)
}

// VerifiedScopeKeys are all the keys a plan of the launch may be stored under.
func VerifiedScopeKeys(scopeKey string) []string {
	return []string{scopeKey, cardSubsetScopeKey(scopeKey, 0), cardSubsetScopeKey(scopeKey, 1)}
}

func cardSubsetScopeKey(scopeKey string, hostLayers int) string {
	if scopeKey == "" {
		return ""
	}
	return specHash(scopeKey, cardLayoutTag(hostLayers))
}

// subsetRequest is what one exact-context pass must place.
type subsetRequest struct {
	devices            []int // the card set in split order; nil lets the rule choose
	bounds             []int // a measured cut to keep; nil cuts anew
	minCards, maxCards int
	shortMB            map[int]int // per card: what refused plans needed beyond the price
	priceOnly          bool        // the price of the given cut, without a fit check
	unproven           bool        // leave a compute buffer nobody measured to the memory check (nearFit)
	// hostLayers leaves the experts of at least so many layers in RAM; with
	// priceOnly, of exactly so many. 0 keeps every expert on the cards.
	hostLayers int
}

var errSubsetNoFit = errors.New("no card set holds the model at this context")

// subsetForeignError says why a request belongs to the general planner.
type subsetForeignError string

func (e subsetForeignError) Error() string { return string(e) }

const (
	subsetForeignDraft     = subsetForeignError("the plan uses a draft model or MTP head (--spec off drops it)")
	subsetForeignProjector = subsetForeignError("a vision projector also needs card memory")
	subsetForeignCompanion = subsetForeignError("a companion model also needs card memory")
	subsetForeignKV        = subsetForeignError("the KV cache is not on the cards")
	subsetForeignPlaced    = subsetForeignError("the command line places the layers")
	subsetForeignSizes     = subsetForeignError("this model or backend does not place layers by known sizes")
)

// CardSubsetConcerns reports whether a request is one this planner looks at: an
// MoE model on AMD cards only. Every other request is planned as if the planner
// did not exist.
func CardSubsetConcerns(caps *detect.Capabilities, model *ModelProfile, opts Options) bool {
	if model == nil || !model.IsMoE || opts.CPUMode {
		return false
	}
	view, err := restrictGPUs(caps, opts.GPUs)
	if err != nil || view == nil || len(view.GPUs) == 0 {
		return false
	}
	for i, g := range view.GPUs {
		if g.Driver != "amdgpu" || g.Index != i {
			return false
		}
	}
	return true
}

// computeCardSubset plans the request with this planner when it is one of its
// class, otherwise with the general one.
func computeCardSubset(caps *detect.Capabilities, model *ModelProfile, opts Options) (*Strategy, error) {
	general := opts
	general.CardSubset = nil
	if !CardSubsetConcerns(caps, model, opts) {
		return Compute(caps, model, general)
	}
	// The graph coefficient stays on the profile once read. Each planner reads
	// the one of its own scope.
	model.MeasuredComputeCoefficient = 0
	s, note := planCardSubset(caps, model, opts)
	if s != nil {
		s.LayoutNote = note
		return s, nil
	}
	model.MeasuredComputeCoefficient = 0
	s, err := Compute(caps, model, general)
	if note == "" {
		return s, err
	}
	if err != nil {
		return nil, fmt.Errorf("%w\n%s", err, note)
	}
	s.LayoutNote = note
	return s, nil
}

// cardSubsetClass checks everything known before a plan of a request that
// concerns this planner. The error is the reason to leave it to the general one.
func cardSubsetClass(model *ModelProfile, opts Options) error {
	n := model.NumLayers
	switch {
	case opts.CardSubset.UserPlaced:
		return subsetForeignPlaced
	case strings.EqualFold(strings.TrimSpace(opts.KVPlacement), "cpu"):
		return subsetForeignKV
	case opts.MMProjPath != "":
		return subsetForeignProjector
	case len(opts.Companions) > 0:
		return subsetForeignCompanion
	case model.ByteWeightedLayerSplit || n <= 0 || len(model.NonExpertLayerBytes) < n || len(model.ExpertLayerBytes) < n:
		return subsetForeignSizes
	}
	return nil
}

func subsetForeignNote(why error) string {
	return fmt.Sprintf("layout: %v, so the general planner runs", why)
}

type subsetPlanner struct {
	caps    *detect.Capabilities
	model   *ModelProfile
	opts    Options
	gpus    []detect.GPU
	quality string
	auto    bool
	floor   int // the context the cards are chosen at
	shortMB map[int]int
	minCard int
	maxCard int
}

// planCardSubset returns the plan with its reason line, or nil when the general
// planner must run; note then says why, if the user should know.
func planCardSubset(caps *detect.Capabilities, model *ModelProfile, opts Options) (*Strategy, string) {
	view, err := restrictGPUs(caps, opts.GPUs)
	if err != nil || view == nil {
		return nil, ""
	}
	if why := cardSubsetClass(model, opts); why != nil {
		return nil, subsetForeignNote(why)
	}
	cs := opts.CardSubset
	p := &subsetPlanner{caps: caps, model: model, opts: opts, gpus: view.GPUs, quality: opts.KVQuality,
		auto: opts.ContextSize <= 0, floor: opts.ContextSize, minCard: 1, maxCard: len(view.GPUs)}
	if cs.Mode != "" && cs.Mode != layoutSplitLayer {
		return nil, fmt.Sprintf("layout: %s split is not usable yet; the general planner runs", cs.Mode)
	}
	if cs.Cards > 0 {
		p.minCard, p.maxCard = cs.Cards, min(cs.Cards, p.maxCard)
	}
	perSlot := 0
	if p.auto {
		qualities, err := autoContextQualityCandidates(model, opts)
		if err != nil {
			return nil, ""
		}
		p.quality = qualities[0]
		perSlot = MinimumContext(model, opts.ContextMinimum)
		limit := p.cap(p.slots())
		if limit < perSlot {
			return nil, subsetForeignNote(fmt.Errorf("the context is limited to %d tokens, below the %d the cards are chosen for", limit, perSlot))
		}
		p.floor = min(perSlot*max(1, p.slots()), limit)
	}

	s, why, err := p.resident()
	if errors.Is(err, errSubsetNoFit) {
		largest := p.largestResident()
		if s := p.hostExperts(); s != nil {
			return s, p.hostExpertsNote(s, largest)
		}
		note := p.noFitNote(largest)
		// Nothing holds the minimum for every typed slot. The slots stay as typed;
		// sharing one minimum, every expert may still stay on the cards.
		if perSlot == 0 || p.floor <= perSlot {
			return nil, note
		}
		p = p.below(perSlot)
		if s, why, err = p.resident(); err != nil {
			return nil, note
		}
	}
	if s == nil {
		// Anything but a lack of card memory is the general planner's to report.
		var foreign subsetForeignError
		if errors.As(err, &foreign) {
			return nil, subsetForeignNote(foreign)
		}
		return nil, ""
	}
	if p.auto {
		s.ContextAuto, s.ContextFitTier = true, "gpu-resident"
		s.ContextFitEvidence = "the chosen cards hold no larger context"
		if s.ContextSize >= p.cap(max(1, s.Parallel)) {
			s.ContextFitEvidence = "model/policy context cap reached"
		}
	}
	return s, p.note(s, why)
}

// resident is a plan with every expert on the cards.
func (p *subsetPlanner) resident() (*Strategy, string, error) {
	s, why, err := p.choose()
	if errors.Is(err, errSubsetNoFit) {
		p.minCard = max(1, p.opts.CardSubset.Cards) // a refusal may have raised it
		if s, why = p.nearFit(); s != nil {
			err = nil
		}
	}
	return s, why, err
}

// below is the planner for a smaller floor after nothing held this one. Plans of
// this floor and their refusals are none of its business.
func (p *subsetPlanner) below(floor int) *subsetPlanner {
	cs := *p.opts.CardSubset
	cs.Refused = slices.DeleteFunc(slices.Clone(cs.Refused), func(r CardSubsetRefusal) bool { return r.Plan.ContextSize >= p.floor })
	less := *p
	less.opts.CardSubset, less.opts.AutoContextMax = &cs, p.floor-1
	less.floor, less.shortMB = floor, nil
	less.model.MeasuredComputeCoefficient = 0 // hostExperts read the one of its own plans
	return &less
}

// slots is the slot count the cards are chosen with. An automatic count is a
// wish, so it does not cost a card.
func (p *subsetPlanner) slots() int {
	if p.auto && p.opts.AutoParallel {
		return 1
	}
	return p.opts.Parallel
}

// wanted is the context the cards are chosen at, in words.
func (p *subsetPlanner) wanted() string {
	if n := p.slots(); p.auto && n > 1 {
		return fmt.Sprintf("%d tokens for %d slots", p.floor, n)
	}
	return fmt.Sprintf("%d tokens", p.floor)
}

func (p *subsetPlanner) cap(slots int) int {
	return autoContextCapForSlots(p.model, p.opts, max(1, slots))
}

// choose applies the choice rules in order: a refused plan's own cards with
// less context, the saved result savedResult picks, the rule.
func (p *subsetPlanner) choose() (s *Strategy, why string, err error) {
	if refused := p.opts.CardSubset.Refused; len(refused) > 0 {
		last := refused[len(refused)-1].Plan
		learned, repeats, tried := false, 0, 0
		for _, r := range refused {
			if r.Plan.NCPUMoE > 0 {
				continue
			}
			learned, tried = p.learnShortage(r, false), max(tried, len(r.Plan.Devices))
			if slices.Equal(r.Plan.Devices, last.Devices) {
				repeats++
			}
		}
		if last.NCPUMoE > 0 {
			return nil, "", errSubsetNoFit // that plan exists because the cards do not hold the model
		}
		if p.auto {
			limit := last.ContextSize - 1
			if repeats > 2 {
				limit = min(limit, p.floor) // last try of these cards
			} else if !learned || repeats > 1 {
				// The sizes do not settle it: halfway to the floor.
				limit = min(limit, (last.ContextSize+p.floor)/2)
			}
			if s := p.raise(subsetRequest{devices: last.Devices}, nil, limit); s != nil {
				return p.final(s, nil), "less context on the same cards after a memory refusal", nil
			}
		}
		p.minCard = max(p.minCard, tried+1)
		why = "after a memory refusal: "
	}
	s, saved := p.savedResult()
	if s != nil {
		return s, why + saved, nil
	}
	s, err = p.try(p.floor, p.slots(), subsetRequest{}, nil)
	if err != nil {
		return nil, "", err
	}
	why += fmt.Sprintf("fewest cards that hold %s, best links first", p.wanted())
	if p.opts.CardSubset.Cards > 0 {
		why = fmt.Sprintf("restricted to %s:%d", layoutSplitLayer, p.opts.CardSubset.Cards)
	}
	if raised := p.raise(subsetRequest{devices: s.Devices}, nil, math.MaxInt); raised != nil {
		s = raised
	}
	return p.final(s, nil), why + saved, nil
}

// nearFit is a plan at the floor that only the estimated compute buffer speaks
// against. That estimate can be several times too high, and experts in RAM cost
// far more speed than a memory check, so the check is asked before any go there:
// with the ordinary batch pair, then with the pinned one, on as many cards as
// possible. A refused plan gets one more cut, from the buffers the check measured
// and what it found short beside them.
func (p *subsetPlanner) nearFit() (*Strategy, string) {
	if len(p.opts.CardSubset.Refused) == 0 {
		if s := p.served(0); s != nil {
			return s, "the plan of the last start"
		}
	}
	// Only a refusal of this very question counts here: what a plan with a larger
	// context lacked says nothing about the floor.
	defer func(short map[int]int) { p.shortMB = short }(p.shortMB)
	for _, batch := range []*Strategy{p.typedBatch(), nil} {
		for n := p.maxCard; n >= p.minCard; n-- {
			p.shortMB = nil
			s, err := p.asLaunched(p.floor, p.slots(), subsetRequest{minCards: n, maxCards: n, unproven: true}, batch)
			if err != nil {
				continue
			}
			refused := slices.DeleteFunc(slices.Clone(p.opts.CardSubset.Refused), func(r CardSubsetRefusal) bool {
				return r.Plan.NCPUMoE > 0 || r.Plan.ContextSize != s.ContextSize || r.Plan.UBatchSize != s.UBatchSize || !slices.Equal(r.Plan.Devices, s.Devices)
			})
			if len(refused) == 0 {
				return s, "by estimate the cards are too small for it, so the memory check decides"
			}
			if len(refused) == 1 {
				p.learnShortage(refused[0], true)
				s, err = p.asLaunched(p.floor, p.slots(), subsetRequest{devices: s.Devices, unproven: true}, batch)
				if err == nil && !sameCardLayout(refused[0].Plan, s) {
					return s, "another split of the same cards after a memory refusal"
				}
			}
			break
		}
	}
	return nil, ""
}

// learnShortage records what a refused plan's cards need beyond their price (see
// cardSubsetBudgets for which price that is). It reports whether the refusal
// said anything the price did not.
func (p *subsetPlanner) learnShortage(r CardSubsetRefusal, unproven bool) (learned bool) {
	if len(r.ShortMB) == 0 {
		return false
	}
	view, _ := deviceView(r.Plan, nil)
	bounds, ok := residentCutOfSplit(view.TensorSplit, p.model.NumLayers)
	if !ok {
		return false
	}
	priced, err := p.try(r.Plan.ContextSize, r.Plan.Parallel,
		subsetRequest{devices: r.Plan.Devices, bounds: bounds, priceOnly: true, hostLayers: r.Plan.NCPUMoE, unproven: unproven}, r.Plan)
	if err != nil {
		return false
	}
	if p.shortMB == nil {
		p.shortMB = map[int]int{}
	}
	for _, dev := range r.Plan.Devices {
		short := r.ShortMB[dev] + priced.PlanFreeVRAM[dev] - priced.subsetNeedMB[dev]
		if r.ShortMB[dev] > 0 && short > p.shortMB[dev] {
			p.shortMB[dev], learned = short, true
		}
	}
	return learned
}

// try prices one context. batch, when set, supplies the batch pair; otherwise
// the automatic search's pinned pair applies.
func (p *subsetPlanner) try(context, parallel int, req subsetRequest, batch *Strategy) (*Strategy, error) {
	return computeResolvedStrategy(p.caps, p.model, p.options(context, parallel, req, batch))
}

func (p *subsetPlanner) options(context, parallel int, req subsetRequest, batch *Strategy) Options {
	if req.minCards == 0 {
		req.minCards, req.maxCards = p.minCard, p.maxCard
	}
	if !req.priceOnly {
		req.shortMB = p.shortMB
	}
	o := automaticContextCandidateOptions(p.opts, context, p.quality, "gpu", parallel)
	o.CardSubset, o.subset = nil, &req
	if batch != nil {
		o.BatchSize, o.UBatchSize = batch.BatchSize, batch.UBatchSize
	}
	return o
}

// raise returns the plan with the largest context below limit that the given
// cards hold, or nil. A typed context has nothing to raise. Under an automatic
// slot count the most slots whose own minimum context fits win.
func (p *subsetPlanner) raise(req subsetRequest, batch *Strategy, limit int) *Strategy {
	if !p.auto {
		s, err := p.try(p.floor, p.slots(), req, batch)
		if err != nil {
			return nil
		}
		return s
	}
	for _, shape := range autoContextParallelShapes(p.opts, p.floor, p.cap(p.opts.Parallel)) {
		top := min(limit, p.cap(shape.slots))
		if top < shape.minContext {
			continue
		}
		best, err := p.try(shape.minContext, shape.value, req, batch)
		if err != nil {
			continue
		}
		for low, high := shape.minContext/contextGranularity+1, top/contextGranularity; low <= high; {
			mid := low + (high-low)/2
			if s, err := p.try(mid*contextGranularity, shape.value, req, batch); err == nil {
				best, low = s, mid+1
			} else {
				high = mid - 1
			}
		}
		return best
	}
	return nil
}

// final re-enters the chosen point the way a launch of it would: with the
// ordinary batch rule if the same cards still hold it, and with the planner's
// own verified record. A measured result keeps its cut and its batch pair.
func (p *subsetPlanner) final(s *Strategy, result *Strategy) *Strategy {
	req := subsetRequest{devices: s.Devices}
	if result != nil {
		view, _ := deviceView(s, nil)
		req.bounds, _ = residentCutOfSplit(view.TensorSplit, p.model.NumLayers)
	}
	if result == nil && p.opts.RuntimePolicy == nil {
		if final, err := p.asLaunched(s.ContextSize, s.Parallel, req, p.typedBatch()); err == nil {
			return final
		}
	}
	if final, err := p.asLaunched(s.ContextSize, s.Parallel, req, s); err == nil {
		return final
	}
	return s
}

// typedBatch is the batch pair of the request; what it leaves open, the ordinary
// batch rule fills.
func (p *subsetPlanner) typedBatch() *Strategy {
	return &Strategy{BatchSize: p.opts.BatchSize, UBatchSize: p.opts.UBatchSize}
}

// asLaunched is try with the planner's own verified record, which a launch may
// replay.
func (p *subsetPlanner) asLaunched(context, parallel int, req subsetRequest, batch *Strategy) (*Strategy, error) {
	o := p.options(context, parallel, req, batch)
	o.VerifiedConfigScopeKey = cardSubsetScopeKey(p.opts.VerifiedConfigScopeKey, req.hostLayers)
	return computeResolvedStrategy(p.caps, p.model, o)
}

// served replays the plan the last start of this request ended with, with every
// expert on the cards (hostLayers 0) or some in RAM (1). Planned anew it could
// come out otherwise: what that start saw refused is forgotten, and its load
// changed the measured buffers. The memory check of the launch still decides.
// nil when there is no such plan or the core does not replay it, as when much
// more memory is free now.
func (p *subsetPlanner) served(hostLayers int) *Strategy {
	key := cardSubsetScopeKey(p.opts.VerifiedConfigScopeKey, hostLayers)
	if key == "" || p.opts.SkipCachedConfig || p.opts.SkipVerifiedConfig {
		return nil
	}
	vc, err := LoadVerifiedConfig(p.opts.CacheDir, key)
	if err != nil || len(vc.Devices) < p.minCard || len(vc.Devices) > p.maxCard || len(vc.TensorSplit) != len(p.gpus) {
		return nil
	}
	view, _ := deviceView(&Strategy{Devices: vc.Devices, TensorSplit: vc.TensorSplit}, nil)
	bounds, ok := residentCutOfSplit(view.TensorSplit, p.model.NumLayers)
	if !ok {
		return nil
	}
	s, err := p.asLaunched(p.floor, p.slots(), subsetRequest{devices: vc.Devices, bounds: bounds, hostLayers: vc.NCPUMoE, priceOnly: true},
		&Strategy{BatchSize: vc.BatchSize, UBatchSize: vc.UBatchSize})
	if err != nil || !s.VerifiedConfigReused {
		return nil
	}
	return s
}

// savedResult plans a saved result that matches the launch and fits, and says
// which: of those within layoutTieMargin of the fastest one, the one on the
// fewest cards, then the faster.
func (p *subsetPlanner) savedResult() (*Strategy, string) {
	engine := strings.TrimSpace(p.opts.BackendIdentity)
	if engine == "" || p.opts.SkipCachedConfig {
		return nil, ""
	}
	model := SpecTargetIdentity(p.model)
	var usable []*LayoutResult
	for i := range p.opts.CardSubset.Results {
		r := &p.opts.CardSubset.Results[i]
		if r.Model == model && r.Engine == engine && r.usable() && r.turnSeconds() > 0 &&
			len(r.Cards) >= p.minCard && len(r.Cards) <= p.maxCard {
			usable = append(usable, r)
		}
	}
	slices.SortStableFunc(usable, func(a, b *LayoutResult) int { return cmp.Compare(a.turnSeconds(), b.turnSeconds()) })
	var best *Strategy
	var fastest, chosen *LayoutResult
	var other *LayoutResult // measured with other values than this launch has
	for _, r := range usable {
		if fastest != nil && r.turnSeconds() > fastest.turnSeconds()*(1+layoutTieMargin) {
			break
		}
		if chosen != nil && len(r.Cards) >= len(chosen.Cards) {
			continue
		}
		devices, ok := matchLayoutCards(r.Cards, p.gpus)
		bounds, cut := residentCutOfSplit(r.LayerSplit, p.model.NumLayers)
		if !ok || !cut {
			continue
		}
		batch := &Strategy{BatchSize: r.BatchSize, UBatchSize: r.UBatchSize}
		if (p.opts.BatchSizeExplicit && p.opts.BatchSize != r.BatchSize) || (p.opts.UBatchSizeExplicit && p.opts.UBatchSize != r.UBatchSize) {
			other = cmp.Or(other, r)
			continue
		}
		s := p.raise(subsetRequest{devices: devices, bounds: bounds}, batch, math.MaxInt)
		// The measured speed belongs to its KV type and batch pair; a launch
		// policy that sets others runs something else.
		if s == nil {
			continue
		}
		if !strings.EqualFold(s.KVType, r.KVType) || s.BatchSize != r.BatchSize || s.UBatchSize != r.UBatchSize {
			other = cmp.Or(other, r)
			continue
		}
		if fastest == nil {
			fastest = r
		}
		best, chosen = s, r
	}
	if best == nil && other != nil {
		return nil, fmt.Sprintf("; the saved result of %s does not count, it was measured with -b %d -ub %d and cache type %s",
			other.day(), other.BatchSize, other.UBatchSize, other.KVType)
	}
	if best == nil {
		return nil, ""
	}
	why := fmt.Sprintf("saved result of %s, %.0f s for a turn at 30k plus one at 100k depth", chosen.day(), chosen.turnSeconds())
	if chosen != fastest {
		why += fmt.Sprintf(", within %.0f%% of the fastest that fits, on fewer cards", 100*layoutTieMargin)
	}
	return p.final(best, best), why
}

func (p *subsetPlanner) note(s *Strategy, why string) string {
	free := len(p.gpus) - len(s.Devices)
	cards := "cards stay"
	if free == 1 {
		cards = "card stays"
	}
	return fmt.Sprintf("layout: %s, %d tokens; %s; %d %s free%s", p.splitNote(s), s.ContextSize, why, free, cards, p.unusableNote(s))
}

func (p *subsetPlanner) splitNote(s *Strategy) string {
	names := make([]string, len(s.Devices))
	for i, dev := range s.Devices {
		names[i] = deviceName(s.BackendTag, dev)
	}
	return fmt.Sprintf("%s split on %d of %d cards (%s)", s.SplitMode, len(s.Devices), len(p.gpus), strings.Join(names, ", "))
}

// unusableNote names a faster saved result whose split mode cannot be planned
// yet.
func (p *subsetPlanner) unusableNote(chosen *Strategy) string {
	model, engine := SpecTargetIdentity(p.model), strings.TrimSpace(p.opts.BackendIdentity)
	for _, r := range p.opts.CardSubset.Results {
		if _, ok := matchLayoutCards(r.Cards, p.gpus); ok && r.Model == model && r.Engine == engine && !r.usable() && strings.EqualFold(r.KVType, chosen.KVType) {
			return fmt.Sprintf("; the saved %s-split result of %s is not usable yet", r.SplitMode, r.day())
		}
	}
	return ""
}

// largestResident is the largest context below the floor that the selected
// cards would hold with every expert, 0 for none.
func (p *subsetPlanner) largestResident() int {
	best := 0
	for low, high := 1, (p.floor-1)/contextGranularity; low <= high; {
		mid := low + (high-low)/2
		if _, err := p.try(mid*contextGranularity, p.slots(), subsetRequest{}, nil); err == nil {
			best, low = mid*contextGranularity, mid+1
		} else {
			high = mid - 1
		}
	}
	return best
}

// noFitNote says why the general planner runs and what the cards would hold.
func (p *subsetPlanner) noFitNote(largest int) string {
	stays := "no context stays"
	if largest > 0 {
		stays = fmt.Sprintf("%d tokens is the largest context that stays", largest)
	}
	basis := "by estimate"
	if len(p.opts.CardSubset.Refused) > 0 {
		basis = "after a memory refusal"
	}
	if n := p.opts.CardSubset.Cards; n > 0 {
		return fmt.Sprintf("layout: %s %s:%d does not hold %s, so the general planner runs; %s fully in the memory of %d cards", basis, layoutSplitLayer, n, p.wanted(), stays, n)
	}
	return fmt.Sprintf("layout: %s the selected cards do not hold %s, so the general planner runs; %s fully in card memory", basis, p.wanted(), stays)
}

// planCardSubsetLayout is the planner's part of one exact-context pass: it
// prices the blocks and the cards and writes the layer split of the requested
// or the first fitting card set into s.
func planCardSubsetLayout(s *Strategy, caps *detect.Capabilities, model *ModelProfile, totalSizeMB, kvTotalMB int, opts Options) error {
	req := opts.subset
	switch {
	case s.Draft != nil && s.Draft.Type != DraftNone:
		return subsetForeignDraft
	case s.MMProjPath != "":
		return subsetForeignProjector
	case len(s.CompanionPlacements) > 0:
		return subsetForeignCompanion
	case s.KVPlacement != "gpu":
		return subsetForeignKV
	}
	shape := kvShapeForStrategy(s, opts.SWAFull)
	slotMB := residentSlotKVMB(model, shape, kvTotalMB)
	totalMB := 0.0
	for i, b := range residentSlotBytes(model, shape) {
		slotMB[i] += float64(b) / 1048576
		totalMB += slotMB[i]
	}
	cards, measured := cardSubsetBudgets(s, caps, model, opts)

	var devices, bounds []int
	take := func(set []int) bool {
		budgets, freeMB := make([]residentCard, len(set)), 0
		for i, dev := range set {
			budgets[i] = cards[dev]
			freeMB += cards[dev].FreeMB - cards[dev].FixedMB
		}
		cut, ok := req.bounds, true
		switch {
		case req.priceOnly:
		case cut != nil:
			ok = residentCutFits(slotMB, budgets, cut)
		case float64(freeMB) < totalMB:
			ok = false
		default:
			cut, ok = planResidentCut(slotMB, budgets)
		}
		if ok {
			devices, bounds = append([]int(nil), set...), cut
		}
		return ok
	}
	hostLayers := 0
	if req.hostLayers > 0 {
		devices, bounds, hostLayers = hostExpertCut(req, model, caps.GPUs, slotMB, cards, measured)
	} else if req.devices != nil {
		take(req.devices)
	} else {
		order := rankCards(caps.GPUs)
		for n := req.minCards; n <= req.maxCards && devices == nil; n++ {
			eachCardSet(order, n, take)
		}
	}
	if devices == nil {
		return errSubsetNoFit
	}

	s.Type, s.SplitMode, s.MainGPU = MultiGPUDense, layoutSplitLayer, devices[0]
	s.Devices, s.TensorSplit = devices, make([]float64, len(caps.GPUs))
	s.subsetNeedMB = make([]int, len(caps.GPUs))
	for i, share := range residentTensorSplit(bounds) {
		need := float64(cards[devices[i]].FixedMB)
		for _, mb := range slotMB[bounds[i]:bounds[i+1]] {
			need += mb
		}
		s.TensorSplit[devices[i]], s.subsetNeedMB[devices[i]] = share, int(math.Ceil(need))
	}
	if view, _ := deviceView(s, nil); !req.priceOnly {
		// The backend must cut the emitted split where the prices were taken.
		if emitted, ok := residentCutOfSplit(view.TensorSplit, model.NumLayers); !ok || !slices.Equal(emitted, bounds) {
			return errSubsetNoFit
		}
	}
	if hostLayers > 0 {
		if err := chargeHostExperts(s, caps, model, hostLayers, totalSizeMB, kvTotalMB, opts); err != nil {
			return err
		}
	} else {
		// Every weight but the input embeddings (and a host lookup table) is copied
		// to the cards, so the file is read once: load it, unless mmap was asked for
		// or the host part does not fit in free RAM.
		s.PlannedHostFootprintMB = residentHostFootprintMB(model, s.UBatchSize, totalSizeMB, 0, s.MaxCheckpoints, s.Parallel, s.ContextSize, s.MeasuredCheckpointMB)
		s.MMap = opts.ForceMMap || (!opts.NoMMap && s.PlannedHostFootprintMB > caps.RAM.FreeMB)
	}
	if os.Getenv("GGRUN_TRACE_PLACEMENT") != "" {
		for i, dev := range devices {
			fmt.Fprintf(os.Stderr, "[trace] card subset ctx=%d gpu%d: slots %d-%d free=%d fixed=%d need=%d\n",
				s.ContextSize, dev, bounds[i], bounds[i+1]-1, cards[dev].FreeMB, cards[dev].FixedMB, s.subsetNeedMB[dev])
		}
	}
	return nil
}

// cardSubsetBudgets prices what every selected card needs beside its blocks: the
// runtime overhead, the runtime growth and the compute buffer. The buffer is the
// one measured while the card owned layers, otherwise the cold estimate or a
// larger measured peer; never less than the cold price plus a refused plan's
// shortage. With experts in RAM, and for an unproven plan, the shortage is learnt
// against, and added to, the measured price: there the cold one is several times
// as high.
// measured is false when every buffer is an estimate.
func cardSubsetBudgets(s *Strategy, caps *detect.Capabilities, model *ModelProfile, opts Options) (cards []residentCard, measured bool) {
	overhead := PlanningCUDAOverheadByGPU(opts.CacheDir, caps.GPUs)
	pc := opts.loadProbeCacheForStrategy(model, s, caps.GPUs)
	measured = pc != nil && pc.ComputeBufMB > 0
	var related, newer map[int]int
	if !opts.SkipCachedConfig {
		tag := cardLayoutScopedTag(opts.BackendTag, opts.subset.hostLayers)
		related = RelatedModelRuntimeGraphGrowth(opts.CacheDir, model, caps.GPUs, s.Parallel, tag)
		if pc != nil {
			newer = newerAbortEstimates(opts.CacheDir, model, caps.GPUs, s.Parallel, tag, pc.ModTime)
		}
	}
	onMeasured := opts.subset.hostLayers > 0 || opts.subset.unproven
	order := orderGPUsByBandwidth(caps.GPUs)
	cards = make([]residentCard, len(caps.GPUs))
	for i, g := range caps.GPUs {
		compute := firstLaunchComputeBufMBForGPUParallelAtContext(model, s.UBatchSize, max(1, s.Parallel), s.ContextSize, i, order)
		growth := related[g.Index]
		cold := compute + growth
		if pc != nil && (!opts.subset.priceOnly || onMeasured) {
			if mb, ok := pc.layerOwnerComputeMB(g.Index); ok && mb > 0 {
				compute = mb
			} else {
				compute = max(compute, pc.ComputeBufMB)
			}
			if mb, ok := pc.RuntimeGraphGrowthByGPU[g.Index]; ok {
				growth = max(mb, newer[g.Index])
			}
		}
		if opts.subset.unproven && !measured {
			compute = 0
		}
		need := compute + growth
		if short := opts.subset.shortMB[g.Index]; short > 0 && onMeasured {
			need += short
		} else if short > 0 {
			need = max(need, cold+short)
		}
		cards[i] = residentCard{FreeMB: g.VRAMFreeMB(), FixedMB: overhead[g.Index] + need + 1} // 1: weights and KV round up
	}
	return cards, measured
}

// cardLink is the narrowest link between a card and the root complex, or the
// slot link when the way to the root is unknown.
func cardLink(g detect.GPU) (gen, width int) {
	if g.RootLinkGen > 0 && g.RootLinkWidth > 0 {
		return g.RootLinkGen, g.RootLinkWidth
	}
	return g.PCIGen, g.PCILanes
}

// rankCards orders the cards by preference: link bandwidth, then free memory,
// then address. Free memory counts in whole GiB, so a few MiB of jitter swap
// equal cards only across a GiB boundary.
func rankCards(gpus []detect.GPU) []int {
	order := make([]int, len(gpus))
	for i := range order {
		order[i] = i
	}
	slices.SortStableFunc(order, func(a, b int) int {
		x, y := gpus[a], gpus[b]
		return cmp.Or(
			cmp.Compare(detect.PCIeLinkMBps(cardLink(y)), detect.PCIeLinkMBps(cardLink(x))),
			cmp.Compare(y.VRAMFreeMB()/1024, x.VRAMFreeMB()/1024),
			cmp.Compare(x.PCIBusID, y.PCIBusID),
		)
	})
	return order
}

// eachCardSet offers the n-card sets of a ranking, best first, each in device
// order, until take accepts one.
func eachCardSet(order []int, n int, take func([]int) bool) bool {
	set := make([]int, 0, n)
	var walk func(from int) bool
	walk = func(from int) bool {
		if len(set) == n {
			sorted := append([]int(nil), set...)
			slices.Sort(sorted)
			return take(sorted)
		}
		for i := from; i <= len(order)-(n-len(set)); i++ {
			set = append(set, order[i])
			if walk(i + 1) {
				return true
			}
			set = set[:len(set)-1]
		}
		return false
	}
	return n > 0 && walk(0)
}

// deviceView is a card-subset strategy as its backend sees it: only the cards in
// use, in split order. Any other strategy is returned as it is.
func deviceView(s *Strategy, gpus []detect.GPU) (*Strategy, []detect.GPU) {
	if s == nil || len(s.Devices) == 0 {
		return s, gpus
	}
	view := *s
	view.Devices, view.TensorSplit = nil, make([]float64, len(s.Devices))
	var used []detect.GPU
	for i, dev := range s.Devices {
		if dev >= 0 && dev < len(s.TensorSplit) {
			view.TensorSplit[i] = s.TensorSplit[dev]
		}
		if dev >= 0 && dev < len(gpus) {
			used = append(used, gpus[dev])
		}
	}
	return &view, used
}

// onDevices puts a deviceView's per-card values back on the n selected GPUs.
func onDevices(s *Strategy, values []int, n int) []int {
	out := make([]int, n)
	for i, dev := range s.Devices {
		if dev >= 0 && dev < n && i < len(values) {
			out[dev] = values[i]
		}
	}
	return out
}

// sameCardLayout reports whether a saved strategy has the layout this planner
// just decided. The general planner never meets such a record: it is stored under
// a key of its own (VerifiedScopeKeyFor).
func sameCardLayout(saved, decided *Strategy) bool {
	return slices.Equal(saved.Devices, decided.Devices) && saved.SplitMode == decided.SplitMode &&
		splitCompactKey(saved.TensorSplit) == splitCompactKey(decided.TensorSplit) &&
		saved.ContextSize == decided.ContextSize && saved.Parallel == decided.Parallel &&
		saved.BatchSize == decided.BatchSize && saved.UBatchSize == decided.UBatchSize && saved.NCPUMoE == decided.NCPUMoE
}
