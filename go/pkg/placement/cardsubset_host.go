package placement

import (
	"fmt"
	"math"
	"slices"

	"github.com/raketenkater/ggrun/pkg/detect"
)

// Card plans with experts in RAM.
//
// When the selected cards do not hold an MoE model at the context floor, they
// still keep every layer and its KV; only the routed experts of the first
// layers stay in RAM (--n-cpu-moe), of as few layers as possible. The first card
// of the split owns all of those layers. It copies their experts in while it
// reads a prompt, so it is the card with the best link. The context is exactly
// the floor: memory that is left holds experts, not more context.

// cardSubsetHostTag scopes evidence measured under such a plan. Its first card
// also has room for the copied experts in its buffer, so these records must not
// price a plan that keeps every expert on the cards.
const cardSubsetHostTag = "|layout=subset-host-v1"

// hostExpertSteps are the physical batch sizes these plans are made for, largest
// first; UBatchFitLadder follows when none of them fits. The experts in RAM are
// copied once per step, so a larger step reads a long prompt faster, but its
// buffers push more experts into RAM.
var hostExpertSteps = []int{2048, 1024, 512}

// hostStepRAMFactor is how many times the expert memory in RAM of the next
// smaller step a larger step may need and still be chosen.
const hostStepRAMFactor = 1.5

func largerHostStepWins(larger, smaller *Strategy) bool {
	return float64(larger.ReclaimableHostWeightsMB) <= hostStepRAMFactor*float64(smaller.ReclaimableHostWeightsMB)
}

// BetterHostExpertPlan reports whether a beats b by the rule that chooses the
// step; with the same step, by less expert memory in RAM.
func BetterHostExpertPlan(a, b *Strategy) bool {
	switch {
	case a.UBatchSize > b.UBatchSize:
		return largerHostStepWins(a, b)
	case a.UBatchSize < b.UBatchSize:
		return !largerHostStepWins(b, a)
	}
	return a.ReclaimableHostWeightsMB < b.ReclaimableHostWeightsMB
}

// hostExpertRefusals is how many refused plans with experts in RAM a launch
// answers with another one before the general planner takes over.
const hostExpertRefusals = 4

// hostExperts plans the context floor with experts in RAM. It returns nil when
// the RAM does not hold them or too many such plans were refused.
func (p *subsetPlanner) hostExperts() *Strategy {
	// What plans without experts in RAM taught does not price these.
	p.shortMB, p.model.MeasuredComputeCoefficient = nil, 0
	req, refusals := subsetRequest{hostLayers: 1}, 0
	for _, r := range p.opts.CardSubset.Refused {
		switch {
		case r.Plan.NCPUMoE == 0:
			continue
		case len(r.ShortMB) == 0: // nothing says which card was short
			req.hostLayers = max(req.hostLayers, r.Plan.NCPUMoE+1)
		default:
			p.learnShortage(r, false)
		}
		refusals++
	}
	if refusals > hostExpertRefusals {
		return nil
	}
	if refusals == 0 {
		if s := p.served(1); s != nil {
			return s
		}
	}
	var best *Strategy
	for _, steps := range [][]int{hostExpertSteps, UBatchFitLadder} {
		for _, step := range slices.Backward(steps) {
			s, err := p.try(p.floor, p.slots(), req, p.hostBatch(step))
			if err == nil && (best == nil || largerHostStepWins(s, best)) {
				best = s
			}
		}
		if best != nil {
			break
		}
	}
	if best == nil {
		return nil
	}
	if final, err := p.asLaunched(best.ContextSize, best.Parallel, req, best); err == nil {
		best = final
	}
	if p.auto {
		best.ContextAuto, best.ContextFitTier = true, "memory-resident"
		best.ContextFitEvidence = "the context floor; free card memory holds experts instead of more context"
	}
	return best
}

// hostBatch is the batch pair of a step. A typed value stays as it is.
func (p *subsetPlanner) hostBatch(step int) *Strategy {
	batch := &Strategy{BatchSize: hostExpertSteps[0], UBatchSize: step}
	if p.opts.BatchSizeExplicit {
		batch.BatchSize = p.opts.BatchSize
	}
	if p.opts.UBatchSizeExplicit {
		batch.UBatchSize = p.opts.UBatchSize
	}
	return batch
}

// UnmeasuredHostExpertSteps are the other steps a plan with experts in RAM is
// weighed against whose buffers nobody has measured yet.
func UnmeasuredHostExpertSteps(cacheDir string, model *ModelProfile, s *Strategy, backendTag string, gpus []detect.GPU) []int {
	return slices.DeleteFunc(slices.Clone(hostExpertSteps), func(step int) bool {
		if step == s.UBatchSize || step > s.BatchSize {
			return true
		}
		pc := loadProbeCache(cacheDir, model, s.ContextSize, step, s.KVQuality, s.KVPlacement, backendTag, gpus, s.Parallel)
		return pc != nil && len(pc.ComputeBufByGPU) > 0
	})
}

func (p *subsetPlanner) hostExpertsNote(s *Strategy, largest int) string {
	basis := "by estimate"
	if slices.ContainsFunc(p.opts.CardSubset.Refused, func(r CardSubsetRefusal) bool { return r.Plan.NCPUMoE == 0 }) {
		basis = "after a memory refusal"
	} else if s.VerifiedConfigReused {
		basis = "as at the last start"
	}
	note := fmt.Sprintf("layout: %s, %d tokens, ubatch %d; %s the cards do not hold every expert with this context, so those of the first %d of %d layers (%.0f GiB) stay in RAM",
		p.splitNote(s), s.ContextSize, s.UBatchSize, basis, s.NCPUMoE, p.model.NumLayers, float64(s.ReclaimableHostWeightsMB)/1024)
	if largest > 0 {
		note += fmt.Sprintf("; %d tokens is the largest context that stays fully in card memory", largest)
	}
	return note
}

// hostExpertCut leaves the experts of the first layers in RAM, of as few layers
// as the cards need but at least req.hostLayers, and takes them out of slotMB.
// The first of the returned devices owns all of these layers. measured is false
// when the cards' buffers are estimates: those do not know the experts it copies
// in, one layer at a time, so they are added to its price.
func hostExpertCut(req *subsetRequest, model *ModelProfile, gpus []detect.GPU, slotMB []float64, cards []residentCard, measured bool) (devices, bounds []int, layers int) {
	routedMB := func(il int) float64 {
		// A block the backend does not load has no size.
		return min(slotMB[il], float64(routedLayerBytes(model, il))/1048576)
	}
	copyMB := 0
	for il := 0; il < model.NumLayers && !measured; il++ {
		copyMB = max(copyMB, int(math.Ceil(routedMB(il))))
	}
	if req.priceOnly {
		cards[req.devices[0]].FixedMB += copyMB
		for il := range req.hostLayers {
			slotMB[il] -= routedMB(il)
		}
		return req.devices, req.bounds, req.hostLayers
	}
	// Best link first, the others in device order. A card without room for one
	// whole layer stays free.
	layer := slices.Max(slotMB)
	for _, dev := range rankCards(gpus) {
		room := cards[dev].FreeMB - cards[dev].FixedMB
		if len(devices) == 0 {
			room -= copyMB
		}
		if len(devices) < req.maxCards && float64(room) >= layer {
			devices = append(devices, dev)
		}
	}
	if len(devices) < max(1, req.minCards) {
		return nil, nil, 0
	}
	slices.Sort(devices[1:])
	cards[devices[0]].FixedMB += copyMB
	budgets := make([]residentCard, len(devices))
	for i, dev := range devices {
		budgets[i] = cards[dev]
	}
	first := 0.0 // what is left on the cards of the layers with experts in RAM
	for n := 1; n < len(slotMB); n++ {
		experts := routedMB(n - 1)
		slotMB[n-1] -= experts
		first += slotMB[n-1]
		if n < req.hostLayers || experts == 0 {
			continue
		}
		// One slot for all of them keeps them on the first card.
		cut, ok := planResidentCut(append([]float64{first}, slotMB[n:]...), budgets)
		if !ok {
			continue
		}
		for i := 1; i < len(cut); i++ {
			cut[i] += n - 1
		}
		return devices, cut, n
	}
	return nil, nil, 0
}

// chargeHostExperts puts the experts of the first layers on the host's side of
// the plan, priced as buildMoEOffload prices them. They are read into RAM: a
// plan that has to page them from disk is the general planner's.
func chargeHostExperts(s *Strategy, caps *detect.Capabilities, model *ModelProfile, layers, totalSizeMB, kvTotalMB int, opts Options) error {
	var experts int64
	for il := range layers {
		experts += routedLayerBytes(model, il)
	}
	s.Type, s.NCPUMoE, s.ReclaimableHostWeightsMB = MoEOffload, layers, bytesToMiBCeil(experts)
	restMB := plannedRAMRuntimeOverheadMB(caps, model, s.UBatchSize, totalSizeMB, opts) + bytesToMiBCeil(model.TokenEmbdBytes) +
		checkpointFootprintMB(model, 0, s.Parallel, kvTotalMB, s.ContextSize, s.MeasuredCheckpointMB)
	needMB := s.ReclaimableHostWeightsMB + restMB
	if s.UBatchSize < hostExpertSteps[0] && !opts.UBatchSizeExplicit {
		s.PlanFreeRAMMB = caps.RAM.FreeMB
	}
	// The launch loads a plan only with this much room beside it. A typed prompt
	// cache can want more; the derived one takes what is left.
	reserveMB := opts.HostGrowthReserveMB
	if reserveMB > 0 {
		reserveMB = max(reserveMB, opts.CacheRAMMB)
	}
	if needMB+reserveMB > caps.RAM.FreeMB && !opts.subset.priceOnly {
		return errSubsetNoFit
	}
	s.MMap = opts.ForceMMap && !opts.NoMMap
	s.PlannedHostFootprintMB = hostFootprintForCache(needMB, restMB, s.MMap, opts)
	return nil
}
