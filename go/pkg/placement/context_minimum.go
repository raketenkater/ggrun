package placement

import (
	"fmt"
	"slices"
	"strings"

	"github.com/raketenkater/ggrun/pkg/detect"
)

// The rules for the context of one agent (server slot): an automatic context
// reaches the minimum per agent if this machine holds it, and an automatic and
// a typed one look for their cache's place in the same order.

// denseMinimumMayUseRAM decides whether a dense model that runs completely on
// the GPUs gives that up for the minimum context per agent. It does not: with
// its cache in host RAM it writes several times slower. It keeps the longest
// context the GPUs hold, and the launch names the start that has the minimum
// (contextMinimumNote).
const denseMinimumMayUseRAM = false

// MinimumMovesDenseToRAM reports a re-plan for the minimum context per agent
// that takes a dense model off the GPUs, which denseMinimumMayUseRAM does not
// allow.
func MinimumMovesDenseToRAM(before, after *Strategy) bool {
	return !denseMinimumMayUseRAM && before.Type != DenseCPUOffload && after.Type == DenseCPUOffload
}

// cacheInRAMReserveMB is the host RAM that a cache moved there leaves free when
// the launcher names no reserve of its own (its default --cgroup-headroom).
const cacheInRAMReserveMB = 4096

// MinimumContext is what an automatic context gives one agent (server slot) at
// least: want, or the model's own limit when that is smaller. A want of 0 is
// AgentContextMinimum.
func MinimumContext(model *ModelProfile, want int) int {
	if want <= 0 {
		want = AgentContextMinimum
	}
	want = (want + contextGranularity - 1) / contextGranularity * contextGranularity
	return min(want, ContextLimit(model, 1))
}

// ContextLimit is the longest context this many slots can use together: the
// model's own limit counts for each of them.
func ContextLimit(model *ModelProfile, slots int) int {
	return autoContextCapForSlots(model, Options{}, slots)
}

// raiseToAgentMinimum gives an automatic plan the minimum context per agent, on
// every slot, when the search settled for less. (An automatic number of slots is
// down to one by then: autoContextParallelShapes.) First every allowed cache type
// gets the place of the plan found, which costs no speed: the first that holds
// the minimum wins, else the longest context. Then RAM may hold the cache. Only a
// dense model on the GPUs takes more than the minimum: elsewhere each further
// token costs experts on the GPUs or RAM. Nothing is refused, because the plan
// found stays when nothing holds more.
func raiseToAgentMinimum(caps *detect.Capabilities, model *ModelProfile, opts Options, qualities []string, found *Strategy) *Strategy {
	slots := strategySlots(found)
	minimum, capContext := slots*MinimumContext(model, opts.ContextMinimum), autoContextCapForSlots(model, opts, slots)
	enough := min(minimum, capContext)
	if opts.PlanFallback {
		return found
	}
	shape := autoContextParallelShape{value: found.Parallel, slots: slots, minContext: found.ContextSize}
	tier := autoContextTierNamed(caps, opts, found.ContextFitTier)
	if found.ContextSize >= enough {
		// The minimum took slots from this plan. Every microbatch of a prompt copies
		// the experts in RAM to the GPUs again, so what that leaves goes to a larger
		// one or to more experts there before context above the minimum.
		if found.ContextSize > enough && opts.AutoParallel && slots < opts.Parallel && found.NCPUMoE > 0 {
			shape.minContext = enough
			faster, err := fitAutomaticContext(caps, model, opts, found.KVQuality, found.KVPlacement, shape, tier, enough)
			if err == nil && faster != nil && (faster.UBatchSize > found.UBatchSize ||
				faster.UBatchSize == found.UBatchSize && faster.NCPUMoE < found.NCPUMoE) {
				faster.ContextFitEvidence = "the minimum per agent"
				return faster
			}
		}
		return found
	}
	settled := found
	limit := enough
	if found.ContextFitTier == "gpu-resident" && !model.IsMoE {
		limit = capContext
	}
	// The minimum itself is asked for first, in every type: the experts on the GPUs
	// change with the context, so a plan may hold it where a shorter one, which a
	// search meets first, does not fit.
	for _, from := range []int{enough, settled.ContextSize} {
		shape.minContext = from
		for _, quality := range qualities {
			if found.ContextSize >= enough {
				break
			}
			longer, err := fitAutomaticContext(caps, model, opts, quality, found.KVPlacement, shape, tier, limit)
			if err != nil || longer == nil || longer.ContextSize <= found.ContextSize {
				continue
			}
			if longer.ContextSize == limit && limit < capContext {
				longer.ContextFitEvidence = "the minimum per agent"
			}
			longer.Fallback = opts.replacedPlan(settled)
			found = longer
		}
	}
	// A dense plan with layers in RAM still goes on: with the cache in RAM all
	// its layers may fit on the GPUs.
	denseOnGPUs := !model.IsMoE && (found.Type == SingleGPU || found.Type == MultiGPUDense)
	if capContext < minimum || found.ContextSize >= minimum && found.Type != DenseCPUOffload ||
		denseOnGPUs && !denseMinimumMayUseRAM {
		return found
	}
	if tier.name == "gpu-resident" {
		tier = autoContextTierNamed(caps, opts, "memory-resident")
	}
	shape.minContext = minimum
	raised := minimumWithCacheInRAM(caps, model, opts, qualities, shape, tier)
	if raised == nil {
		if found.ContextSize < minimum {
			found.PlanFreeRAMMB = found.freeRAMMB // more could raise it
		}
		return found
	}
	raised.Fallback = opts.replacedPlan(found)
	return raised
}

// replacedPlan names the plan that these rules replace, for Strategy.Fallback.
func (o Options) replacedPlan(s *Strategy) *ContextFit {
	if o.ContextRuled != nil {
		*o.ContextRuled = true
	}
	return &ContextFit{ContextSize: s.ContextSize, KVType: s.KVType, KVPlacement: s.KVPlacement}
}

// minimumWithCacheInRAM plans the shape's minimum context with the cache in host
// RAM, for a dense model in its smallest type. It returns nil when the cache must
// stay on the GPUs or RAM does not hold it.
func minimumWithCacheInRAM(caps *detect.Capabilities, model *ModelProfile, opts Options, qualities []string, shape autoContextParallelShape, tier autoContextTier) *Strategy {
	placements := autoContextPlacementCandidates(caps, opts)
	if !slices.Contains(placements, "cpu") || len(placements) > 1 && !kvMayLeaveGPU(model) || gpuSharesHostRAM(caps, opts) {
		return nil
	}
	if !model.IsMoE {
		qualities = slices.Clone(qualities)
		slices.Reverse(qualities)
	}
	opts.minimumInRAM = true
	for _, quality := range qualities {
		plan, err := fitAutomaticContext(caps, model, opts, quality, "cpu", shape, tier, shape.minContext)
		if err == nil && plan != nil {
			plan.ContextFitEvidence = "the minimum per agent, with the cache in RAM"
			return plan
		}
	}
	return nil
}

// CacheInRAM reports whether a start with this typed context and
// --kv-placement cpu has a plan: the cache fits in the free RAM beside the
// launcher's reserve, with every layer of a dense model on the GPUs. quality is
// the --kv-quality that start needs, "" for none.
func CacheInRAM(caps *detect.Capabilities, model *ModelProfile, opts Options, context int) (quality string, ok bool) {
	// The backend places the layers of such a start itself. It does not know of
	// the reviewer that has yet to load on one of several GPUs.
	qualities, err := autoContextQualityCandidates(model, opts)
	if err != nil || gpuSharesHostRAM(caps, opts) || len(opts.Companions) > 0 && len(caps.GPUs) > 1 {
		return "", false
	}
	for i, candidate := range qualities {
		typed := automaticContextCandidateOptions(opts, context, candidate, "cpu", opts.Parallel)
		typed.minimumInRAM = true
		if plan, err := computeResolvedStrategy(caps, model, typed); err != nil || plan.MMapRequired {
			continue
		}
		if i > 0 {
			quality = candidate
		}
		return quality, true
	}
	return "", false
}

// cacheInRAMFitError refuses a plan with its cache in host RAM when the RAM
// does not hold it, or when a dense model leaves layers there too. The pooled
// check of a dense CPU offload counts free VRAM and free RAM together, so the
// cache was never compared with the RAM itself. It also records the host
// footprint of such a plan, which sizes the prompt cache and the containment
// check.
func cacheInRAMFitError(caps *detect.Capabilities, model *ModelProfile, s *Strategy, totalSizeMB, kvTotalMB int, opts Options) error {
	if s.Type == DenseCPUOffload {
		cudaOverheadMB, computeBufMB := perGPUOverheadMB(caps, model, s, opts)
		roomMB := 0
		for _, g := range caps.GPUs {
			roomMB += max(0, g.VRAMFreeMB()-cudaOverheadMB-computeBufMB)
		}
		if totalSizeMB > roomMB {
			return fmt.Errorf("the GPUs hold %d MiB of the model's %d", roomMB, totalSizeMB)
		}
		s.PlannedHostFootprintMB = residentHostFootprintMB(model, s.UBatchSize, totalSizeMB, kvTotalMB,
			s.MaxCheckpoints, s.Parallel, s.ContextSize, s.MeasuredCheckpointMB)
	}
	reserveMB := opts.HostGrowthReserveMB
	if reserveMB <= 0 && opts.RAMHeadroomMB <= 0 {
		reserveMB = cacheInRAMReserveMB
	}
	if needMB := s.PlannedHostFootprintMB + reserveMB; needMB > caps.RAM.FreeMB {
		return fmt.Errorf("ctx %d needs %d MiB of host RAM with the reserve; %d MiB is available", s.ContextSize, needMB, caps.RAM.FreeMB)
	}
	return nil
}

// computeTypedContextStrategy plans a typed context in the order of an
// automatic one: the cache stays on the GPUs if any allowed cache type holds
// the context there, with experts in RAM as needed. Only then may
// resolveAutoKVPlacement put it in RAM, or a dense model leave layers there. A
// typed cache place or type is kept.
func computeTypedContextStrategy(caps *detect.Capabilities, model *ModelProfile, opts Options) (*Strategy, error) {
	found, foundErr := computeResolvedStrategy(caps, model, opts)
	if _, placed := explicitKVPlacement(opts); placed || opts.PlanFallback || opts.CPUMode ||
		model == nil || caps == nil || len(caps.GPUs) == 0 {
		return found, foundErr
	}
	onGPUs := autoContextTierNamed(caps, opts, "gpu-resident")
	if foundErr == nil && (found.VerifiedConfigReused || onGPUs.accepts(found)) {
		return found, nil
	}
	qualities, err := autoContextQualityCandidates(model, opts)
	if err != nil {
		return found, foundErr
	}
	tiers := []autoContextTier{onGPUs}
	if foundErr != nil || found.MMapRequired && found.KVPlacement == "cpu" {
		// Weights that are paged from disk anyway leave the cache its place.
		tiers = append(tiers, autoContextTierNamed(caps, opts, "mmap-last-resort"))
	}
	for _, tier := range tiers {
		for _, quality := range qualities {
			typed := opts
			typed.KVQuality, typed.KVPlacement = quality, "gpu"
			plan, err := computeResolvedStrategy(caps, model, typed)
			if err != nil || !tier.accepts(plan) {
				continue
			}
			if foundErr == nil {
				plan.Fallback = opts.replacedPlan(found)
			}
			return plan, nil
		}
	}
	return found, foundErr
}

func autoContextTierNamed(caps *detect.Capabilities, opts Options, name string) autoContextTier {
	tiers := autoContextTiers(caps, opts)
	return tiers[slices.IndexFunc(tiers, func(t autoContextTier) bool { return t.name == name })]
}

// gpuSharesHostRAM reports a GPU that uses the host's own RAM (Apple Silicon).
// The plan's two pools are one there, so RAM has nothing to add.
func gpuSharesHostRAM(caps *detect.Capabilities, opts Options) bool {
	return len(caps.GPUs) > 0 && (strings.EqualFold(opts.BackendTag, "metal") || caps.OS == "darwin" && caps.Arch == "arm64")
}
