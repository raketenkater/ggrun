package placement

import (
	"fmt"
	"math"
	"os"
	"strings"

	"github.com/raketenkater/ggrun/pkg/detect"
)

// Whole-layer resident MoE plans.
//
// An MoE whose every block fits in VRAM is placed as whole layers per card: a
// block's attention, shared experts, router and routed experts all sit on the
// card that owns the block, the output head on the card that owns the last
// slot, and nothing on the CPU but the input embeddings (and a sparse lookup
// table the lookup policy keeps on the host). Such a plan needs no tensor
// overrides: the backend's own --tensor-split walk puts each block's experts
// with the block. The split is written in layer units with the cuts at half a
// slot, so the backend's float walk cannot move a block across a boundary.
//
// A plan of this class never moves experts to the CPU by itself. Once a model
// is in the class, a re-plan that cannot keep it whole is refused rather than
// turned into an expert offload (Options.RequireResidentLayers).

// residentLayersTag scopes evidence measured under a whole-layer resident
// plan. Without tensor overrides the backend may run its pipeline schedule,
// which sizes compute buffers differently from the override plans the same key
// described before; their measurements must not price each other.
const residentLayersTag = "layers=resident-v1"

// ResidentLayersScopedTag adds the whole-layer resident scope to a probe
// evidence tag. It leaves the tag unchanged for any other plan.
func ResidentLayersScopedTag(tag string, resident bool) string {
	if !resident || strings.Contains(tag, "|"+residentLayersTag) {
		return tag
	}
	return tag + "|" + residentLayersTag
}

// residentComputeBytesPerHiddenToken is the cold compute-buffer charge of a
// card that owns whole MoE layers, per hidden unit and ubatch token. Nothing
// is staged from host memory, so the graph holds activations, not expert
// weights; the largest card's measured buffer was 440-530 bytes on two MoE
// families at ubatch 512-2048 without a pipeline schedule. 560 covers both.
const residentComputeBytesPerHiddenToken = 560

// residentPipelineComputeFactor is the cold charge's multiplier when the
// backend can run its pipeline schedule (several cards, no tensor overrides,
// KV offloaded): it keeps several graph copies. Measured 1.6-2.3x per card.
const residentPipelineComputeFactor = 2.5

// residentMoEComputeMB is the cold compute-buffer estimate of one card that
// owns whole MoE layers. DeepSeek's sparse-attention selection keeps a score
// row per query and cached token, so those architectures add ub x ctx x 4 B.
// A measured row for the card always replaces it.
func residentMoEComputeMB(model *ModelProfile, ubatch, contextPerSeq int, pipeline bool) int {
	if model == nil || ubatch <= 0 {
		return computeFloorMB
	}
	hidden := max(model.HiddenSize, model.EmbeddingLength)
	est := float64(hidden) * float64(ubatch) * residentComputeBytesPerHiddenToken
	if arch := strings.ToLower(model.ModelArch); strings.HasPrefix(arch, "deepseek4") && contextPerSeq > 0 {
		est += float64(ubatch) * float64(contextPerSeq) * 4
	}
	if pipeline {
		est *= residentPipelineComputeFactor
	}
	return max(computeFloorMB/2, int(math.Ceil(est/1048576)))
}

// residentLayerCandidate reports whether the model and request can be planned
// as whole resident layers at all: an MoE with per-block tensor sizes, on two
// or more GPUs, with a backend that places blocks by the slot rule.
func residentLayerCandidate(caps *detect.Capabilities, model *ModelProfile, opts Options) bool {
	if model == nil || caps == nil || !model.IsMoE || opts.CPUMode || opts.ExplicitPlacement || len(caps.GPUs) < 2 {
		return false
	}
	// ik_llama walks bytes, not slots; its dense split has its own planner.
	if model.ByteWeightedLayerSplit {
		return false
	}
	n := model.NumLayers
	if n <= 0 || len(model.NonExpertLayerBytes) < n || len(model.ExpertLayerBytes) < n {
		return false
	}
	return true
}

// residentSlotBytes are the weight bytes of every backend slot under a
// whole-layer plan without overrides: one entry per block (block tensors,
// router, shared and routed experts; NextN blocks only under MTP decoding)
// and a last entry for the output slot (the head and the remaining global
// tensors). Token embeddings stay on the host. It mirrors ArgvMemoryLayout.
func residentSlotBytes(model *ModelProfile, shape kvCacheShape) []int64 {
	n := model.NumLayers
	out := make([]int64, n+1)
	nextn := 0
	if model.NextNPredictLayers > 0 && model.NextNPredictLayers < n {
		nextn = model.NextNPredictLayers
	}
	var layerSum int64
	for il := 0; il < n; il++ {
		backbone := layerByteValue(model.NonExpertLayerBytes, il)
		layerSum += backbone
		if il >= n-nextn && !shape.MTP {
			continue
		}
		shexp := layerByteValue(model.ShexpLayerBytes, il)
		routed := layerByteValue(model.RoutedExpertLayerBytes, il)
		if len(model.RoutedExpertLayerBytes) == 0 {
			routed = max(0, layerByteValue(model.ExpertLayerBytes, il)-shexp)
		}
		out[il] = backbone + layerByteValue(model.ExpertAuxLayerBytes, il) + shexp + routed
	}
	global := model.NonExpertBytes - model.TokenEmbdBytes - model.OutputBytes - model.ExpertAuxBytes - layerSum
	out[n] = model.OutputBytes + max(0, global)
	return out
}

// residentDeviceWeightMB is each device's weight MiB under a whole-layer
// plan, by the backend's slot rule over the plan's own split.
func residentDeviceWeightMB(model *ModelProfile, s *Strategy, n int) ([]int, bool) {
	if model.NumLayers <= 0 || len(model.NonExpertLayerBytes) < model.NumLayers || len(s.TensorSplit) != n {
		return nil, false
	}
	slots := residentSlotBytes(model, kvShapeForStrategy(s, s.SWAFull))
	devices, outputDev := layerDeviceAssignments(s.TensorSplit, model.NumLayers)
	bytes := make([]int64, n)
	for il, dev := range devices {
		if dev >= 0 && dev < n {
			bytes[dev] += slots[il]
		}
	}
	if outputDev >= 0 && outputDev < n {
		bytes[outputDev] += slots[model.NumLayers]
	}
	out := make([]int, n)
	for i, b := range bytes {
		out[i] = bytesToMiBCeil(b)
	}
	return out, true
}

// residentSlotKVMB is each block's KV share in MiB (the output slot holds
// none): by the model's per-layer cache layout when it has one, otherwise the
// total spread evenly over the blocks.
func residentSlotKVMB(model *ModelProfile, shape kvCacheShape, kvTotalMB int) []float64 {
	n := model.NumLayers
	out := make([]float64, n+1)
	if kvTotalMB <= 0 {
		return out
	}
	if layers, ok := kvLayerBytes(model, shape); ok && len(layers) >= n {
		if exact, ok := kvLayerTotalMB(model, shape); ok && exact > kvTotalMB {
			kvTotalMB = exact
		}
		var sum int64
		for il := 0; il < n; il++ {
			sum += layers[il]
		}
		if sum > 0 {
			for il := 0; il < n; il++ {
				out[il] = float64(kvTotalMB) * float64(layers[il]) / float64(sum)
			}
			return out
		}
	}
	for il := 0; il < n; il++ {
		out[il] = float64(kvTotalMB) / float64(n)
	}
	return out
}

// residentCard is one card's budget for the whole-layer planner, in MiB.
type residentCard struct {
	FreeMB    int // planning free VRAM (after margin and companions)
	FixedMB   int // overhead and compute reserve, charged only if the card owns a slot
	ComputeMB int // the compute part of FixedMB, for the report
	Measured  bool
}

// residentCut is a whole-layer assignment: card j owns slots
// [Bounds[j], Bounds[j+1]); slot NumLayers is the output head.
type residentCut struct {
	Bounds []int
	NeedMB []int // per card: weights + KV + fixed (0 for a card without slots)
	Fill   float64
}

// planResidentCut chooses contiguous slot ranges in device order that fit
// every card and keep the fullest card as empty as possible (cards with no
// slot are left out and charged nothing). slotMB is the per-slot weight+KV
// MiB including the output slot. With a reference owner per slot (a re-plan
// of a launched cut), the fewest moved slots win first, so a deficit on one
// card shifts the nearest boundary instead of re-balancing every card. ok is
// false when no assignment fits.
func planResidentCut(slotMB []float64, cards []residentCard, reference []int) (residentCut, bool) {
	slots, m := len(slotMB), len(cards)
	if slots == 0 || m == 0 {
		return residentCut{}, false
	}
	prefix := make([]float64, slots+1)
	for i, v := range slotMB {
		prefix[i+1] = prefix[i] + v
	}
	inf := math.Inf(1)
	if len(reference) != slots {
		reference = nil
	}
	// foreign counts the slots of [a, b) that card j does not own in the
	// reference.
	foreign := func(j, a, b int) int {
		if reference == nil {
			return 0
		}
		n := 0
		for i := a; i < b; i++ {
			if reference[i] != j {
				n++
			}
		}
		return n
	}
	// best[j][b], moves[j][b]: fewest moved slots, then smallest max fill,
	// when cards 0..j-1 own slots [0, b).
	best := make([][]float64, m+1)
	moves := make([][]int, m+1)
	from := make([][]int, m+1)
	for j := range best {
		best[j] = make([]float64, slots+1)
		moves[j] = make([]int, slots+1)
		from[j] = make([]int, slots+1)
		for b := range best[j] {
			best[j][b] = inf
		}
	}
	best[0][0] = 0
	fill := func(j, a, b int) float64 {
		if a == b {
			return 0
		}
		c := cards[j]
		if c.FreeMB <= 0 {
			return inf
		}
		need := float64(c.FixedMB) + prefix[b] - prefix[a]
		if need > float64(c.FreeMB) {
			return inf
		}
		return need / float64(c.FreeMB)
	}
	for j := 1; j <= m; j++ {
		for b := 0; b <= slots; b++ {
			for a := 0; a <= b; a++ {
				if math.IsInf(best[j-1][a], 1) {
					continue
				}
				f := math.Max(best[j-1][a], fill(j-1, a, b))
				if math.IsInf(f, 1) {
					continue
				}
				mv := moves[j-1][a] + foreign(j-1, a, b)
				// Ties go to the later cut: earlier cards take more, which
				// keeps the result stable as budgets move by a few MiB.
				better := math.IsInf(best[j][b], 1) || mv < moves[j][b] ||
					(mv == moves[j][b] && (f < best[j][b] || (f == best[j][b] && a > from[j][b])))
				if better {
					best[j][b], moves[j][b], from[j][b] = f, mv, a
				}
			}
		}
	}
	if math.IsInf(best[m][slots], 1) {
		return residentCut{}, false
	}
	bounds := make([]int, m+1)
	bounds[m] = slots
	for j := m; j > 0; j-- {
		bounds[j-1] = from[j][bounds[j]]
	}
	need := make([]int, m)
	for j := 0; j < m; j++ {
		if a, b := bounds[j], bounds[j+1]; a < b {
			need[j] = cards[j].FixedMB + int(math.Ceil(prefix[b]-prefix[a]))
		}
	}
	return residentCut{Bounds: bounds, NeedMB: need, Fill: best[m][slots]}, true
}

// residentTensorSplit writes a cut as --tensor-split values in slot units
// with every inner cut half a slot early, so the backend's cumulative walk
// (layerDeviceAssignments) lands each block exactly in its range: a cut at
// slot b sits at b-0.5, between block b-1 and block b.
func residentTensorSplit(bounds []int) []float64 {
	m := len(bounds) - 1
	total := bounds[m]
	edge := func(b int) float64 {
		if b <= 0 {
			return 0
		}
		if b >= total {
			return float64(total)
		}
		return float64(b) - 0.5
	}
	split := make([]float64, m)
	for j := 0; j < m; j++ {
		split[j] = edge(bounds[j+1]) - edge(bounds[j])
	}
	return split
}

// residentSplitMatches proves that the backend's slot rule places every block
// and the output slot exactly as the cut says.
func residentSplitMatches(split []float64, bounds []int, numLayers int) bool {
	devices, outputDev := layerDeviceAssignments(split, numLayers)
	owner := func(slot int) int {
		for j := 0; j+1 < len(bounds); j++ {
			if slot >= bounds[j] && slot < bounds[j+1] {
				return j
			}
		}
		return -1
	}
	for il := 0; il < numLayers; il++ {
		if devices[il] != owner(il) {
			return false
		}
	}
	return outputDev == owner(numLayers)
}

// residentLayerPlan is the class gate and the plan in one: the whole-layer
// split when every block, its experts and its KV fit the cards with their
// reserves. reason says why not otherwise.
type residentLayerPlan struct {
	Split        []float64
	Cut          residentCut
	Cards        []residentCard
	ComputeScale float64 // share of the cold compute reserve kept (1 = all)
}

func planResidentLayers(caps *detect.Capabilities, model *ModelProfile, s *Strategy, kvTotalMB int, opts Options) (*residentLayerPlan, string) {
	if !residentLayerCandidate(caps, model, opts) {
		return nil, "not a multi-GPU MoE with per-block sizes on a slot-rule backend"
	}
	// A vision projector needs room on the main card that this planner does
	// not price; such launches keep the other planners.
	if s.MMProjPath != "" {
		return nil, "a vision projector is attached"
	}
	shape := kvShapeForStrategy(s, opts.SWAFull)
	weights := residentSlotBytes(model, shape)
	slotMB := make([]float64, len(weights))
	kv := make([]float64, len(weights))
	if s.KVPlacement != "cpu" {
		kv = residentSlotKVMB(model, shape, kvTotalMB)
	}
	for i, b := range weights {
		slotMB[i] = float64(b)/1048576 + kv[i]
	}
	scoped := opts
	scoped.residentLayers = true
	pc := scoped.loadProbeCacheForStrategy(model, s, caps.GPUs)
	overhead := PlanningCUDAOverheadByGPU(opts.CacheDir, caps.GPUs)
	ctxPerSeq := s.ContextSize / max(1, s.Parallel)
	pipeline := s.KVPlacement != "cpu"
	cold := residentMoEComputeMB(model, s.UBatchSize, ctxPerSeq, pipeline)
	cards := make([]residentCard, len(caps.GPUs))
	for i, g := range caps.GPUs {
		c := residentCard{FreeMB: g.VRAMFreeMB(), ComputeMB: cold}
		if mb, ok := pc.layerOwnerComputeMB(g.Index); ok && mb > 0 {
			c.ComputeMB, c.Measured = mb, true
		}
		// Admission charges the larger of the runtime overhead and the card's
		// share of the VRAM margin, and the planner already removed that share
		// from free VRAM: only the overhead beyond it is charged here.
		c.FixedMB = c.ComputeMB + max(0, overhead[g.Index]-g.VRAMHeldBackMB)
		cards[i] = c
	}
	// Class membership rests on what is known: weights, KV and runtime
	// overhead. The cold compute estimate is an upper bound until the first
	// launch measures it, so it only ranks the cuts: the planner keeps as much
	// of it on every card as fits, and admission prices the exact argv.
	// A measured compute row is a hard charge; only the cold estimate of an
	// unmeasured card is scaled.
	//
	// A re-plan after a measured deficit starts from the launched plan: the
	// cut it moves as little as it can, and the short card keeps the reserve
	// it had, so the deficit is met by moving blocks off it; only the other
	// cards' estimates may shrink to take them.
	var ref []int
	held := 0.0
	if from := opts.ResidentFrom; from != nil && from.ResidentLayers && len(from.TensorSplit) == len(caps.GPUs) {
		devices, outputDev := layerDeviceAssignments(from.TensorSplit, model.NumLayers)
		ref = append(devices, outputDev)
		held = min(1, max(0, from.residentComputeScale))
	}
	scaled := func(scale float64) []residentCard {
		out := make([]residentCard, len(cards))
		for i, c := range cards {
			if c.Measured {
				out[i] = c
				continue
			}
			share := scale
			if opts.residentShortGPUs[caps.GPUs[i].Index] {
				share = max(share, held)
			}
			keep := int(math.Ceil(float64(c.ComputeMB) * share))
			c.FixedMB += keep - c.ComputeMB
			c.ComputeMB = keep
			out[i] = c
		}
		return out
	}
	scale := 1.0
	cut, ok := planResidentCut(slotMB, cards, ref)
	if !ok {
		if _, member := planResidentCut(slotMB, scaled(0), ref); !member {
			return nil, fmt.Sprintf("the %d blocks with their experts do not fit %d cards as whole layers", model.NumLayers, len(cards))
		}
		lo, hi := 0.0, 1.0
		for range 12 {
			mid := (lo + hi) / 2
			if _, fits := planResidentCut(slotMB, scaled(mid), ref); fits {
				lo = mid
			} else {
				hi = mid
			}
		}
		scale, cards = lo, scaled(lo)
		cut, _ = planResidentCut(slotMB, cards, ref)
	}
	split := residentTensorSplit(cut.Bounds)
	if !residentSplitMatches(split, cut.Bounds, model.NumLayers) {
		return nil, "no tensor split reproduces the whole-layer cut"
	}
	return &residentLayerPlan{Split: split, Cut: cut, Cards: cards, ComputeScale: scale}, ""
}

// residentLayersAtFloor is the automatic context of a whole-layer model that
// fits the cards only without its full cold compute reserve: the smallest
// automatic context, never a plan that moves experts to the CPU. nil when the
// model is not in the class there either.
func residentLayersAtFloor(caps *detect.Capabilities, model *ModelProfile, opts Options, floorContext int, qualities, placements []string) *Strategy {
	slots := max(1, opts.Parallel)
	for _, quality := range qualities {
		for _, kvPlacement := range placements {
			candidate := automaticContextCandidateOptions(opts, floorContext, quality, kvPlacement, slots)
			s, err := computeResolvedStrategy(caps, model, candidate)
			if err != nil || s == nil || !s.ResidentLayers {
				continue
			}
			s.ContextAuto = true
			s.ContextFitTier = "layer-resident"
			s.ContextFitEvidence = fmt.Sprintf("the smallest automatic context; the cards keep %.0f%% of the unmeasured compute reserve and the first launch measures it", s.residentComputeScale*100)
			fmt.Fprintf(os.Stderr, "[placement] context fit: %d tokens, %d slot(s), KV %s on %s (%s; %s)\n",
				s.ContextSize, strategySlots(s), s.KVType, s.KVPlacement, s.ContextFitTier, s.ContextFitEvidence)
			return s
		}
	}
	return nil
}

// buildResidentLayers turns a whole-layer plan into the strategy: a layer
// split in slot units, no overrides, no CPU experts, and the host footprint of
// a fully resident plan.
func buildResidentLayers(s *Strategy, caps *detect.Capabilities, model *ModelProfile, plan *residentLayerPlan, totalSizeMB, kvTotalMB int, opts Options) *Strategy {
	s.Type = MultiGPUDense
	s.ResidentLayers = true
	s.TensorSplit = append([]float64(nil), plan.Split...)
	s.SplitMode = "layer"
	s.OTString = ""
	s.NCPUMoE = 0
	s.residentComputeScale = plan.ComputeScale
	cpuKVMB := 0
	if s.KVPlacement == "cpu" {
		cpuKVMB = kvTotalMB
	}
	s.PlannedHostFootprintMB = residentHostFootprintMB(model, s.UBatchSize, totalSizeMB, cpuKVMB, s.MaxCheckpoints, s.Parallel, s.ContextSize, s.MeasuredCheckpointMB)
	// Every weight but the input embeddings (and a host lookup table) is
	// copied to the cards, so the file is read once: load it, unless the user
	// asked for mmap or the host part does not fit in free RAM.
	s.MMap = opts.ForceMMap || (!opts.NoMMap && s.PlannedHostFootprintMB > caps.RAM.FreeMB)
	if os.Getenv("GGRUN_TRACE_PLACEMENT") != "" {
		for j, c := range plan.Cards {
			fmt.Fprintf(os.Stderr, "[trace] resident layers card %d: slots %d-%d free=%d fixed=%d (compute %d measured=%v) need=%d\n",
				caps.GPUs[j].Index, plan.Cut.Bounds[j], plan.Cut.Bounds[j+1]-1, c.FreeMB, c.FixedMB, c.ComputeMB, c.Measured, plan.Cut.NeedMB[j])
		}
	}
	return s
}
