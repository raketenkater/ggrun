package placement

import (
	"math"
)

// Whole-layer cuts.
//
// Under a layer split without tensor overrides every block's tensors (attention,
// router, shared and routed experts) and its KV sit on the card that owns the
// block, and the output head on the card that owns the last slot. Only the routed
// experts of the first blocks can stay in RAM (--n-cpu-moe). The split is
// written in slot units with the cuts at half a slot, so the backend's float
// walk cannot move a block across a boundary.

// residentSlotBytes are the weight bytes of every backend slot under a
// whole-layer plan without overrides: one entry per block (block tensors,
// router, shared and routed experts; NextN blocks only under MTP decoding)
// and a last entry for the output slot (the head and the remaining global
// tensors). Token embeddings stay on the host.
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
		out[il] = backbone + layerByteValue(model.ExpertAuxLayerBytes, il) + layerByteValue(model.ShexpLayerBytes, il) + routedLayerBytes(model, il)
	}
	global := model.NonExpertBytes - model.TokenEmbdBytes - model.OutputBytes - model.ExpertAuxBytes - layerSum
	out[n] = model.OutputBytes + max(0, global)
	return out
}

// routedLayerBytes are the bytes of one block's routed experts.
func routedLayerBytes(model *ModelProfile, il int) int64 {
	if len(model.RoutedExpertLayerBytes) > 0 {
		return layerByteValue(model.RoutedExpertLayerBytes, il)
	}
	return max(0, layerByteValue(model.ExpertLayerBytes, il)-layerByteValue(model.ShexpLayerBytes, il))
}

// residentDeviceWeightMB is the weight MiB on each entry of a layer split, by
// the backend's slot rule, with the experts of the first hostLayers blocks in
// RAM.
func residentDeviceWeightMB(model *ModelProfile, shape kvCacheShape, split []float64, hostLayers int) ([]int, bool) {
	if model == nil || model.NumLayers <= 0 || len(model.NonExpertLayerBytes) < model.NumLayers || len(split) == 0 {
		return nil, false
	}
	slots := residentSlotBytes(model, shape)
	for il := range min(hostLayers, model.NumLayers) {
		slots[il] = max(0, slots[il]-routedLayerBytes(model, il))
	}
	devices, outputDev := layerDeviceAssignments(split, model.NumLayers)
	bytes := make([]int64, len(split))
	for slot, dev := range append(append([]int(nil), devices...), outputDev) {
		if dev >= 0 && dev < len(bytes) {
			bytes[dev] += slots[slot]
		}
	}
	out := make([]int, len(split))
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

// residentCard is one card's budget for a whole-layer cut, in MiB.
type residentCard struct {
	FreeMB  int // planning free VRAM
	FixedMB int // overhead, compute and growth reserve
}

// planResidentCut gives every card one contiguous slot range, in card order,
// that fits it, and keeps the fullest card as empty as possible. slotMB is the
// per-slot weight+KV MiB including the output slot. Card j owns slots
// [bounds[j], bounds[j+1]). ok is false when no such assignment fits.
func planResidentCut(slotMB []float64, cards []residentCard) (bounds []int, ok bool) {
	slots, m := len(slotMB), len(cards)
	if m == 0 || slots < m {
		return nil, false
	}
	prefix := make([]float64, slots+1)
	for i, v := range slotMB {
		prefix[i+1] = prefix[i] + v
	}
	inf := math.Inf(1)
	fill := func(j, a, b int) float64 {
		need := float64(cards[j].FixedMB) + prefix[b] - prefix[a]
		if cards[j].FreeMB <= 0 || need > float64(cards[j].FreeMB) {
			return inf
		}
		return need / float64(cards[j].FreeMB)
	}
	// best[j][b] is the smallest max fill when cards 0..j-1 own slots [0, b).
	best := make([][]float64, m+1)
	from := make([][]int, m+1)
	for j := range best {
		best[j] = make([]float64, slots+1)
		from[j] = make([]int, slots+1)
		for b := range best[j] {
			best[j][b] = inf
		}
	}
	best[0][0] = 0
	for j := 1; j <= m; j++ {
		for b := j; b <= slots; b++ {
			for a := j - 1; a < b; a++ {
				if math.IsInf(best[j-1][a], 1) {
					continue
				}
				// Ties go to the later cut: earlier cards take more, which
				// keeps the result stable as budgets move by a few MiB.
				f := math.Max(best[j-1][a], fill(j-1, a, b))
				if !math.IsInf(f, 1) && f <= best[j][b] {
					best[j][b], from[j][b] = f, a
				}
			}
		}
	}
	if math.IsInf(best[m][slots], 1) {
		return nil, false
	}
	bounds = make([]int, m+1)
	bounds[m] = slots
	for j := m; j > 0; j-- {
		bounds[j-1] = from[j][bounds[j]]
	}
	return bounds, true
}

// residentCutFits reports whether a given cut fits the cards.
func residentCutFits(slotMB []float64, cards []residentCard, bounds []int) bool {
	if len(bounds) != len(cards)+1 || bounds[0] != 0 || bounds[len(cards)] != len(slotMB) {
		return false
	}
	for j, c := range cards {
		if bounds[j+1] <= bounds[j] {
			return false
		}
		need := float64(c.FixedMB)
		for _, mb := range slotMB[bounds[j]:bounds[j+1]] {
			need += mb
		}
		if need > float64(c.FreeMB) {
			return false
		}
	}
	return true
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

// residentCutOfSplit is the cut the backend makes of a layer split, or false
// when an entry gets no slot.
func residentCutOfSplit(split []float64, numLayers int) ([]int, bool) {
	if len(split) == 0 || numLayers <= 0 {
		return nil, false
	}
	devices, outputDev := layerDeviceAssignments(split, numLayers)
	bounds := make([]int, 1, len(split)+1)
	for slot, dev := range append(append([]int(nil), devices...), outputDev) {
		switch {
		case dev == len(bounds)-1:
		case dev == len(bounds) && slot > 0:
			bounds = append(bounds, slot)
		default:
			return nil, false
		}
	}
	if len(bounds) != len(split) {
		return nil, false
	}
	return append(bounds, numLayers+1), true
}
