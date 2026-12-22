package placement

import (
	"fmt"
	"math"
	"math/rand"
	"slices"
	"strconv"
	"testing"
)

// printedSplit reads split values back the way the backend gets them.
func printedSplit(split []float64) []float64 {
	out := make([]float64, len(split))
	for i, v := range split {
		out[i], _ = strconv.ParseFloat(fmt.Sprintf("%.2f", v), 64)
	}
	return out
}

// On random blocks and cards the cut covers every slot, keeps every card within
// its budget and leaves the fullest card as empty as the best cut of all, and
// the emitted split makes the backend cut exactly there.
func TestPlanResidentCutProperties(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	fitted := 0
	for range 2000 {
		slotMB := make([]float64, 2+rng.Intn(10))
		for i := range slotMB {
			slotMB[i] = float64(rng.Intn(900))
		}
		cards := make([]residentCard, 1+rng.Intn(4))
		for i := range cards {
			cards[i] = residentCard{FreeMB: rng.Intn(4000), FixedMB: rng.Intn(500)}
		}
		fill := func(bounds []int) float64 {
			worst := 0.0
			for j, c := range cards {
				need := float64(c.FixedMB)
				for _, mb := range slotMB[bounds[j]:bounds[j+1]] {
					need += mb
				}
				if c.FreeMB <= 0 || need > float64(c.FreeMB) {
					return math.Inf(1)
				}
				worst = math.Max(worst, need/float64(c.FreeMB))
			}
			return worst
		}
		best := math.Inf(1)
		bounds := []int{0}
		var walk func()
		walk = func() {
			last := bounds[len(bounds)-1]
			if len(bounds) == len(cards) {
				if last < len(slotMB) {
					best = math.Min(best, fill(append(slices.Clone(bounds), len(slotMB))))
				}
				return
			}
			for next := last + 1; next < len(slotMB); next++ {
				bounds = append(bounds, next)
				walk()
				bounds = bounds[:len(bounds)-1]
			}
		}
		walk()

		cut, ok := planResidentCut(slotMB, cards)
		if ok != !math.IsInf(best, 1) {
			t.Fatalf("slots %v cards %v: ok=%v, best fill %v", slotMB, cards, ok, best)
		}
		if !ok {
			continue
		}
		fitted++
		if !residentCutFits(slotMB, cards, cut) || math.Abs(fill(cut)-best) > 1e-9 {
			t.Fatalf("slots %v cards %v: cut %v fills %v, best %v", slotMB, cards, cut, fill(cut), best)
		}
		if got, ok := residentCutOfSplit(printedSplit(residentTensorSplit(cut)), len(slotMB)-1); !ok || !slices.Equal(got, cut) {
			t.Fatalf("cut %v emits %v, which the backend cuts at %v", cut, residentTensorSplit(cut), got)
		}
	}
	if fitted < 200 {
		t.Fatalf("only %d of the random cases fit", fitted)
	}
}

func TestResidentCutOfSplitRefusesAnEmptyCard(t *testing.T) {
	for _, split := range [][]float64{{1, 0, 1}, {0, 1}, {1, 1, 0}, {100, 0.1}, {}} {
		if cut, ok := residentCutOfSplit(split, 4); ok {
			t.Errorf("split %v: cut %v", split, cut)
		}
	}
}
