package placement

import (
	"fmt"
	"strings"

	"github.com/raketenkater/ggrun/pkg/detect"
)

// A joint companion seat (CompanionReservation.Joint) is chosen together with
// the main model's plan instead of before it: every candidate card is tried
// as the seat, the model is planned around it, and the best plan wins. Each
// candidate is a full Compute with the seat pinned, so every seated-first
// rule of the planner still holds.

func jointCompanionIndex(comps []CompanionReservation) int {
	for i, c := range comps {
		if c.Joint && c.VRAMMB > 0 {
			return i
		}
	}
	return -1
}

// jointSeatScore orders candidate plans: KV cache on the GPUs first, then no
// experts on the CPU, then a longer context, then the most compute reserve a
// whole-layer plan keeps, then the most VRAM left free on the seat's card.
type jointSeatScore struct {
	gpuKV      bool
	gpuExperts bool
	context    int
	reserve    float64
	seatSlack  int
}

func (a jointSeatScore) better(b jointSeatScore) bool {
	if a.gpuKV != b.gpuKV {
		return a.gpuKV
	}
	if a.gpuExperts != b.gpuExperts {
		return a.gpuExperts
	}
	if a.context != b.context {
		return a.context > b.context
	}
	if a.reserve != b.reserve {
		return a.reserve > b.reserve
	}
	return a.seatSlack > b.seatSlack
}

// jointScoreOf is a plan's score before the seat's slack is known.
func jointScoreOf(s *Strategy) jointSeatScore {
	return jointSeatScore{
		gpuKV:      s.KVPlacement != "cpu",
		context:    s.ContextSize,
		gpuExperts: s.NCPUMoE == 0 && !strings.Contains(strings.ToUpper(s.OTString), "=CPU"),
		reserve:    s.residentComputeScale,
		seatSlack:  -1 << 30,
	}
}

func computeWithJointSeat(caps *detect.Capabilities, model *ModelProfile, opts Options) (*Strategy, error) {
	idx := jointCompanionIndex(opts.Companions)
	seat := opts.Companions[idx]
	name := seat.Name
	if name == "" {
		name = "companion"
	}
	// Candidates and seats are physical indexes; the ledger counts runtime ones.
	candidates := seat.GPUPreference
	if len(candidates) == 0 {
		candidates = opts.GPUs
	}
	if len(candidates) == 0 && caps != nil {
		for _, g := range caps.GPUs {
			candidates = append(candidates, g.Index)
		}
	}
	_, runtimeToPhysical, _ := restrictGPUsWithPhysical(caps, opts.GPUs)
	runtimeOf := func(physical int) int {
		for runtime, p := range runtimeToPhysical {
			if p == physical {
				return runtime
			}
		}
		if runtimeToPhysical == nil {
			return physical
		}
		return -1
	}

	var best *Strategy
	var bestScore jointSeatScore
	var firstErr error
	for _, gpu := range candidates {
		o := opts
		o.quietContextFit = true
		o.Companions = append([]CompanionReservation(nil), opts.Companions...)
		pinned := seat
		pinned.Joint = false
		pinned.GPUPreference = []int{gpu}
		o.Companions[idx] = pinned
		s, err := Compute(caps, model, o)
		if err != nil || s == nil {
			if firstErr == nil {
				firstErr = err
			}
			continue
		}
		seated := false
		for _, cp := range s.CompanionPlacements {
			seated = seated || cp.Name == name && cp.GPU == gpu
		}
		if !seated {
			continue
		}
		score := jointScoreOf(s)
		for _, d := range BuildResourceLedger(caps, model, s, o).Devices {
			if d.GPU == runtimeOf(gpu) {
				score.seatSlack = d.SlackMB
			}
		}
		if best == nil || score.better(bestScore) {
			best, bestScore = s, score
		}
	}
	// A seat is reserved only beside a plan that keeps the model's experts
	// and KV cache on the cards as well as the plan without it does; else the
	// model is planned alone and the launch serves without the companion
	// (the Claude Code reviewer: reviews go through the main model).
	alone := opts
	alone.quietContextFit = true
	alone.Companions = append(append([]CompanionReservation(nil), opts.Companions[:idx]...), opts.Companions[idx+1:]...)
	if best == nil || !bestScore.gpuKV || !bestScore.gpuExperts {
		if unseated, err := Compute(caps, model, alone); err == nil && unseated != nil {
			u := jointScoreOf(unseated)
			if best == nil || u.gpuKV && !bestScore.gpuKV || u.gpuExperts && !bestScore.gpuExperts {
				if !opts.quietContextFit {
					fmt.Printf("[placement] no card seats %s (%d MB) beside the model with its experts and KV cache on the cards; planned without it\n", name, seat.VRAMMB)
				}
				best = unseated
			}
		}
	}
	if best == nil {
		if firstErr == nil {
			firstErr = fmt.Errorf("companion %s needs %d MB VRAM but no card can seat it beside the model", name, seat.VRAMMB)
		}
		return nil, firstErr
	}
	if best.ContextAuto && best.ContextFitTier != "verified" && !opts.quietContextFit {
		printContextFit(best)
	}
	return best, nil
}
