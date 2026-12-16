package placement

import "testing"

// The reviewer seat is planned with the model: the whole-layer plan keeps its
// class and the seat lands on the card with room to spare, named by its
// physical index also when --gpus renumbers the cards.
func TestJointSeatPlansTheModelAroundTheSeat(t *testing.T) {
	for _, tc := range []struct {
		name string
		gpus []int
		want int
	}{
		{"all cards", nil, 4},
		{"a --gpus subset", []int{1, 2, 3, 4}, 4},
	} {
		caps, model, opts := residentTestCaps(5), residentTestModel(), residentTestOptions(t)
		caps.GPUs[0].VRAMTotalMB = 4096
		caps.GPUs[4].VRAMTotalMB = 12288
		opts.GPUs = tc.gpus
		opts.Companions = []CompanionReservation{{Name: "reviewer", VRAMMB: 2600, Joint: true}}
		s, err := Compute(caps, model, opts)
		if err != nil {
			t.Fatalf("%s: compute: %v", tc.name, err)
		}
		if !s.ResidentLayers || s.NCPUMoE != 0 {
			t.Fatalf("%s: the seat pushed the model out of whole layers: type=%s ncpumoe=%d", tc.name, s.Type, s.NCPUMoE)
		}
		seat := -2
		for _, cp := range s.CompanionPlacements {
			if cp.Name == "reviewer" {
				seat = cp.GPU
			}
		}
		if seat != tc.want {
			t.Fatalf("%s: seat on GPU %d, want %d", tc.name, seat, tc.want)
		}

		// A re-plan with the seat pinned where it runs keeps it there.
		pinned := opts
		pinned.Companions = []CompanionReservation{{Name: "reviewer", VRAMMB: 2600, GPUPreference: []int{seat}}}
		again, err := ReplanAfterOOM(caps, model, pinned, map[int]int{seat: 300})
		if err != nil {
			t.Fatalf("%s: re-plan: %v", tc.name, err)
		}
		for _, cp := range again.CompanionPlacements {
			if cp.Name == "reviewer" && cp.GPU != seat {
				t.Fatalf("%s: re-plan moved the seat from GPU %d to %d", tc.name, seat, cp.GPU)
			}
		}
	}
}

// No card holds the seat beside the model: the model is planned alone, with
// no seat, and the launch serves without the companion.
func TestJointSeatThatFitsNowhereIsDropped(t *testing.T) {
	caps, model, opts := residentTestCaps(5), residentTestModel(), residentTestOptions(t)
	opts.Companions = []CompanionReservation{{Name: "reviewer", VRAMMB: 9000, Joint: true}}
	s, err := Compute(caps, model, opts)
	if err != nil {
		t.Fatalf("a seat that fits nowhere failed the plan: %v", err)
	}
	alone := opts
	alone.Companions = nil
	want, err := Compute(caps, model, alone)
	if err != nil {
		t.Fatal(err)
	}
	for _, cp := range s.CompanionPlacements {
		if cp.Name == "reviewer" {
			t.Fatalf("a 9000 MB seat on 8192 MB cards was placed on GPU %d", cp.GPU)
		}
	}
	if s.ResidentLayers != want.ResidentLayers || s.ContextSize != want.ContextSize || s.NCPUMoE != want.NCPUMoE {
		t.Fatalf("plan without the seat = resident %v ctx %d ncpumoe %d, want %v %d %d",
			s.ResidentLayers, s.ContextSize, s.NCPUMoE, want.ResidentLayers, want.ContextSize, want.NCPUMoE)
	}
}

// A seat that fits only by moving the model's experts off the cards is not
// taken: the plan keeps the experts on the cards and has no seat.
func TestJointSeatThatCostsTheExpertsIsDropped(t *testing.T) {
	caps, model, opts := residentTestCaps(5), residentTestModel(), residentTestOptions(t)
	for i := range caps.GPUs {
		caps.GPUs[i].VRAMTotalMB = 6500
	}
	pinned := opts
	pinned.Companions = []CompanionReservation{{Name: "reviewer", VRAMMB: 2600, GPUPreference: []int{4}}}
	if forced, err := Compute(caps, model, pinned); err != nil || forced.NCPUMoE == 0 {
		t.Fatalf("fixture: a seat on GPU 4 should move experts to the CPU: err %v", err)
	}
	opts.Companions = []CompanionReservation{{Name: "reviewer", VRAMMB: 2600, Joint: true}}
	s, err := Compute(caps, model, opts)
	if err != nil {
		t.Fatal(err)
	}
	if !s.ResidentLayers || s.NCPUMoE != 0 {
		t.Fatalf("the seat moved experts off the cards: resident %v ncpumoe %d", s.ResidentLayers, s.NCPUMoE)
	}
	for _, cp := range s.CompanionPlacements {
		if cp.Name == "reviewer" {
			t.Fatalf("a seat that costs the experts was placed on GPU %d", cp.GPU)
		}
	}
}
