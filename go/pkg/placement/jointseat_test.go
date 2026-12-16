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

// No card holds the seat beside the model: the error names the companion.
func TestJointSeatThatFitsNowhereIsAnError(t *testing.T) {
	caps, model, opts := residentTestCaps(1), residentTestModel(), residentTestOptions(t)
	opts.Companions = []CompanionReservation{{Name: "reviewer", VRAMMB: 9000, Joint: true}}
	if _, err := Compute(caps, model, opts); err == nil {
		t.Fatal("a 9000 MB seat on an 8192 MB card planned")
	}
}
