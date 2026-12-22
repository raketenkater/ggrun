package main

import (
	"fmt"

	"github.com/raketenkater/ggrun/pkg/placement"
)

// plannerReserveLines shows what the planner's expert packer held back on
// each card before experts beyond the table's graph/runtime column: a cold
// compute estimate while the compute buffer is unmeasured (the table charges
// only measured buffers), so the table's slack is not room the plan left.
func plannerReserveLines(label string, s *placement.Strategy, device func(int) string) []string {
	if s == nil || s.ResourceLedger == nil || len(s.VRAMLedger) == 0 {
		return nil
	}
	if device == nil {
		device = cudaDeviceLabel
	}
	missing := map[int]bool{}
	for _, gpu := range s.ResourceLedger.MissingComputeGPUs {
		missing[gpu] = true
	}
	packed := map[int]placement.GPULedgerEntry{}
	for _, e := range s.VRAMLedger {
		packed[e.GPU] = e
	}
	var lines []string
	for _, row := range s.ResourceLedger.Devices {
		e, ok := packed[row.GPU]
		if !ok {
			continue
		}
		shown := row.GraphMB + row.RuntimeMB
		extra := e.FixedMB - shown
		if extra <= 0 {
			continue
		}
		what := fmt.Sprintf("compute %d estimated", extra)
		if !missing[e.GPU] {
			what = fmt.Sprintf("reserve %d not in the table", extra)
		}
		lines = append(lines, fmt.Sprintf("[%s] planner %s held %d MiB before experts: graph/runtime %d + %s; %d expert layer(s) packed, %d MiB left",
			label, device(e.GPU), e.FixedMB, shown, what, e.ExpertLayers, e.RoomMB))
	}
	return lines
}
