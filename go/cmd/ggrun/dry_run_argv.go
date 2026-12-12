package main

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/raketenkater/ggrun/pkg/placement"
)

// argvMemoryLines describes each card under the server argv when a placement
// override makes that argv differ from the planner's base plan, which the
// table rows above it describe. Model and KV come from the tensors the argv's
// own -ts/-ot put on the card; free and graph/runtime are the table's; an
// unmeasured compute buffer is charged the planner's cold estimate for the
// card's role under the argv and labelled estimated. The lines start with
// "[label] argv", never "[label] <card>", so tools reading the table rows are
// not misled.
func argvMemoryLines(label string, req *launchRequest, s *placement.Strategy, model *placement.ModelProfile, argv []string, device func(int) string) []string {
	if req == nil || req.mixedSplit == nil || s == nil || s.ResourceLedger == nil || len(s.ResourceLedger.Devices) == 0 {
		return nil
	}
	if device == nil {
		device = cudaDeviceLabel
	}
	ledger := s.ResourceLedger
	layout, err := placement.ArgvMemoryLayout(model, s, argv, len(ledger.Devices))
	if err != nil {
		return []string{fmt.Sprintf("[%s] argv per card: not derived (%v); the rows above are the planner's base plan, not the server argv", label, err)}
	}
	// Layout device i is backend device i (-ts and -ot ordinals); the rows
	// must be labelled in that order, or the lines would name the wrong card.
	for i, row := range ledger.Devices {
		if n, ok := labelOrdinal(device(row.GPU)); ok && n != i {
			return []string{fmt.Sprintf("[%s] argv per card: not derived (row %d is %s); the rows above are the planner's base plan, not the server argv", label, i, device(row.GPU))}
		}
	}
	missing := map[int]bool{}
	for _, gpu := range ledger.MissingComputeGPUs {
		missing[gpu] = true
	}
	kv := "KV from each block's cache layout"
	if !layout.KVByLayer {
		kv = "KV shared by owned blocks, estimated"
	}
	lines := []string{fmt.Sprintf("[%s] argv per card under the server argv's own -ts/-ot, from the model's tensor sizes; %s (the rows above are the planner's base plan):", label, kv)}
	for i, row := range ledger.Devices {
		d := layout.Devices[i]
		graph := row.GraphMB + row.RuntimeMB
		// A buffer counts as measured only on a card the plan used and
		// measured; a card the plan left unused has no measurement, even
		// though the ledger does not list it as missing.
		measured := !missing[row.GPU] && row.Role != "unused" && row.Active
		var line string
		if !measured {
			slack := row.FreeMB - d.ModelMB - d.KVMB - graph - d.ComputeEstimateMB
			line = fmt.Sprintf("[%s] argv %s free %6d - model %6d - KV %5d - graph/runtime %5d - compute %5d estimated = slack %6d MiB",
				label, device(row.GPU), row.FreeMB, d.ModelMB, d.KVMB, graph, d.ComputeEstimateMB, slack)
		} else {
			slack := row.FreeMB - d.ModelMB - d.KVMB - graph
			line = fmt.Sprintf("[%s] argv %s free %6d - model %6d - KV %5d - graph/runtime %5d (compute measured) = slack %6d MiB",
				label, device(row.GPU), row.FreeMB, d.ModelMB, d.KVMB, graph, slack)
		}
		lines = append(lines, line+" ("+argvCardHolds(d)+")")
	}
	host := "embeddings"
	if len(layout.HostExpertBlocks) > 0 {
		host += "; experts " + intRanges(layout.HostExpertBlocks)
	}
	return append(lines, fmt.Sprintf("[%s] argv host model %d MiB (%s)", label, layout.HostModelMB, host))
}

func argvCardHolds(d placement.ArgvDeviceMemory) string {
	var parts []string
	if len(d.Layers) > 0 || d.Output {
		layers := "layers " + intRanges(d.Layers)
		switch {
		case len(d.Layers) == 0:
			layers = "output"
		case d.Output:
			layers += " + output"
		}
		parts = append(parts, layers)
	}
	if len(d.ExpertBlocks) > 0 {
		parts = append(parts, "experts "+intRanges(d.ExpertBlocks))
	}
	if len(parts) == 0 {
		return "unused"
	}
	return strings.Join(parts, "; ")
}

// labelOrdinal is the trailing number of a device label (Vulkan2 -> 2).
func labelOrdinal(label string) (int, bool) {
	i := len(label)
	for i > 0 && label[i-1] >= '0' && label[i-1] <= '9' {
		i--
	}
	n, err := strconv.Atoi(label[i:])
	return n, err == nil
}

// intRanges writes ascending ints as ranges: 0-3,7.
func intRanges(v []int) string {
	var parts []string
	for i := 0; i < len(v); {
		j := i
		for j+1 < len(v) && v[j+1] == v[j]+1 {
			j++
		}
		if j > i {
			parts = append(parts, strconv.Itoa(v[i])+"-"+strconv.Itoa(v[j]))
		} else {
			parts = append(parts, strconv.Itoa(v[i]))
		}
		i = j + 1
	}
	return strings.Join(parts, ",")
}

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
