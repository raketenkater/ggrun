package main

import (
	"strings"
	"testing"

	"github.com/raketenkater/ggrun/pkg/placement"
)

// argvLinesPlan is a planner base plan on three cards whose compute buffers
// are unmeasured: the packer charged card 0, a split owner, its cold
// estimate, which the table's graph/runtime column does not show.
func argvLinesPlan() *placement.Strategy {
	s := &placement.Strategy{Type: placement.MoEOffload, ContextSize: 8192, BatchSize: 2048, UBatchSize: 512, Parallel: 1,
		KVPlacement: "cpu", KVType: "q8_0", Residency: "tight-resident", TensorSplit: []float64{0.3, 0.7, 0}, SplitMode: "layer", NCPUMoE: 4}
	s.ResourceLedger = &placement.ResourceLedger{Evidence: "incomplete-compute-evidence", MissingComputeGPUs: []int{0, 1, 2}}
	for i, role := range []string{"layers", "main/layers", "experts"} {
		s.ResourceLedger.Devices = append(s.ResourceLedger.Devices, placement.DeviceResourceLedger{
			GPU: i, Role: role, FreeMB: 20000, ModelMB: 1000, GraphMB: 1024, RequiredMB: 2024, SlackMB: 17976,
			Active: true, Evidence: "missing-compute-measurement"})
	}
	s.VRAMLedger = []placement.GPULedgerEntry{
		{GPU: 0, FreeMB: 20000, FixedMB: 1024 + 9000, RoomMB: 9000, ExpertLayers: 1},
		{GPU: 1, FreeMB: 20000, FixedMB: 1024 + 9000, RoomMB: 9000, ExpertLayers: 1},
		{GPU: 2, FreeMB: 20000, FixedMB: 1024, RoomMB: 18000, ExpertLayers: 2, ExpertOnly: true},
	}
	return s
}

func vulkanRow(i int) string { return "Vulkan" + string(rune('0'+i)) }

// The planner's own reserve: what the packer held back before experts on each
// card, beyond the table's graph/runtime column, labelled estimated while the
// compute buffer is unmeasured.
func TestDryRunPlannerReserveLines(t *testing.T) {
	got := strings.Join(plannerReserveLines("dry-run", argvLinesPlan(), vulkanRow), "\n")
	for _, w := range []string{
		"[dry-run] planner Vulkan0 held 10024 MiB before experts: graph/runtime 1024 + compute 9000 estimated; 1 expert layer(s) packed, 9000 MiB left",
		"[dry-run] planner Vulkan1 held 10024 MiB before experts: graph/runtime 1024 + compute 9000 estimated",
	} {
		if !strings.Contains(got, w) {
			t.Errorf("missing %q in\n%s", w, got)
		}
	}
	if strings.Contains(got, "Vulkan2") {
		t.Fatalf("a card whose reserve the table shows needs no line:\n%s", got)
	}
	// Measured compute: the column already carries it, nothing to add.
	s := argvLinesPlan()
	s.ResourceLedger.MissingComputeGPUs = nil
	for i := range s.ResourceLedger.Devices {
		s.ResourceLedger.Devices[i].GraphMB = 10024
		s.ResourceLedger.Devices[i].Evidence = "measured"
	}
	if got := plannerReserveLines("dry-run", s, vulkanRow); got != nil {
		t.Fatalf("measured reserve repeated: %q", got)
	}
}
