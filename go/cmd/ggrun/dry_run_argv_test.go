package main

import (
	"fmt"
	"strings"
	"testing"

	"github.com/raketenkater/ggrun/pkg/placement"
)

const argvTestMiB = int64(1 << 20)

// argvLinesModel: four MoE blocks of 100 MiB layer tensors, 400 MiB routed
// experts, 50 MiB shared expert and 10 MiB router; 200 MiB host embeddings
// and a 300 MiB output head.
func argvLinesModel() *placement.ModelProfile {
	m := &placement.ModelProfile{Path: "/models/m.gguf", NumLayers: 4, IsMoE: true, HiddenSize: 65536, ContextSize: 8192}
	for range 4 {
		m.NonExpertLayerBytes = append(m.NonExpertLayerBytes, 100*argvTestMiB)
		m.RoutedExpertLayerBytes = append(m.RoutedExpertLayerBytes, 400*argvTestMiB)
		m.ShexpLayerBytes = append(m.ShexpLayerBytes, 50*argvTestMiB)
		m.ExpertAuxLayerBytes = append(m.ExpertAuxLayerBytes, 10*argvTestMiB)
		m.ExpertLayerBytes = append(m.ExpertLayerBytes, 450*argvTestMiB)
	}
	m.TokenEmbdBytes, m.OutputBytes = 200*argvTestMiB, 300*argvTestMiB
	m.ExpertBytes, m.ShexpBytes, m.ExpertAuxBytes = 4*450*argvTestMiB, 4*50*argvTestMiB, 4*10*argvTestMiB
	m.NonExpertBytes = 4*100*argvTestMiB + 4*10*argvTestMiB + 200*argvTestMiB + 300*argvTestMiB
	return m
}

// argvLinesPlan is a planner base plan on three cards whose compute buffers
// are unmeasured: the packer charged card 0, a split owner, its cold
// estimate, which the table's graph/runtime column does not show.
func argvLinesPlan() *placement.Strategy {
	s := plannedSplit()
	s.Type, s.KVPlacement, s.Residency = placement.MoEOffload, "cpu", "tight-resident"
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

// A dry run with a hand-set split prints, beside the planner's table, each
// card's memory under the server argv's own -ts and -ot: the model MiB of the
// tensors that argv puts there, and the compute reserve labelled estimated
// while it is unmeasured. Two overrides give the same table and different
// argv lines.
func TestDryRunArgvLinesDescribeTheOverride(t *testing.T) {
	model := argvLinesModel()
	owner := 0
	lines := map[string]string{}
	tables := map[string]string{}
	for name, f := range map[string]mixedSplitFlags{
		"all layers on 0": {TensorSplit: "1,0,0", ExpertLayers: "0-1,2-2,3-3", SplitMode: "layer"},
		"layers on 1, 2":  {TensorSplit: "0,1,1", ExpertLayers: "-,0-1,-", SplitMode: "layer"},
	} {
		req := splitRequest(f)
		if err := prepareMixedSplit(req, model, nil, func(string) {}); err != nil {
			t.Fatal(err)
		}
		s := argvLinesPlan()
		argv := append([]string{"/b/llama-server"}, mixedArgsStrategy(req, s).Args(model.Path, 8080)...)
		tables[name] = strings.Join(optimizationSummaryLinesFor("dry-run", s, true, vulkanRow), "\n")
		lines[name] = strings.Join(argvMemoryLines("dry-run", req, s, model, argv, vulkanRow), "\n")
		if owner == 0 {
			if l, err := placement.ArgvMemoryLayout(model, s, argv, 3); err == nil && len(l.Devices) == 3 {
				owner = l.Devices[0].ComputeEstimateMB
			}
		}
	}
	if tables["all layers on 0"] != tables["layers on 1, 2"] {
		t.Fatalf("the planner's table must stay the base plan's:\n%s\n---\n%s", tables["all layers on 0"], tables["layers on 1, 2"])
	}
	for name, want := range map[string][]string{
		"all layers on 0": {
			fmt.Sprintf("[dry-run] argv Vulkan0 free  20000 - model   1620 - KV     0 - graph/runtime  1024 - compute %5d estimated = slack %6d MiB", owner, 20000-1620-1024-owner),
			"[dry-run] argv Vulkan1 free  20000 - model    460 - KV     0 - graph/runtime  1024 - compute  1024 estimated = slack  17492 MiB",
			"[dry-run] argv Vulkan2 free  20000 - model    460 - KV     0 - graph/runtime  1024 - compute  1024 estimated = slack  17492 MiB",
			"(layers 0-3 + output; experts 0-1)", "(experts 2)", "(experts 3)",
			"[dry-run] argv host model 200 MiB",
		},
		"layers on 1, 2": {
			"[dry-run] argv Vulkan0 free  20000 - model      0 - KV     0 - graph/runtime  1024 - compute     0 estimated = slack  18976 MiB (unused)",
			"[dry-run] argv Vulkan1 free  20000 - model   1280 - KV     0",
			"[dry-run] argv Vulkan2 free  20000 - model    460 - KV     0",
			"(layers 0-2; experts 0-1)", "(layers 3 + output)",
			"[dry-run] argv host model 1000 MiB (embeddings; experts 2-3)",
		},
	} {
		got := lines[name]
		if !strings.Contains(got, "the server argv's own -ts/-ot") {
			t.Fatalf("%s: no header naming the argv:\n%s", name, got)
		}
		for _, w := range want {
			if !strings.Contains(got, w) {
				t.Errorf("%s: missing %q in\n%s", name, w, got)
			}
		}
		// The rows tools parse ("[dry-run] VulkanN ...") stay the table's only.
		for _, l := range strings.Split(got, "\n") {
			if strings.HasPrefix(l, "[dry-run] Vulkan") {
				t.Fatalf("%s: an argv line looks like a table row: %q", name, l)
			}
		}
	}
	// Without an override the argv is the plan's: no argv lines.
	plain := splitRequest(mixedSplitFlags{})
	if got := argvMemoryLines("dry-run", plain, argvLinesPlan(), model, []string{"/b/llama-server"}, vulkanRow); got != nil {
		t.Fatalf("argv lines without an override: %q", got)
	}
}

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

// Compute counts as measured only on a card the plan used and measured. A card
// the plan left unused is not in the ledger's missing list, but nothing was
// measured on it: under an override that fills it, its compute is the role's
// estimate.
func TestDryRunArgvLinesMeasuredOnlyWherePlanned(t *testing.T) {
	model := argvLinesModel()
	req := splitRequest(mixedSplitFlags{TensorSplit: "1,0,0", ExpertLayers: "0-1,2-2,3-3", SplitMode: "layer"})
	if err := prepareMixedSplit(req, model, nil, func(string) {}); err != nil {
		t.Fatal(err)
	}
	s := argvLinesPlan()
	s.ResourceLedger.MissingComputeGPUs = nil
	s.ResourceLedger.Devices[0].GraphMB, s.ResourceLedger.Devices[0].Evidence = 3000, "measured"
	s.ResourceLedger.Devices[1].GraphMB, s.ResourceLedger.Devices[1].Evidence = 900, "measured"
	unused := &s.ResourceLedger.Devices[2]
	unused.Role, unused.Active, unused.Evidence, unused.ModelMB, unused.GraphMB = "unused", false, "", 0, 0
	argv := append([]string{"/b/llama-server"}, mixedArgsStrategy(req, s).Args(model.Path, 8080)...)
	got := strings.Join(argvMemoryLines("dry-run", req, s, model, argv, vulkanRow), "\n")
	for _, w := range []string{
		"[dry-run] argv Vulkan0 free  20000 - model   1620 - KV     0 - graph/runtime  3000 (compute measured) = slack  15380 MiB",
		"[dry-run] argv Vulkan1 free  20000 - model    460 - KV     0 - graph/runtime   900 (compute measured) = slack  18640 MiB",
		"[dry-run] argv Vulkan2 free  20000 - model    460 - KV     0 - graph/runtime     0 - compute  1024 estimated = slack  18516 MiB (experts 3)",
	} {
		if !strings.Contains(got, w) {
			t.Errorf("missing %q in\n%s", w, got)
		}
	}
}

// Layout device i is backend device i: rows labelled out of that order are
// refused rather than printed under the wrong card.
func TestDryRunArgvLinesRefuseMislabelledRows(t *testing.T) {
	model := argvLinesModel()
	req := splitRequest(mixedSplitFlags{TensorSplit: "1,0,0", SplitMode: "layer"})
	if err := prepareMixedSplit(req, model, nil, func(string) {}); err != nil {
		t.Fatal(err)
	}
	s := argvLinesPlan()
	argv := append([]string{"/b/llama-server"}, mixedArgsStrategy(req, s).Args(model.Path, 8080)...)
	swapped := func(i int) string { return vulkanRow(2 - i) }
	got := argvMemoryLines("dry-run", req, s, model, argv, swapped)
	if len(got) != 1 || !strings.Contains(got[0], "not derived") {
		t.Fatalf("mislabelled rows printed: %q", got)
	}
}
