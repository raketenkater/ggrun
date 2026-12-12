package placement

import (
	"reflect"
	"strings"
	"testing"
)

const argvMiB = int64(1 << 20)

// argvTestModel has four MoE blocks of 100 MiB layer tensors, 400 MiB routed
// experts, 50 MiB shared expert and 10 MiB router each; 200 MiB host
// embeddings, a 300 MiB output head and 20 MiB of other global tensors.
func argvTestModel() *ModelProfile {
	m := &ModelProfile{NumLayers: 4, IsMoE: true, HiddenSize: 65536, ContextSize: 8192}
	for range 4 {
		m.NonExpertLayerBytes = append(m.NonExpertLayerBytes, 100*argvMiB)
		m.RoutedExpertLayerBytes = append(m.RoutedExpertLayerBytes, 400*argvMiB)
		m.ShexpLayerBytes = append(m.ShexpLayerBytes, 50*argvMiB)
		m.ExpertAuxLayerBytes = append(m.ExpertAuxLayerBytes, 10*argvMiB)
		m.ExpertLayerBytes = append(m.ExpertLayerBytes, 450*argvMiB)
	}
	m.TokenEmbdBytes, m.OutputBytes = 200*argvMiB, 300*argvMiB
	m.ExpertBytes, m.ShexpBytes, m.ExpertAuxBytes = 4*450*argvMiB, 4*50*argvMiB, 4*10*argvMiB
	m.NonExpertBytes = 4*100*argvMiB + 4*10*argvMiB + 200*argvMiB + 300*argvMiB + 20*argvMiB
	return m
}

func argvTestStrategy() *Strategy {
	return &Strategy{Type: MoEOffload, ContextSize: 4096, UBatchSize: 512, Parallel: 1, KVPlacement: "cpu"}
}

func argvOT(rules ...string) string { return strings.Join(rules, ",") }

func expertRule(layers, dev string) string {
	return `blk\.(` + layers + `)\.` + ExpertTensorPattern + `.*=` + dev
}

func modelMB(l ArgvMemory) []int {
	out := []int{}
	for _, d := range l.Devices {
		out = append(out, d.ModelMB)
	}
	return out
}

// Each device holds what the argv's own -ts, -ot and --n-cpu-moe put there:
// the layer split by the slot rule, a whole-layer -ot rule moving routed and
// shared experts and the router, the trailing exps=CPU moving routed experts
// only, and --n-cpu-moe matching only what no -ot rule matched.
func TestArgvMemoryLayoutFollowsTheArgv(t *testing.T) {
	m := argvTestModel()
	for _, c := range []struct {
		name     string
		argv     []string
		want     []int
		host     int
		expertOn [][]int
		hostExp  []int
		layers   [][]int
		output   int
	}{
		{
			name: "all layers on 0, experts one block per card",
			argv: []string{"-ngl", "999", "--tensor-split", "1.00,0.00,0.00", "--split-mode", "layer",
				"-ot", argvOT(expertRule("0|1", "Vulkan0"), expertRule("2", "Vulkan1"), expertRule("3", "Vulkan2"), "exps=CPU"), "--n-cpu-moe", "4"},
			want: []int{4*100 + 2*460 + 320, 460, 460}, host: 200,
			expertOn: [][]int{{0, 1}, {2}, {3}}, layers: [][]int{{0, 1, 2, 3}, nil, nil}, output: 0,
		},
		{
			name: "layers on 1 and 2, experts of blocks 2-3 on the CPU",
			argv: []string{"--tensor-split", "0.00,1.00,1.00", "-ot", argvOT(expertRule("0|1", "Vulkan1"), "exps=CPU")},
			// 5 slots over cum [0, .5, 1]: blocks 0-2 on 1, block 3 and the output on 2.
			want: []int{0, 3*100 + 2*460 + 60, 100 + 60 + 320}, host: 200 + 2*400,
			expertOn: [][]int{nil, {0, 1}, nil}, hostExp: []int{2, 3}, layers: [][]int{nil, {0, 1, 2}, {3}}, output: 2,
		},
		{
			name: "--n-cpu-moe alone moves routed experts of the first blocks",
			argv: []string{"--tensor-split", "1,1,0", "--n-cpu-moe", "1"},
			// 5 slots over cum [.5, 1, 1]: blocks 0-2 on 0, block 3 and the output on 1.
			want: []int{3*560 - 400, 560 + 320, 0}, host: 200 + 400,
			expertOn: [][]int{{1, 2}, {3}, nil}, hostExp: []int{0}, layers: [][]int{{0, 1, 2}, {3}, nil}, output: 1,
		},
	} {
		t.Run(c.name, func(t *testing.T) {
			got, err := ArgvMemoryLayout(m, argvTestStrategy(), c.argv, 3)
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(modelMB(got), c.want) || got.HostModelMB != c.host {
				t.Fatalf("model MiB %v host %d, want %v host %d", modelMB(got), got.HostModelMB, c.want, c.host)
			}
			if !reflect.DeepEqual(got.HostExpertBlocks, c.hostExp) {
				t.Fatalf("host expert blocks %v, want %v", got.HostExpertBlocks, c.hostExp)
			}
			for i, d := range got.Devices {
				if !reflect.DeepEqual(d.ExpertBlocks, c.expertOn[i]) || !reflect.DeepEqual(d.Layers, c.layers[i]) || d.Output != (i == c.output) {
					t.Fatalf("device %d: layers %v experts %v output %v", i, d.Layers, d.ExpertBlocks, d.Output)
				}
			}
		})
	}
}

// The compute estimate follows the device's role under the argv: the cold
// split-owner estimate where it holds layers, the floor where it holds only
// expert tensors, nothing where it holds nothing.
func TestArgvMemoryLayoutComputeByRole(t *testing.T) {
	m := argvTestModel()
	s := argvTestStrategy()
	got, err := ArgvMemoryLayout(m, s, []string{"--tensor-split", "1,0,0", "-ot", argvOT(expertRule("3", "Vulkan1"), "exps=CPU")}, 3)
	if err != nil {
		t.Fatal(err)
	}
	owner := firstLaunchComputeBufMBForGPUParallelAtContext(m, s.UBatchSize, 1, s.ContextSize, 0, nil)
	if owner <= computeFloorMB {
		t.Fatalf("the fixture must tell the owner estimate (%d) from the floor", owner)
	}
	if c := []int{got.Devices[0].ComputeEstimateMB, got.Devices[1].ComputeEstimateMB, got.Devices[2].ComputeEstimateMB}; !reflect.DeepEqual(c, []int{owner, computeFloorMB, 0}) {
		t.Fatalf("compute %v, want [%d %d 0]", c, owner, computeFloorMB)
	}
}

// Without the model's per-layer sizes, or for a split mode that does not
// place whole layers, there is no layout to report: an error, never an
// average.
func TestArgvMemoryLayoutRefusesWhatItCannotDerive(t *testing.T) {
	bare := &ModelProfile{NumLayers: 4, IsMoE: true, ExpertBytes: 1 << 30, NonExpertBytes: 1 << 28}
	if _, err := ArgvMemoryLayout(bare, argvTestStrategy(), []string{"--tensor-split", "1,0,0"}, 3); err == nil {
		t.Fatal("a model without per-layer sizes gave a layout")
	}
	if _, err := ArgvMemoryLayout(argvTestModel(), argvTestStrategy(), []string{"--tensor-split", "1,1,0", "--split-mode", "row"}, 3); err == nil {
		t.Fatal("-sm row gave a layout")
	}
	if _, err := ArgvMemoryLayout(argvTestModel(), argvTestStrategy(), []string{"-ot", "exps=CPU"}, 3); err == nil {
		t.Fatal("an argv without --tensor-split gave a layout")
	}
	if _, err := ArgvMemoryLayout(argvTestModel(), argvTestStrategy(), []string{"--tensor-split", "1,0,0", "-ot", "blk\\.0\\.ffn_up_exps=RPC[x]"}, 3); err == nil {
		t.Fatal("an unknown buffer type gave a layout")
	}
}
