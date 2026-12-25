//go:build linux

package main

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/raketenkater/ggrun/pkg/backends"
	"github.com/raketenkater/ggrun/pkg/placement"
)

// amdPlanMoELarge is about 210 GiB of weights, more than six cards hold, with
// small layers beside their experts and heavier experts at the end. Every sixth
// layer keeps the whole context, the others a window of it.
func amdPlanMoELarge() *placement.ModelProfile {
	const layers, rest, embedding = 48, 90 << 20, 730 << 20
	m := &placement.ModelProfile{
		Path: "synthetic/moe-large.gguf", Basename: "moe-large", ModelArch: "qwen3moe", QuantType: "Q4_K_M", IsMoE: true,
		NumLayers: layers, NumParams: 350e9, NumExperts: 256, ExpertUsedCount: 8, ContextSize: 1048576, CTXTrain: 1048576,
		HiddenSize: 4096, EmbeddingLength: 4096, FeedForwardLength: 8192, ExpertFF: 2048,
		HeadCount: 64, HeadCountKV: 8, KeyLength: 128, ValueLength: 128, VocabSize: 200000, SlidingWindow: 1024,
		NonExpertBytes: layers*rest + 2*embedding, TokenEmbdBytes: embedding, OutputBytes: embedding,
		ExpertLayerBytes: amdPlanRuns(40, 4160<<20, 8, 5400<<20), NonExpertLayerBytes: amdPlanRuns(layers, rest),
	}
	m.RoutedExpertLayerBytes = m.ExpertLayerBytes
	for il, b := range m.ExpertLayerBytes {
		m.ExpertBytes += b
		windowed := 1
		if il%6 == 5 {
			windowed = 0
		}
		m.SWAPattern = append(m.SWAPattern, windowed)
	}
	m.SizeBytes = m.ExpertBytes + m.NonExpertBytes
	m.TotalSizeMB = int(m.SizeBytes >> 20)
	return m
}

// moeLargeOracle prices an argv of that model as a memory tool would: whole
// layers by the split, the experts of the first --n-cpu-moe layers on the host,
// KV and work memory by context and ubatch. The first card's work memory also
// holds the experts of one layer, which it copies in; the last card's is never
// below the output of a whole batch. EXTRA is Python over i, the card's place
// in the split: MiB of weights the plan does not know of.
const moeLargeOracle = `
import sys
a = sys.argv[1:]
open(LOG, "a").write(" ".join(a) + "\n")
def val(name, short=""):
    return next((a[i + 1] for i in range(len(a) - 1) if a[i] in (name, short)), "")
ctx, ub, host = int(val("--ctx-size", "-c")), int(val("--ubatch-size", "-ub")), int(val("--n-cpu-moe") or 0)
cards, split = val("--device").split(","), [float(v) for v in val("--tensor-split").split(",")]
edges = [sum(split[:i + 1]) / sum(split) for i in range(len(split))]
owner = [next(i for i, e in enumerate(edges) if slot / 49 < e) for slot in range(49)]
for i, card in enumerate(cards):
    mine = [il for il in range(48) if owner[il] == i]
    model = sum(90 + (0 if il < host else 4160 if il < 40 else 5400) for il in mine) + (730 if owner[48] == i else 0) + (EXTRA)
    kv = sum(2176 * (ctx if il % 6 == 5 else 1024 + ub) for il in mine) >> 20
    work = 6 * ctx * ub // 2**20 + (800 + 40 * i) * ub // 2048
    if i == 0 and host > 0:
        work += 4160 - 500 * ub // 2048
    if owner[48] == i:
        work = max(work, 3200 * ub // 2048)
    print(card, model, kv, work)
print("Host", 730 + sum(4160 if il < 40 else 5400 for il in range(host)), 0, 6 * ctx * ub // 2**20 + 100 * ub // 2048)
`

// moeLargeDryRun is a dry run of the large model on the six cards. asked are the
// argvs the memory tool was given.
func moeLargeDryRun(t *testing.T, model *placement.ModelProfile, extra string, args ...string) (plan *launchPlan, asked []string, said string) {
	t.Helper()
	if _, err := exec.LookPath("python3"); err != nil {
		t.Skip("python3 runs the memory tool")
	}
	const amd = "amd:0,amd:1,amd:2,amd:3,amd:4,amd:5"
	req, in, started := oneLaunchInputs(t, oneLaunchAMD6, model, 0, append([]string{model.Path, "--gpus", amd}, args...))
	dir := filepath.Dir(started)
	log := filepath.Join(dir, "asked")
	oracle := strings.NewReplacer("LOG", fmt.Sprintf("%q", log), "EXTRA", extra).Replace(moeLargeOracle)
	for name, text := range map[string]string{
		"oracle.py":            oracle,
		backends.FitParamsTool: "#!/bin/sh\nexec python3 '" + filepath.Join(dir, "oracle.py") + "' \"$@\"\n\x00" + model.ModelArch + "\x00\n",
	} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(text), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	in.Note = func(n planNote) { said += n.Text }
	plan, lines, refusal, planErr := planDryRun(req, in)
	if planErr != nil || refusal != nil || plan.Refusal != nil {
		t.Fatalf("refusal %+v, error %+v, plan %+v", refusal, planErr, plan)
	}
	t.Cleanup(plan.discardScratch)
	return plan, loadedArgvs(t, log), said + strings.Join(lines, "\n")
}

// A model the cards cannot hold with the context floor: the plan keeps all
// layers and the KV on the cards, best link first, and only the experts of the
// first layers in RAM. The first plan prices its buffers several times too high;
// the memory check measures them and the plan moves to the largest step.
func TestDryRunKeepsExpertsInRAM(t *testing.T) {
	launchOrderTestEnv(t)
	oneLaunchFakeSMI(t)
	for _, c := range []struct {
		name  string
		args  []string
		extra string
		want  map[string]string // besides the devices, no override and -b 2048
		asked int               // runs of the memory tool
	}{
		// The first plan, two other steps, the final plan.
		{"auto", nil, "0", map[string]string{"--ctx-size": "204800", "-ub": "2048", "--n-cpu-moe": "16"}, 4},
		// 11 layers fit by the driver's reading of the free memory, not by the
		// lower one of the backend's device list: refused once.
		{"typed context", []string{"--ctx-size", "65536"}, "0", map[string]string{"--ctx-size": "65536", "-ub": "2048", "--n-cpu-moe": "12"}, 5},
		{"typed ubatch", []string{"-ub", "512"}, "0", map[string]string{"--ctx-size": "204800", "-ub": "512", "--n-cpu-moe": "11"}, 2},
		// One card needs more than planned: one more layer in RAM, no less context.
		{"refused", nil, "1000 if i == 0 else 0", map[string]string{"--ctx-size": "204800", "-ub": "2048", "--n-cpu-moe": "17"}, 5},
	} {
		launchOrderRunCase(t, launchOrderCase{goldenPlanCase: goldenPlanCase{name: "amd/moe-large/" + c.name}}, func(t *testing.T) {
			plan, asked, said := moeLargeDryRun(t, amdPlanMoELarge(), c.extra, c.args...)
			argv := plan.ServerArgv
			c.want["--device"], c.want["-b"], c.want["-ot"] = "ROCm4,ROCm0,ROCm1,ROCm2,ROCm3,ROCm5", "2048", ""
			for flag, want := range c.want {
				if got := argValue(argv, flag); got != want {
					t.Errorf("%s %q, want %q", flag, got, want)
				}
			}
			if slices.Contains(argv, "--no-kv-offload") || !slices.Contains(argv, "--no-mmap") {
				t.Error("the KV or the experts are not held in memory")
			}
			if len(asked) != c.asked {
				t.Errorf("the memory tool ran %d times, want %d", len(asked), c.asked)
			}
			t.Logf("asked:\n%s\n%s\nargv: %s", strings.Join(asked, "\n"), said, strings.Join(argv, " "))
		})
	}
}
