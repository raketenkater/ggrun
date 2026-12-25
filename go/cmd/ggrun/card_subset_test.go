package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/raketenkater/ggrun/pkg/config"
	"github.com/raketenkater/ggrun/pkg/detect"
	"github.com/raketenkater/ggrun/pkg/placement"
)

// amdPlanSubsetCases are the AMD golden plans with the card-subset planner on.
func amdPlanSubsetCases() []amdPlanCase {
	subset := func(name string, cards int, c amdPlanCase) amdPlanCase {
		c.name, c.cards = name, cards
		if c.model == nil {
			c.model, c.local = amdPlanMoENgram, true
		}
		return c
	}
	typed := []string{"--ctx-size", "204800"}
	return []amdPlanCase{
		subset("subset/amd6/moe-ngram/auto", 6, amdPlanCase{}),
		subset("subset/amd6/moe-ngram/ctx-204800", 6, amdPlanCase{args: typed}),
		subset("subset/amd3/moe-ngram/auto", 3, amdPlanCase{}),
		subset("subset/amd3/moe-ngram/ctx-204800", 3, amdPlanCase{args: typed}),
		subset("subset/amd2/moe-ngram/auto", 2, amdPlanCase{}),
		subset("subset/amd2/moe-ngram/ctx-204800", 2, amdPlanCase{args: typed}),
		subset("subset/amd6/moe-ngram/other-links", 6, amdPlanCase{links: []int{1, 4, 16, 8, 4, 16}}),
		subset("subset/amd6/moe-ngram/layer-4", 6, amdPlanCase{layout: "layer:4"}),
		// The faster of two saved results wins over the rule's three cards.
		subset("subset/amd6/moe-ngram/results", 6, amdPlanCase{results: []placement.LayoutResult{
			amdPlanLayoutResult("layer", []int{16, 8, 8}, []float64{17.5, 16, 15.5}, 400, 20),
			amdPlanLayoutResult("layer", []int{16, 8, 8, 4}, []float64{12.5, 12, 12, 12.5}, 400, 25),
		}}),
		// The fastest no longer fits, a faster mode cannot be planned.
		subset("subset/amd6/moe-ngram/results-unfit", 6, amdPlanCase{results: []placement.LayoutResult{
			amdPlanLayoutResult("layer", []int{16, 8}, []float64{24.5, 24.5}, 400, 30),
			amdPlanLayoutResult("tensor", []int{16, 8, 8}, []float64{1, 1, 1}, 400, 40),
		}}),
		// Measured on cards with other links, and by another engine build.
		subset("subset/amd6/moe-ngram/results-foreign", 6, amdPlanCase{results: []placement.LayoutResult{
			amdPlanLayoutResult("layer", []int{16, 16, 8, 8}, []float64{12.5, 12, 12, 12.5}, 400, 25),
			func() placement.LayoutResult {
				r := amdPlanLayoutResult("layer", []int{16, 8, 8, 4}, []float64{12.5, 12, 12, 12.5}, 400, 25)
				r.Engine = "another-build"
				return r
			}(),
		}}),
		subset("subset/amd6/moe-ngram/no-contract", 6, amdPlanCase{model: amdPlanMoENgram}),
		subset("subset/amd6/moe-lookup/auto", 6, amdPlanCase{model: amdPlanMoELookup}),
		subset("subset/amd6/moe-lookup/lazy-loader", 6, amdPlanCase{model: amdPlanMoELookup, lazy: true}),
		subset("subset/amd6/dense-27b/auto", 6, amdPlanCase{model: amdPlanDense27B}),
		subset("subset/amd1/moe-small/auto", 1, amdPlanCase{model: amdPlanMoESmall}),
		subset("subset/amd1/moe-small/ctx-262144", 1, amdPlanCase{model: amdPlanMoESmall, args: []string{"--ctx-size", "262144"}}),
		subset("subset/amd6/moe-small/auto", 6, amdPlanCase{model: amdPlanMoESmall}),
	}
}

// amdPlanLayoutResult is a saved result of the n-gram model on the golden
// host's kind of cards, named by their link widths in split order.
func amdPlanLayoutResult(mode string, widths []int, split []float64, promptTPS, decodeTPS float64) placement.LayoutResult {
	r := placement.LayoutResult{
		Model: placement.SpecTargetIdentity(amdPlanMoENgram()), Engine: "golden-mainline-build+" + loadModeTranslationVersion,
		SplitMode: mode, LayerSplit: split, KVType: "q8_0", BatchSize: 2048, UBatchSize: 512, Context: 204800, Workload: "chat",
		Date: "2026-01-02",
		Rows: []placement.LayoutRow{
			{Depth: 30000, PromptTPS: promptTPS, DecodeTPS: decodeTPS, Repeats: 3},
			{Depth: 100000, PromptTPS: promptTPS / 2, DecodeTPS: decodeTPS / 2, Repeats: 3},
		},
	}
	for _, width := range widths {
		r.Cards = append(r.Cards, placement.LayoutCard{Name: "AMD Instinct MI60 / MI50", TotalMB: amdPlanCardMB, LinkGen: 3, LinkWidth: width})
		r.PeakMB = append(r.PeakMB, 24000)
	}
	return r
}

func saveLayoutResult(t *testing.T, cacheDir string, result placement.LayoutResult) {
	t.Helper()
	record, err := json.Marshal(result)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := placement.AddLayoutResult(cacheDir, record); err != nil {
		t.Fatal(err)
	}
}

func TestCardSubsetSwitch(t *testing.T) {
	read := func(planner, layout string) (*cardSubsetState, error) {
		return cardSubsetFromEnv(func(key string) string {
			return map[string]string{"GGRUN_PLANNER": planner, "GGRUN_PLANNER_LAYOUT": layout}[key]
		})
	}
	if st, err := read("general", "nonsense"); st != nil || err != nil {
		t.Fatalf("off: %+v %v", st, err)
	}
	for _, on := range []string{"", " ", "subset"} {
		if st, err := read(on, "layer:3"); err != nil || st == nil || st.mode != "layer" || st.cards != 3 {
			t.Fatalf("%q, restricted: %+v %v", on, st, err)
		}
		if st, err := read(on, ""); err != nil || st == nil || st.mode != "" || st.cards != 0 {
			t.Fatalf("%q: %+v %v", on, st, err)
		}
	}
	for _, bad := range [][2]string{{"subsets", ""}, {"default", ""}, {"", "layer"}, {"subset", "layer:none"}} {
		if _, err := read(bad[0], bad[1]); err == nil || !strings.Contains(err.Error(), "GGRUN_PLANNER") {
			t.Errorf("%v: %v", bad, err)
		}
	}
	// A bad value stops the command before anything is planned.
	t.Setenv("GGRUN_PLANNER_LAYOUT", "layer:x")
	if _, err := parseLaunchArgs([]string{"m.gguf"}); err == nil || !strings.Contains(err.Error(), "GGRUN_PLANNER_LAYOUT") {
		t.Fatalf("parse: %v", err)
	}
}

// With the planner on, a request outside its class is planned byte for byte as
// with the planner off.
func TestCardSubsetPlansOnlyItsClass(t *testing.T) {
	launchOrderTestEnv(t)
	selectorsOn(t)
	goldenPlanStubLiveVRAM(t)
	for _, c := range []amdPlanCase{
		{name: "dense", model: amdPlanDense27B, cards: 6},
		{name: "-ts", args: []string{"-ts", "1,1,1,1,1,1"}},
		{name: "--tensor-split=", args: []string{"--tensor-split=1,1,1,1,1,1"}},
		{name: "-ot", args: []string{"-ot", "blk.0.ffn_up_exps=CPU"}},
		{name: "--split-mode", args: []string{"--split-mode", "layer"}},
		{name: "--device", args: []string{"--device", "ROCm0,ROCm1"}},
		{name: "--n-cpu-moe", args: []string{"--n-cpu-moe", "2"}},
		{name: "--cpu-moe", args: []string{"--cpu-moe"}},
		{name: "--kv cpu", args: []string{"--kv", "cpu"}},
		{name: "nvidia", model: amdPlanDense30B, args: []string{"--gpus", "0"}, cards: -1},
	} {
		t.Run(c.name, func(t *testing.T) {
			if c.model == nil {
				c.model, c.cards, c.local = amdPlanMoENgram, 6, true
			}
			c.cards = max(c.cards, 0)
			var plans [2]string
			for i, planner := range []string{"general", ""} {
				c.planner = planner
				record := amdPlanDryRun(t, c)
				if record.Plan == nil {
					t.Fatalf("no plan: %s", record.Error)
				}
				record.Layout = "" // the reason line is the only difference
				data, err := json.Marshal(record)
				if err != nil {
					t.Fatal(err)
				}
				plans[i] = string(data)
			}
			if plans[0] != plans[1] {
				t.Fatalf("off: %s\non:  %s", plans[0], plans[1])
			}
		})
	}
}

func TestLayoutResultCommand(t *testing.T) {
	dir := t.TempDir()
	record, err := json.Marshal(amdPlanLayoutResult("layer", []int{16, 8}, []float64{24.5, 24.5}, 400, 25))
	if err != nil {
		t.Fatal(err)
	}
	file := filepath.Join(dir, "record.json")
	if err := os.WriteFile(file, record, 0o600); err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	if err := runLayoutResult(dir, []string{"add", file}, nil, &out); err != nil {
		t.Fatal(err)
	}
	tensor := bytes.Replace(record, []byte(`"split_mode":"layer"`), []byte(`"split_mode":"tensor"`), 1)
	if err := runLayoutResult(dir, []string{"add"}, bytes.NewReader(tensor), &out); err != nil {
		t.Fatal(err)
	}
	out.Reset()
	if err := runLayoutResult(dir, []string{"list"}, nil, &out); err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSpace(out.String()), "\n")
	if len(lines) != 2 || !strings.Contains(lines[0], "layer:2") || !strings.Contains(lines[0], "75 s") ||
		!strings.Contains(lines[1], "tensor:2") || !strings.HasSuffix(lines[1], "(not usable yet)") {
		t.Fatalf("list:\n%s", out.String())
	}
	for _, args := range [][]string{nil, {"remove"}, {"list", "x"}, {"add", "a", "b"}, {"add", filepath.Join(dir, "absent.json")}} {
		if err := runLayoutResult(dir, args, strings.NewReader("{}"), &out); err == nil {
			t.Errorf("%v accepted", args)
		}
	}
}

// A crash log's scope drops the --device list the planner wrote, not one the
// user typed.
func TestCardSubsetScopeKeepsTypedDevices(t *testing.T) {
	args, st := []string{"--device", "CUDA0", "--tensor-split", "1"}, &cardSubsetState{}
	if got := st.withoutPlannedDevices(&launchRequest{ExtraArgs: args}, args); !slices.Equal(got, args) {
		t.Errorf("typed: %q", got)
	}
	if got := st.withoutPlannedDevices(&launchRequest{}, args); !slices.Equal(got, args[2:]) {
		t.Errorf("planned: %q", got)
	}
}

// subsetLaunch is a launch of a six-digit-context MoE on five AMD cards with a
// fake memory tool and a fake server.
type subsetLaunch struct {
	req   *launchRequest
	cfg   *config.Config
	model *placement.ModelProfile
	be    *backendInfo
	caps  *detect.Capabilities
	fits  string // log of the memory tool's argvs
	loads string // log of the server's argvs
}

// newSubsetLaunch builds the fixture. overMB is a Python expression over n (the
// number of cards, 0 without --device) and ctx: what the last card of an argv
// is short of. crash is one that makes the load run out of memory there.
// It then prints crashLog, or without one the sized failure on the last card;
// a server that came up does so, and dies, when /crash is asked for.
func newSubsetLaunch(t *testing.T, ctxFlag, overMB, crash string, crashLog ...string) *subsetLaunch {
	t.Helper()
	if _, err := exec.LookPath("python3"); err != nil {
		t.Skip("python3 runs the fake backend")
	}
	var displays []detect.PCIDisplay
	listing := "Available devices:\n"
	sysfs := map[string][3]string{}
	l := &subsetLaunch{cfg: &config.Config{CacheDir: t.TempDir()}}
	l.caps = &detect.Capabilities{RAM: detect.RAMInfo{TotalMB: 131072, FreeMB: 120000}, CPU: detect.CPUInfo{Cores: 16}}
	selection := &vendorSelection{Dialect: "rocm"}
	for i, width := range []int{8, 8, 4, 4, 16} {
		d := vendorDevice{Row: fmt.Sprintf("ROCm%d", i), Host: i, Name: "AMD Test Card", TotalMB: amdPlanCardMB,
			Display: detect.PCIDisplay{Address: mi50Address(i), Vendor: "amd", Driver: "amdgpu", VRAMTotalMB: amdPlanCardMB, LinkGen: 3, LinkWidth: width}}
		displays = append(displays, d.Display)
		listing += fmt.Sprintf("  %s: %s (%d MiB, %d MiB free)\n", d.Row, d.Name, amdPlanCardMB, amdPlanCardMB)
		sysfs[d.Display.Address] = [3]string{mib(amdPlanCardMB), "0", "active"}
		l.caps.GPUs = append(l.caps.GPUs, vendorDeviceGPU(d))
		selection.Devices = append(selection.Devices, d)
	}
	gatedHostFixture(t, displays, true)
	fakeAMDGPUSysfsCards(t, sysfs)
	fakeAdmissionListing(t, listing, nil)

	dir, bin := t.TempDir(), t.TempDir()
	l.fits, l.loads = filepath.Join(dir, "fits"), filepath.Join(dir, "loads")
	write := func(path, content string) {
		t.Helper()
		if err := os.WriteFile(path, []byte(content), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	write(filepath.Join(bin, "nvidia-smi"), "#!/bin/sh\nexit 1\n")
	t.Setenv("PATH", bin+string(os.PathListSeparator)+os.Getenv("PATH"))
	crashText := `"ggml_backend_cuda_buffer_type_alloc_buffer: allocating 1500.00 MiB on device %s: cudaMalloc failed: out of memory" % cards[-1][4:]`
	if len(crashLog) > 0 {
		crashText = strconv.Quote(strings.Join(crashLog, "\n"))
	}
	common := `#!/usr/bin/env python3
import sys
a = sys.argv
def val(*names):
    return next((a[i + 1] for i in range(len(a) - 1) if a[i] in names), "")
used = val("--device").split(",") if val("--device") else []
cards = used or ["ROCm%d" % i for i in range(5)]
n, ctx = len(used), int(val("--ctx-size", "-c") or 0)
`
	write(filepath.Join(dir, "llama-fit-params"), common+`
open("`+l.fits+`", "a").write(" ".join(a[1:]) + "\n")
over = int(`+overMB+`)
for c in cards:
    print(c, 20000, 1000, 11000 + over if over > 0 and c == cards[-1] else 900)
print("Host", 600, 0, 100)
`)
	write(filepath.Join(dir, "llama-server"), common+`
import http.server, os
if val("--list-devices") or "--list-devices" in a:
    sys.exit(0)
open("`+l.loads+`", "a").write(" ".join(a[1:]) + "\n")
address = {`+func() string {
		var pairs []string
		for _, d := range selection.Devices {
			pairs = append(pairs, fmt.Sprintf("%q: %q", d.Row, d.Display.Address))
		}
		return strings.Join(pairs, ", ")
	}()+`}
for c in cards:
    print("llama_prepare_model_devices: using device %s (AMD Test Card) (%s) - 32000 MiB free" % (c, address[c]), file=sys.stderr)
if `+crash+`:
    print(`+crashText+`, file=sys.stderr)
    sys.exit(1)
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/crash":
            print(`+crashText+`, file=sys.stderr, flush=True)
            os._exit(134)
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"status":"ok"}')
    def log_message(self, *a):
        pass
s = http.server.HTTPServer(("127.0.0.1", int(val("--port"))), H)
print("main: model loaded", file=sys.stderr, flush=True)
s.serve_forever()
`)
	// The n-gram model without its table: an ordinary MoE.
	l.model = amdPlanMoENgram()
	l.model.Path = filepath.Join(dir, "moe.gguf")
	l.model.ModelArch = "" // the fake tool's file names no architectures
	l.model.SizeBytes -= amdPlanNgramTableBytes
	l.model.TotalSizeMB = int(l.model.SizeBytes >> 20)
	l.model.SparseLookupBytes, l.model.SparseLookupKind, l.model.SparseLookupEmbedFallback, l.model.SparseLookupRanges = 0, "", false, nil

	port, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer port.Close()
	l.req = &launchRequest{SpecMode: "off", CtxFlag: ctxFlag, Parallel: 1, RAMLimitPercent: 95, Host: "127.0.0.1",
		Port: port.Addr().(*net.TCPAddr).Port, vendorSelection: selection, cardSubset: &cardSubsetState{}}
	l.be = &backendInfo{Path: filepath.Join(dir, "llama-server"), Tag: "llama", Dialect: "rocm", Identity: "engine-a"}
	return l
}

func (l *subsetLaunch) plan(t *testing.T) (*placement.Strategy, []string) {
	t.Helper()
	strategy, err := placement.Compute(l.caps, l.model, placementOptionsFromRequest(l.req, l.model, l.be, l.cfg.CacheDir))
	if err != nil {
		t.Fatal(err)
	}
	return strategy, buildLaunchServerArgs(l.req, l.cfg, l.be, l.caps, l.model, strategy)
}

// layouts are the logged argvs as "devices@context", with "/ubatch+layers" for
// a card plan with experts in RAM.
func layouts(t *testing.T, path string) []string {
	t.Helper()
	var out []string
	for _, line := range loadedArgvs(t, path) {
		args := strings.Fields(line)
		devices := "all"
		if i := slices.Index(args, "--device"); i >= 0 {
			devices = args[i+1]
		}
		layout := devices + "@" + strconv.Itoa(argIntValue(args, "--ctx-size", "-c"))
		if n := argIntValue(args, "--n-cpu-moe"); n > 0 && devices != "all" {
			layout += fmt.Sprintf("/%d+%d", argIntValue(args, "-ub"), n)
		}
		out = append(out, layout)
	}
	return out
}

// The plan saved by a launch restricted with GGRUN_PLANNER_LAYOUT is that
// restriction's alone; without one the key is the general planner's.
func TestCardSubsetRestrictionHasItsOwnVerifiedKey(t *testing.T) {
	key := func(cs *placement.CardSubsetOptions) string {
		return verifiedScopeKeyString(&placement.ModelProfile{Basename: "synthetic"}, &backendInfo{Identity: "build", Dialect: "rocm"},
			&detect.Capabilities{}, placement.Options{CardSubset: cs}, "")
	}
	restricted := key(&placement.CardSubsetOptions{Mode: "layer", Cards: 3})
	if free := key(nil); free != key(&placement.CardSubsetOptions{}) || free == restricted || restricted == key(&placement.CardSubsetOptions{Mode: "layer", Cards: 4}) {
		t.Fatalf("keys %q and %q", free, restricted)
	}
}

// The memory tool's rows of a card subset are read by device name: a shortage
// on ROCm4, the third device of the argv, is card 4's.
func TestCardSubsetPreflightMapsTheDeviceList(t *testing.T) {
	l := newSubsetLaunch(t, "204800", "3000 if used[-1:] == [\"ROCm4\"] else 0", "False")
	strategy, args := l.plan(t)
	if !slices.Equal(strategy.Devices, []int{0, 1, 4}) || !slices.Contains(args, "ROCm0,ROCm1,ROCm4") {
		t.Fatalf("devices %v argv %v", strategy.Devices, args)
	}
	out := preflightPlacement(l.req, l.be, &configForPreflight{CacheDir: l.cfg.CacheDir}, l.caps, l.model, strategy, args)
	if out.Err != nil || !out.DoesNotFit || out.Device != 4 || out.DeficitMB <= 0 {
		t.Fatalf("outcome %+v", out)
	}
	// Without a shortage the three rows admit the plan; no other card is read.
	l = newSubsetLaunch(t, "204800", "0", "False")
	strategy, args = l.plan(t)
	out = preflightPlacement(l.req, l.be, &configForPreflight{CacheDir: l.cfg.CacheDir}, l.caps, l.model, strategy, args)
	var names []string
	for _, d := range out.Evidence.Devices {
		names = append(names, d.Name)
	}
	if out.Err != nil || out.DoesNotFit || !reflect.DeepEqual(names, []string{"ROCm0", "ROCm1", "ROCm4", "Host"}) {
		t.Fatalf("outcome %+v devices %v", out, names)
	}
}

// The backend can refuse the typed cache type inside the launch loop. When the
// plan with the next type no longer fits on the cards, the general planner takes
// over for good: a later shortage must not bring a card subset back.
func TestCardSubsetHandsOverInsideTheLoop(t *testing.T) {
	l := newSubsetLaunch(t, "", "90000 if n and val('--cache-type-k') == 'q8_0' else 3000 if n == 0 and ctx > 204800 else 0", "False")
	edit := func(name string, pairs ...string) {
		t.Helper()
		path := filepath.Join(filepath.Dir(l.be.Path), name)
		text, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(strings.NewReplacer(append(pairs, "range(5)", "range(3)")...).Replace(string(text))), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	edit("llama-fit-params", "20000, 1000,", "100, 100,", "\nover = ", `
if val("--cache-type-k") != "q8_0":
    print("deepseek4 k-cache supports only F16, BF16, and Q8_0, requested q4_0", file=sys.stderr)
over = `)
	edit("llama-server", "\nif val(\"--list-devices\")", `
if "--version" in a:
    print("version: 9000 (abcdef0)")
    sys.exit(0)
if val("--list-devices")`)
	l.be.Help = "usage: llama-server\n--version  show version\n--help  show help\n"
	// Two cards hold the model with a q4_0 cache but not with q8_0; the third is nearly full.
	path := l.model.Path
	l.model = amdPlanMoESmall()
	l.model.Path, l.model.ModelArch, l.model.HeadCountKV = path, "", 8
	for i := range l.model.ExpertLayerBytes {
		l.model.ExpertLayerBytes[i], l.model.RoutedExpertLayerBytes[i] = 700<<20, 700<<20
	}
	l.model.ExpertBytes = int64(len(l.model.ExpertLayerBytes)) * 700 << 20
	l.model.SizeBytes = l.model.ExpertBytes + l.model.NonExpertBytes
	l.model.TotalSizeMB = int(l.model.SizeBytes >> 20)
	l.caps.GPUs, l.req.vendorSelection.Devices = l.caps.GPUs[:3], l.req.vendorSelection.Devices[:3]
	l.caps.RAM.FreeMB = 1500 // no room for experts
	listing := "Available devices:\n"
	for i, used := range []int{3250, 3250, 26000} {
		l.caps.GPUs[i].VRAMUsedMB = used
		listing += fmt.Sprintf("  ROCm%d: AMD Test Card (%d MiB, %d MiB free)\n", i, amdPlanCardMB, amdPlanCardMB-used)
	}
	fakeAdmissionListing(t, listing, nil)
	l.req.KVQuality = "q4_0"

	strategy, args := l.plan(t)
	if !usesCardSubset(strategy) {
		t.Fatalf("not a card subset: %v", args)
	}
	p, served, args, err := startLaunchWithCUDAOOMRecoveryState(l.req, l.cfg, l.model, strategy, l.be, l.caps, args, 30*time.Second, newLaunchMemoryRecovery())
	defer func() { _ = p.Stop() }()
	asked := layouts(t, l.fits)
	general := slices.IndexFunc(asked, func(s string) bool { return strings.HasPrefix(s, "all@") })
	if err != nil || general < 1 || len(asked) < general+2 {
		t.Fatalf("the case is not set up: %v, asked %v", err, asked)
	}
	for _, s := range asked[general:] {
		if !strings.HasPrefix(s, "all@") {
			t.Fatalf("a card subset came back: asked %v", asked)
		}
	}
	if usesCardSubset(served) || slices.Contains(args, "--device") {
		t.Fatalf("serves %q", args)
	}
}

// The launch loop walks the recovery order: less context on the same cards, a
// larger set, experts in RAM, the general planner. Only the plan that passed is
// loaded, and no refused argv is asked again.
func TestCardSubsetLaunchRecoversInOrder(t *testing.T) {
	// Cards in split order, best link first, when experts stay in RAM.
	const inRAM = "ROCm4,ROCm0,ROCm1,ROCm2,ROCm3"
	for _, c := range []struct {
		name, ctx, overMB, crash string
		devices                  string // of the plan that serves
		context                  func(int) bool
		loads                    int
	}{
		{name: "fits", overMB: "0", crash: "False", devices: "ROCm0,ROCm1,ROCm4", context: func(c int) bool { return c == 262144 }, loads: 1},
		{name: "less context on the same cards", overMB: "(ctx - 230000) / 20 if n == 3 else 0", crash: "False",
			devices: "ROCm0,ROCm1,ROCm4", context: func(c int) bool { return c >= 204800 && c <= 230000 }, loads: 1},
		{name: "a larger set", overMB: "3000 if n == 3 else 0", crash: "False",
			devices: "ROCm0,ROCm1,ROCm2,ROCm4", context: func(c int) bool { return c >= 204800 }, loads: 1},
		{name: "typed context", ctx: "204800", overMB: "3000 if n == 3 else 0", crash: "False",
			devices: "ROCm0,ROCm1,ROCm2,ROCm4", context: func(c int) bool { return c == 204800 }, loads: 1},
		{name: "experts in RAM", overMB: "3000 if n and not val('--n-cpu-moe') else 0", crash: "False",
			devices: inRAM, context: func(c int) bool { return c == 204800 }, loads: 1},
		{name: "the general planner", ctx: "204800", overMB: "3000 if n else 0", crash: "False",
			devices: "all", context: func(c int) bool { return c == 204800 }, loads: 1},
		{name: "every card set at every context", overMB: "3000 if n else 0", crash: "False",
			devices: "all", context: func(c int) bool { return c >= 204800 }, loads: 1},
		{name: "out of memory at the start", ctx: "204800", overMB: "0", crash: "n == 3",
			devices: "ROCm0,ROCm1,ROCm2,ROCm4", context: func(c int) bool { return c == 204800 }, loads: 2},
	} {
		t.Run(c.name, func(t *testing.T) {
			l := newSubsetLaunch(t, c.ctx, c.overMB, c.crash)
			strategy, args := l.plan(t)
			p, served, servedArgs, err := startLaunchWithCUDAOOMRecoveryState(l.req, l.cfg, l.model, strategy, l.be, l.caps, args, 30*time.Second, newLaunchMemoryRecovery())
			if p != nil {
				defer p.Stop()
			}
			if err != nil {
				t.Fatalf("%v\nasked %v", err, layouts(t, l.fits))
			}
			loads, asked := layouts(t, l.loads), layouts(t, l.fits)
			t.Logf("asked %v, loaded %v", asked, loads)
			want := c.devices + "@" + strconv.Itoa(served.ContextSize)
			if c.devices == inRAM {
				want += fmt.Sprintf("/%d+%d", served.UBatchSize, served.NCPUMoE)
			}
			if len(loads) != c.loads || loads[len(loads)-1] != want || !c.context(served.ContextSize) {
				t.Fatalf("loaded %v, want %s last; asked %v", loads, want, asked)
			}
			if (len(served.Devices) > 0) != slices.Contains(servedArgs, "--device") || l.req.cardSubset.off != (c.devices == "all") {
				t.Fatalf("devices %v, argv %v, planner off %v", served.Devices, servedArgs, l.req.cardSubset.off)
			}
			// Two layouts can differ in the split alone.
			argvs := loadedArgvs(t, l.fits)
			slices.Sort(argvs)
			if len(slices.Compact(slices.Clone(argvs))) != len(argvs) {
				t.Fatalf("a layout was asked twice: %v", argvs)
			}
		})
	}
}

// What a launch files under a plan's evidence tag is what the planner reads.
func TestCardSubsetEvidenceTagMatchesThePlanner(t *testing.T) {
	l := newSubsetLaunch(t, "204800", "0", "False")
	before, _ := l.plan(t)
	tag := scopedProbeBackendTagForStrategy(l.req, l.model, l.be, before)
	if plain := scopedProbeBackendTagForStrategy(l.req, l.model, l.be, &placement.Strategy{}); tag == plain {
		t.Fatalf("a card-subset plan shares the tag %q", tag)
	}
	if err := placement.RecordMeasuredComputeBuffers(l.cfg.CacheDir, l.model, before.ContextSize, before.UBatchSize, before.KVQuality, before.KVPlacement,
		tag, l.caps.GPUs, before.Parallel, map[int]int{4: 16000}); err != nil {
		t.Fatal(err)
	}
	after, _ := l.plan(t)
	if after.TensorSplit[4] >= before.TensorSplit[4] {
		t.Fatalf("16000 MiB measured on card 4 left the split at %v (before %v)", after.TensorSplit, before.TensorSplit)
	}
}

// A saved layout whose --device order is not the cards' own: the memory error
// names ROCm4, which is first in the list, and only that card loses layers.
func TestCardSubsetOutOfMemoryOnARotatedLayout(t *testing.T) {
	for _, c := range hipOOMLogs {
		t.Run(c.name, func(t *testing.T) {
			l := newSubsetLaunch(t, "", "0", "ctx == 262144", c.lines...)
			result := amdPlanLayoutResult("layer", []int{16, 8, 8, 4}, []float64{12.5, 12, 12, 12.5}, 400, 25)
			result.Model, result.Engine = placement.SpecTargetIdentity(l.model), l.be.Identity
			for i := range result.Cards {
				result.Cards[i].Name = "AMD Test Card"
			}
			saveLayoutResult(t, l.cfg.CacheDir, result)
			first, args := l.plan(t)
			if !slices.Equal(first.Devices, []int{4, 0, 1, 2}) || first.ContextSize != 262144 {
				t.Fatalf("devices %v at %d: %s", first.Devices, first.ContextSize, first.LayoutNote)
			}
			p, served, _, err := startLaunchWithCUDAOOMRecoveryState(l.req, l.cfg, l.model, first, l.be, l.caps, args, 30*time.Second, newLaunchMemoryRecovery())
			if p != nil {
				defer p.Stop()
			}
			if err != nil {
				t.Fatal(err)
			}
			refused := l.req.cardSubset.refused
			if len(refused) != 1 || refused[0].ShortMB[4] <= 0 || !slices.Equal(served.Devices, first.Devices) || served.ContextSize >= first.ContextSize {
				t.Fatalf("refused %+v, served %v at %d", refused, served.Devices, served.ContextSize)
			}
			if served.TensorSplit[4] >= first.TensorSplit[4] {
				t.Fatalf("card 4 keeps its layers: split %v after %v", served.TensorSplit, first.TensorSplit)
			}
		})
	}
}

// A launch that ends out of memory on a card-subset plan says what to change.
func TestCardSubsetGivesAdviceWhenEveryLoadFails(t *testing.T) {
	l := newSubsetLaunch(t, "", "0", "True")
	strategy, args := l.plan(t)
	_, last, _, err := startLaunchWithCUDAOOMRecoveryState(l.req, l.cfg, l.model, strategy, l.be, l.caps, args, 30*time.Second, newLaunchMemoryRecovery())
	if err == nil {
		t.Fatal("the launch succeeded")
	}
	lines := strings.Split(err.Error(), "\n")
	want := fmt.Sprintf("[planner] the last layout was layer:3 at %d tokens; try a smaller --ctx-size, GGRUN_PLANNER_LAYOUT=layer:4, or GGRUN_PLANNER=general for the general planner", last.ContextSize)
	if lines[len(lines)-1] != want {
		t.Fatalf("last line %q, want %q", lines[len(lines)-1], want)
	}
	if loads := layouts(t, l.loads); len(loads) != 3 || len(slices.Compact(loads)) != 3 {
		t.Fatalf("loads %v", loads)
	}
	all := &placement.Strategy{SplitMode: "layer", Devices: []int{0, 1}, TensorSplit: []float64{1, 1}}
	if advice := cardSubsetAdvice(all); strings.Contains(advice, "layer:3") || !strings.Contains(advice, "GGRUN_PLANNER=general") {
		t.Fatalf("advice with no free card: %q", advice)
	}
	if advice := cardSubsetAdvice(&placement.Strategy{TensorSplit: []float64{1, 1}}); advice != "" {
		t.Fatalf("advice for another plan: %q", advice)
	}
}

// An argv this launch refused before is never handed out again, also when the
// planner proposes it for another reason; when nothing else is left the
// recovery ends.
func TestCardSubsetNeverRepeatsARefusedArgv(t *testing.T) {
	l := newSubsetLaunch(t, "", "0", "False")
	replan := func(failed *placement.Strategy, args []string, recovery *launchMemoryRecovery) (*placement.Strategy, []string, error) {
		return replanCardSubset(l.req, l.cfg, l.model, l.be, l.caps, failed, args, map[int]int{failed.Devices[0]: 700}, recovery)
	}
	first, firstArgs := l.plan(t)
	second, secondArgs, err := replan(first, firstArgs, newLaunchMemoryRecovery())
	if err != nil {
		t.Fatal(err)
	}
	l.req.cardSubset = &cardSubsetState{}
	recovery := newLaunchMemoryRecovery()
	recovery.reject(secondArgs)
	other, otherArgs, err := replan(first, firstArgs, recovery)
	if err != nil || recovery.isRejected(otherArgs) || formatCommand(otherArgs) == formatCommand(secondArgs) {
		t.Fatalf("%v: got %v at %d again, %v", err, other.Devices, other.ContextSize, second.Devices)
	}

	// The general planner's argv was refused too: the chain must end.
	l.req.cardSubset = nil
	_, defaultArgs := l.plan(t)
	l.req.cardSubset = &cardSubsetState{}
	recovery = newLaunchMemoryRecovery()
	recovery.reject(defaultArgs)
	strategy, args := first, firstArgs
	for range 40 {
		next, nextArgs, err := replan(strategy, args, recovery)
		if err != nil {
			if !strings.Contains(err.Error(), "every layout was refused in this launch") {
				t.Fatal(err)
			}
			// While serving, the general planner answers then.
			if next, _, err := replanServingOOM(l.req, l.cfg, l.model, l.be, l.caps, strategy, args, 0, 700, newLaunchMemoryRecovery()); err != nil || usesCardSubset(next) {
				t.Fatalf("%v: after %v with %d layers in RAM", err, strategy.Devices, strategy.NCPUMoE)
			}
			return
		}
		if recovery.isRejected(nextArgs) || !usesCardSubset(next) {
			t.Fatalf("handed out a refused argv: %v at %d", next.Devices, next.ContextSize)
		}
		strategy, args = next, nextArgs
	}
	t.Fatal("the recovery did not end")
}

// A launch without AMD cards says the same with the planner on: one that made a
// plan of its own there would repeat the placement lines.
func TestCardSubsetSaysNothingOnOtherCards(t *testing.T) {
	t.Cleanup(func() { ctxOffloadWarning = sync.Once{} })
	said := func(st *cardSubsetState) string {
		l := newSubsetLaunch(t, "262144", "0", "False")
		l.req.cardSubset = st
		l.caps.GPUs = l.caps.GPUs[:1]
		l.caps.GPUs[0].Driver = "nvidia"
		ctxOffloadWarning = sync.Once{}
		stop := captureStderrForPureEnv(t)
		opts := placementOptionsFromRequestCaps(l.req, l.model, l.be, l.cfg.CacheDir, l.caps)
		s, err := placement.Compute(l.caps, l.model, opts)
		out := stop()
		if err != nil || usesCardSubset(s) {
			t.Fatalf("devices %v, %v", s.Devices, err)
		}
		return out
	}
	off, on := said(nil), said(&cardSubsetState{})
	if !strings.Contains(off, "[placement]") {
		t.Fatalf("the case is not set up: %q", off)
	}
	if on != off {
		t.Fatalf("planner on:\n%s\noff:\n%s", on, off)
	}
}

// The warning about a typed context compares it with the general planner's fit,
// and only when that planner runs.
func TestCardSubsetContextWarning(t *testing.T) {
	warning := func(ctx string, cards int, st *cardSubsetState) (string, *placement.Strategy) {
		t.Helper()
		l := newSubsetLaunch(t, ctx, "0", "False")
		l.req.cardSubset = st
		l.caps.GPUs = l.caps.GPUs[:cards]
		for i := range l.caps.GPUs {
			l.caps.GPUs[i].VRAMUsedMB = 7000
		}
		ctxOffloadWarning = sync.Once{}
		stop := captureStderrForPureEnv(t)
		plan, err := placement.Compute(l.caps, l.model, placementOptionsFromRequestCaps(l.req, l.model, l.be, l.cfg.CacheDir, l.caps))
		out := stop()
		if err != nil {
			t.Fatal(err)
		}
		for _, line := range strings.Split(out, "\n") {
			if strings.Contains(line, "exceeds what fits in VRAM") {
				return line, plan
			}
		}
		return "", plan
	}
	t.Cleanup(func() { ctxOffloadWarning = sync.Once{} })

	// The planner's automatic plan holds less on three cards; the typed context
	// takes a fourth and stays on the cards.
	auto := newSubsetLaunch(t, "", "0", "False")
	for i := range auto.caps.GPUs {
		auto.caps.GPUs[i].VRAMUsedMB = 7000
	}
	if s, _ := auto.plan(t); len(s.Devices) != 3 || s.ContextSize >= 262144 {
		t.Fatalf("the automatic plan does not set the case up: %v at %d", s.Devices, s.ContextSize)
	}
	for _, ctx := range []string{"262144", "524288"} { // the second is above every automatic plan
		if line, plan := warning(ctx, 5, &cardSubsetState{}); line != "" || len(plan.Devices) < 4 {
			t.Fatalf("%s: devices %v, warning %q", ctx, plan.Devices, line)
		}
	}
	// No card set holds this one: the same warning as with the switch off.
	on, plan := warning("8388608", 5, &cardSubsetState{})
	off, _ := warning("8388608", 5, nil)
	if usesCardSubset(plan) || on == "" || on != off {
		t.Fatalf("devices %v\non:  %q\noff: %q", plan.Devices, on, off)
	}
}
