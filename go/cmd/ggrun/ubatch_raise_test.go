package main

import (
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"testing"

	"github.com/raketenkater/ggrun/pkg/detect"
	"github.com/raketenkater/ggrun/pkg/placement"
)

// fakeUBatchOracle answers the no-alloc oracle per -ub value.
func fakeUBatchOracle(t *testing.T, rows map[string]string) string {
	t.Helper()
	if runtime.GOOS == "windows" {
		t.Skip("shell oracle fixture")
	}
	script := "#!/bin/sh\nub=\nctx=\nprev=\nfor a in \"$@\"; do [ \"$prev\" = -ub ] && ub=$a; { [ \"$prev\" = -c ] || [ \"$prev\" = --ctx-size ]; } && ctx=$a; prev=$a; done\ncase $ub:$ctx in\n"
	for key, out := range rows {
		if !strings.Contains(key, ":") {
			key += ":*" // any context
		}
		script += key + ") printf '" + out + "' ;;\n"
	}
	script += "*) echo 'no such rung' >&2; exit 3 ;;\nesac\n"
	fit := filepath.Join(t.TempDir(), "llama-fit-params")
	if err := os.WriteFile(fit, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	return fit
}

func ubatchRaiseFixture(t *testing.T) (*detect.Capabilities, *placement.ModelProfile, *placement.Strategy, []string, []preflightDevice, *configForPreflight) {
	caps := &detect.Capabilities{GPUs: []detect.GPU{
		{Index: 0, VRAMTotalMB: 12000}, {Index: 1, VRAMTotalMB: 24000},
	}}
	model := &placement.ModelProfile{Path: filepath.Join(t.TempDir(), "m.gguf"), NumLayers: 48, IsMoE: true}
	s := &placement.Strategy{Type: placement.MoEOffload, ContextSize: 65536, BatchSize: 2048, UBatchSize: 64,
		Parallel: 1, KVQuality: "q8_0", KVPlacement: "gpu", NCPUMoE: 47}
	args := []string{"llama-server", "-m", model.Path, "-c", "65536", "-b", "2048", "-ub", "64"}
	current := []preflightDevice{{Name: "CUDA0", ModelMB: 4000, ContextMB: 2000, ComputeMB: 2100},
		{Name: "CUDA1", ModelMB: 10000, ContextMB: 5000, ComputeMB: 1800}}
	return caps, model, s, args, current, &configForPreflight{CacheDir: t.TempDir()}
}

func TestStagedPrefillUBatchRaisePicksLargestAdmittedRung(t *testing.T) {
	caps, model, s, args, current, cfg := ubatchRaiseFixture(t)
	fit := fakeUBatchOracle(t, map[string]string{
		// Does not fit: 4000+2000+7000 > 12000.
		"512": `CUDA0 4000 2000 7000\nCUDA1 10000 5100 2400\n`,
		"256": `CUDA0 4000 2000 2200\nCUDA1 10000 5020 2100\n`,
		"128": `CUDA0 4000 2000 2150\nCUDA1 10000 5000 1900\n`,
	})
	got, ctx := stagedPrefillUBatchRaise(fit, args, current, cfg, caps, model, s, "llama", []int{512, 256, 128}, false)
	if got != 256 || ctx != s.ContextSize {
		t.Fatalf("raised to %d, want the largest admitted rung 256", got)
	}
	// The measured rung becomes compute evidence for later planning; the
	// rejected one stays unknown rather than borrowing it.
	opts := placement.Options{CacheDir: cfg.CacheDir, BackendCacheTag: "llama", RequireMeasuredBuffers: true}
	s.TensorSplit = []float64{.3, .7}
	for ub, recorded := range map[int]bool{256: true, 512: false} {
		ledger := placement.BuildResourceLedger(caps, model, placement.WithUBatch(s, model, ub), opts)
		if (len(ledger.MissingComputeGPUs) == 0) != recorded {
			t.Fatalf("ubatch %d compute recorded=%v, want %v: %+v", ub, !recorded, recorded, ledger.MissingComputeGPUs)
		}
	}
}

func TestStagedPrefillUBatchRaiseRejectsMovedWeightsAndFailures(t *testing.T) {
	caps, model, s, args, current, cfg := ubatchRaiseFixture(t)
	fit := fakeUBatchOracle(t, map[string]string{
		// Fits, but the backend placed weights differently: not the same plan.
		"512": `CUDA0 5000 2000 2000\nCUDA1 9000 5100 2400\n`,
		// 256 is absent: the oracle fails for it.
		"128": `CUDA0 4000 2000 2150\nCUDA1 10000 5000 1900\n`,
	})
	if got, _ := stagedPrefillUBatchRaise(fit, args, current, cfg, caps, model, s, "llama", []int{512, 256, 128}, true); got != 128 {
		t.Fatalf("raised to %d, want 128 (512 moved weights, 256 failed)", got)
	}
	none := fakeUBatchOracle(t, map[string]string{"512": `CUDA0 4000 2000 9000\n`})
	if got, _ := stagedPrefillUBatchRaise(none, args, current, cfg, caps, model, s, "llama", []int{512}, false); got != 0 {
		t.Fatalf("a deficit rung was admitted: %d", got)
	}
	if got, _ := stagedPrefillUBatchRaise("", args, current, cfg, caps, model, s, "llama", []int{512}, true); got != 0 {
		t.Fatal("raised without a backend oracle")
	}
}

// Claude Code mode is the main agent path. Its recorded launch arguments must
// reach the same staged-prefill raise as plain serving, and its explicit
// choices (ubatch, extra slots) must still block it.
func TestClaudeCodeLaunchGetsStagedPrefillRaise(t *testing.T) {
	model := &placement.ModelProfile{Path: filepath.Join(t.TempDir(), "moe.gguf"), NumLayers: 48, IsMoE: true}
	be := &backendInfo{Tag: "llama", Dialect: "llama", Identity: "llama-server-test",
		Help: "--op-offload, --no-op-offload  whether to offload host tensor operations to device (default: true)"}
	caps := &detect.Capabilities{GPUs: []detect.GPU{{Index: 0, VRAMTotalMB: 12000, BandwidthMBps: 15760}, {Index: 1, VRAMTotalMB: 24000, BandwidthMBps: 15760}}}
	plan := &placement.Strategy{Type: placement.MoEOffload, ContextSize: 723968, BatchSize: 2048, UBatchSize: 64,
		Parallel: 1, NCPUMoE: 50, KVPlacement: "gpu", KVQuality: "q8_0"}
	claudeArgs := []string{model.Path, "--port", "8081", "--ctx-size", "fit", "--kv-placement", "auto",
		"--parallel", "1", "--support-expert", "auto", "--claude-code"}
	cases := []struct {
		name  string
		extra []string
		want  bool
	}{
		{"recorded claude-code launch", nil, true},
		{"explicit ubatch", []string{"-ub", "64"}, false},
		{"two slots", []string{"--parallel", "2"}, false},
	}
	for _, c := range cases {
		req, err := parseLaunchArgs(append(append([]string(nil), claudeArgs...), c.extra...))
		if err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		if !req.ClaudeCode {
			t.Fatalf("%s: --claude-code not parsed", c.name)
		}
		s := placement.WithUBatch(plan, model, plan.UBatchSize)
		s.Parallel = max(1, req.Parallel)
		claudeCodeSlotAdjust(s, model, req.ClaudeCode, req.ParallelSet, req.BatchSizeSet, req.UBatchSizeSet)
		got := placement.StagedPrefillUBatchRaiseCandidates(caps, placementOptionsFromRequest(req, model, be, t.TempDir()), s)
		if (len(got) > 0) != c.want {
			t.Fatalf("%s: raise candidates %v, want raise=%v", c.name, got, c.want)
		}
	}
}

// With an automatic context the microbatch is reserved first and context is
// fitted to what remains, never below the minimum per agent. The fixture is
// GLM-5.3-Flash-shaped: compute grows with ubatch x context, so its context
// rows alone (200 MiB at 262k) cannot pay the deficit at any context, yet the
// oracle admits ubatch 512 below 262k. An explicit context never shrinks.
func TestStagedPrefillUBatchRaiseReservesMicrobatchBeforeAutoContext(t *testing.T) {
	caps, model, s, _, current, cfg := ubatchRaiseFixture(t)
	s.ContextSize = 262144
	// Unmeasured cards reserve the default CUDA overhead; keep 12000 MiB usable.
	for i := range caps.GPUs {
		caps.GPUs[i].VRAMTotalMB += placement.UnmeasuredCUDAOverheadMB
	}
	args := []string{"llama-server", "-m", model.Path, "-c", "262144", "-b", "2048", "-ub", "64"}
	fit := fakeUBatchOracle(t, map[string]string{
		// Short on CUDA0 at the planned context.
		"512:262144": `CUDA0 4000 200 9000\nCUDA1 10000 5100 2400\n`,
		// Fits at the floor. The line through both answers crosses 10,976 MiB
		// (12,000 less the unmeasured-growth reserve) at 220,247 tokens,
		// 220,160 on the granule.
		"512:204800": `CUDA0 4000 156 6000\nCUDA1 10000 3984 1875\n`,
		"512:220160": `CUDA0 4000 168 6800\nCUDA1 10000 4283 2016\n`,
		"256":        `CUDA0 4000 2000 2200\nCUDA1 10000 5020 2100\n`,
	})
	if ub, ctx := stagedPrefillUBatchRaise(fit, args, current, cfg, caps, model, s, "llama", []int{512, 256}, true); ub != 512 || ctx != 220160 {
		t.Fatalf("auto context: ubatch %d at %d, want 512 at 220160", ub, ctx)
	}
	if ub, ctx := stagedPrefillUBatchRaise(fit, args, current, cfg, caps, model, s, "llama", []int{512, 256}, false); ub != 256 || ctx != 262144 {
		t.Fatalf("explicit context shrank: ubatch %d at %d", ub, ctx)
	}
	// Short even at the minimum: fall back to a smaller rung.
	floor := fakeUBatchOracle(t, map[string]string{
		"512:262144": `CUDA0 4000 200 9000\nCUDA1 10000 5100 2400\n`,
		"512:204800": `CUDA0 4000 156 7000\nCUDA1 10000 3984 1875\n`,
		"256":        `CUDA0 4000 2000 2200\nCUDA1 10000 5020 2100\n`,
	})
	if ub, _ := stagedPrefillUBatchRaise(floor, args, current, cfg, caps, model, s, "llama", []int{512, 256}, true); ub != 256 {
		t.Fatalf("ubatch %d taken below the minimum automatic context", ub)
	}
	// A smaller chosen minimum leaves the microbatch more.
	s.ContextMinimum = 131072
	chosen := fakeUBatchOracle(t, map[string]string{
		"512:262144": `CUDA0 4000 200 9000\nCUDA1 10000 5100 2400\n`,
		"512:131072": `CUDA0 4000 100 5000\nCUDA1 10000 2550 1350\n`,
		"512:190464": `CUDA0 4000 145 6812\nCUDA1 10000 3706 1826\n`,
	})
	if ub, ctx := stagedPrefillUBatchRaise(chosen, args, current, cfg, caps, model, s, "llama", []int{512}, true); ub != 512 || ctx != 190464 {
		t.Fatalf("minimum 131072: ubatch %d at %d, want 512 at 190464", ub, ctx)
	}
}

// A raised rung has never run, so the oracle's exact boundary leaves nothing
// for its runtime growth. GLM-5.3-Flash at ubatch 512 fitted there aborted in
// warmup. Unmeasured growth is reserved; a measured value replaces it.
func TestStagedPrefillUBatchRaiseReservesUnmeasuredRuntimeGrowth(t *testing.T) {
	caps, model, s, _, current, cfg := ubatchRaiseFixture(t)
	for i := range caps.GPUs {
		caps.GPUs[i].VRAMTotalMB += placement.UnmeasuredCUDAOverheadMB
	}
	s.ContextSize = 262144
	args := []string{"llama-server", "-m", model.Path, "-c", "262144", "-b", "2048", "-ub", "64"}
	// 300 MiB free on CUDA0 at the planned context: inside the reserve.
	fit := fakeUBatchOracle(t, map[string]string{
		"512:262144": `CUDA0 4000 2000 5700\nCUDA1 10000 5100 2400\n`,
		"512:131072": `CUDA0 4000 1000 5700\nCUDA1 10000 2550 2400\n`,
	})
	if ub, ctx := stagedPrefillUBatchRaise(fit, args, current, cfg, caps, model, s, "llama", []int{512}, false); ub != 0 {
		t.Fatalf("ubatch 512 admitted at %d with 300 MiB for unmeasured growth", ctx)
	}
	if err := placement.RecordRuntimeGraphGrowth(cfg.CacheDir, model, 262144, 512, s.KVQuality, s.KVPlacement, "llama",
		caps.GPUs, s.Parallel, map[int]int{0: 200, 1: 200}); err != nil {
		t.Fatal(err)
	}
	if ub, ctx := stagedPrefillUBatchRaise(fit, args, current, cfg, caps, model, s, "llama", []int{512}, false); ub != 512 || ctx != 262144 {
		t.Fatalf("measured 200 MiB growth: ubatch %d at %d, want 512 at 262144", ub, ctx)
	}
}

// Runtime growth is evidence about one device. With 300 MiB free on CUDA0,
// growth recorded on CUDA1 alone must not admit ubatch 512 (review
// 2026-10-01). A device keeps its own measurement, a measured zero included;
// a device without one reserves the larger of the model's related measured
// growth and the unmeasured floor; a guess (an abort without a size) counts as
// evidence of growth; evidence for another context or ubatch is only related.
func TestStagedPrefillUBatchRaiseKeepsReservePerUnmeasuredGPU(t *testing.T) {
	const ctx, ub = 262144, 512
	type rec struct {
		ctx, ub   int
		growth    map[int]int
		estimated bool
	}
	cases := []struct {
		name  string
		recs  []rec
		admit bool
	}{
		{"absent", nil, false},
		{"partial: CUDA1 only", []rec{{ctx, ub, map[int]int{1: 200}, false}}, false},
		{"complete", []rec{{ctx, ub, map[int]int{0: 200, 1: 200}, false}}, true},
		{"measured zero on CUDA0", []rec{{ctx, ub, map[int]int{0: 0, 1: 200}, false}}, true},
		{"zero overturned by an abort", []rec{{ctx, ub, map[int]int{0: 0, 1: 200}, false}, {ctx, ub, map[int]int{0: 2000}, true}}, false},
		{"guess on CUDA0", []rec{{ctx, ub, map[int]int{1: 200}, false}, {ctx, ub, map[int]int{0: 2000}, true}}, false},
		{"stale: another context", []rec{{131072, ub, map[int]int{0: 200, 1: 200}, false}}, false},
		{"stale: another ubatch", []rec{{ctx, 256, map[int]int{0: 200, 1: 200}, false}}, false},
		{"related growth above the floor", []rec{{ctx, ub, map[int]int{0: 200}, false}, {131072, 64, map[int]int{1: 7000}, false}}, false},
		{"related growth below the floor", []rec{{ctx, ub, map[int]int{0: 200}, false}, {131072, 64, map[int]int{1: 500}, false}}, true},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			caps, model, s, _, current, cfg := ubatchRaiseFixture(t)
			for i := range caps.GPUs {
				caps.GPUs[i].VRAMTotalMB += placement.UnmeasuredCUDAOverheadMB
			}
			s.ContextSize = ctx
			args := []string{"llama-server", "-m", model.Path, "-c", "262144", "-b", "2048", "-ub", "64"}
			// 300 MiB free on CUDA0, 6,500 on CUDA1.
			fit := fakeUBatchOracle(t, map[string]string{"512": `CUDA0 4000 2000 5700\nCUDA1 10000 5100 2400\n`})
			for _, r := range c.recs {
				for dev, mb := range r.growth {
					var err error
					if r.estimated {
						err = placement.RecordRuntimeGraphGrowthFromOOM(cfg.CacheDir, model, r.ctx, r.ub, s.KVQuality, s.KVPlacement, "llama", caps.GPUs, s.Parallel, dev, mb, true)
					} else {
						err = placement.RecordRuntimeGraphGrowth(cfg.CacheDir, model, r.ctx, r.ub, s.KVQuality, s.KVPlacement, "llama", caps.GPUs, s.Parallel, map[int]int{dev: mb})
					}
					if err != nil {
						t.Fatal(err)
					}
				}
			}
			got, _ := stagedPrefillUBatchRaise(fit, args, current, cfg, caps, model, s, "llama", []int{ub}, false)
			if (got == ub) != c.admit {
				growth := placement.RuntimeGraphGrowthByGPU(cfg.CacheDir, model, ctx, ub, s.KVQuality, s.KVPlacement, "llama", caps.GPUs, s.Parallel)
				t.Fatalf("admitted=%v, want %v (keyed growth %v)", got == ub, c.admit, growth)
			}
		})
	}
}

// Only devices the plan places something on reserve unmeasured growth: an
// unused card that another process filled must not block the raise.
func TestStagedPrefillUBatchRaiseReservesOnlyActiveDevices(t *testing.T) {
	caps, model, s, args, _, cfg := ubatchRaiseFixture(t)
	caps.GPUs = append(caps.GPUs, detect.GPU{Index: 2, VRAMTotalMB: 12000, VRAMUsedMB: 11800})
	for i := range caps.GPUs {
		caps.GPUs[i].VRAMTotalMB += placement.UnmeasuredCUDAOverheadMB
	}
	current := []preflightDevice{{Name: "CUDA0", ModelMB: 4000, ContextMB: 2000, ComputeMB: 2100},
		{Name: "CUDA1", ModelMB: 10000, ContextMB: 5000, ComputeMB: 1800}, {Name: "CUDA2"}}
	fit := fakeUBatchOracle(t, map[string]string{"512": `CUDA0 4000 2000 4000\nCUDA1 10000 5100 2400\nCUDA2 0 0 0\n`})
	if got, _ := stagedPrefillUBatchRaise(fit, args, current, cfg, caps, model, s, "llama", []int{512}, false); got != 512 {
		t.Fatalf("an unused, nearly full CUDA2 blocked the raise: got ubatch %d", got)
	}
}

func TestRuntimeGrowthReserveIsPerDevice(t *testing.T) {
	gpus := []detect.GPU{{Index: 0}, {Index: 1}, {Index: 2}}
	cases := []struct {
		name              string
		measured, related map[int]int
		floor             int
		want              map[int]int
	}{
		{"nothing known, no floor", nil, nil, 0, map[int]int{}},
		{"nothing known, floor", nil, nil, 1024, map[int]int{0: 1024, 1: 1024, 2: 1024}},
		{"partial", map[int]int{1: 200}, nil, 1024, map[int]int{0: 1024, 1: 200, 2: 1024}},
		{"partial with related carry", map[int]int{1: 200}, map[int]int{0: 300, 1: 900}, 0, map[int]int{0: 300, 1: 200}},
		{"related above floor", nil, map[int]int{2: 1500}, 1024, map[int]int{0: 1024, 1: 1024, 2: 1500}},
		{"measured zero kept", map[int]int{0: 0}, map[int]int{0: 800}, 1024, map[int]int{0: 0, 1: 1024, 2: 1024}},
		{"unlisted device ignored", map[int]int{7: 99}, map[int]int{8: 99}, 0, map[int]int{}},
	}
	for _, c := range cases {
		got := runtimeGrowthReserve(c.measured, c.related, gpus, c.floor)
		if len(got) != len(c.want) {
			t.Fatalf("%s: got %v, want %v", c.name, got, c.want)
		}
		for k, v := range c.want {
			if mb, ok := got[k]; !ok || mb != v {
				t.Fatalf("%s: got %v, want %v", c.name, got, c.want)
			}
		}
	}
}

// The ordinary preflight agrees with the fit loop: a device without growth for
// this key carries the model's related measured growth even when another
// device has keyed evidence.
func TestPreflightCarriesRelatedGrowthPerUnmeasuredGPU(t *testing.T) {
	caps, model, s, args, _, cfg := ubatchRaiseFixture(t)
	for i := range caps.GPUs {
		caps.GPUs[i].VRAMTotalMB += placement.UnmeasuredCUDAOverheadMB
	}
	// 800 MiB free on CUDA0 at this exact argv.
	fit := fakeUBatchOracle(t, map[string]string{"64": `CUDA0 4000 2000 5200\nCUDA1 10000 5000 1800\n`})
	server := filepath.Join(filepath.Dir(fit), "llama-server")
	if err := os.WriteFile(server, []byte("#!/bin/sh\nexit 0\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	be := &backendInfo{Path: server, Tag: "llama", Dialect: "llama"}
	req := &launchRequest{}
	tag := scopedProbeBackendTagForStrategy(req, model, be, s)
	// CUDA0 measured 900 MiB of growth at another context; this key knows CUDA1 only.
	if err := placement.RecordRuntimeGraphGrowth(cfg.CacheDir, model, 131072, 64, s.KVQuality, s.KVPlacement, tag, caps.GPUs, s.Parallel, map[int]int{0: 900}); err != nil {
		t.Fatal(err)
	}
	if err := placement.RecordRuntimeGraphGrowth(cfg.CacheDir, model, s.ContextSize, 64, s.KVQuality, s.KVPlacement, tag, caps.GPUs, s.Parallel, map[int]int{1: 100}); err != nil {
		t.Fatal(err)
	}
	out := preflightPlacement(req, be, cfg, caps, model, s, args)
	if out.Err != nil {
		t.Fatal(out.Err)
	}
	if !out.DoesNotFit || out.Device != 0 {
		t.Fatalf("CUDA0 lost its related growth reserve: fits=%v device=%d deficit=%d", !out.DoesNotFit, out.Device, out.DeficitMB)
	}
}

// A relaunch replays the raised plan. A larger rung was rejected because it is
// short even at the minimum per agent, which does not depend on the context a
// launch starts from, so the relaunch keeps the same argv.
func TestStagedPrefillUBatchRaiseIsStableAcrossRelaunches(t *testing.T) {
	caps, model, s, _, current, cfg := ubatchRaiseFixture(t)
	for i := range caps.GPUs {
		caps.GPUs[i].VRAMTotalMB += placement.UnmeasuredCUDAOverheadMB
	}
	fit := fakeUBatchOracle(t, map[string]string{
		"1024:262144": `CUDA0 4000 200 15000\nCUDA1 10000 5100 2400\n`,
		"1024:220160": `CUDA0 4000 168 13600\nCUDA1 10000 4283 2400\n`,
		"1024:204800": `CUDA0 4000 156 8100\nCUDA1 10000 3984 1875\n`,
		"512:262144":  `CUDA0 4000 200 9000\nCUDA1 10000 5100 2400\n`,
		"512:204800":  `CUDA0 4000 156 6000\nCUDA1 10000 3984 1875\n`,
		"512:220160":  `CUDA0 4000 168 6800\nCUDA1 10000 4283 2016\n`,
	})
	s.ContextSize = 262144
	args := []string{"llama-server", "-m", model.Path, "-c", "262144", "-b", "2048", "-ub", "64"}
	ub, ctx := stagedPrefillUBatchRaise(fit, args, current, cfg, caps, model, s, "llama", []int{1024, 512}, true)
	if ub != 512 || ctx != 220160 {
		t.Fatalf("first launch: ubatch %d at %d, want 512 at 220160", ub, ctx)
	}
	s.ContextSize, s.UBatchSize = ctx, ub
	args = []string{"llama-server", "-m", model.Path, "-c", "220160", "-b", "2048", "-ub", "512"}
	if again, _ := stagedPrefillUBatchRaise(fit, args, current, cfg, caps, model, s, "llama", []int{1024}, true); again != 0 {
		t.Fatalf("relaunch raised again to %d", again)
	}
}

// Placement and microbatch compete for VRAM. Among placements admitted in one
// launch the cheaper staged-prefill plus decode plan wins, even when it keeps
// more experts on the CPU (GLM-5.3-Flash: 43 CPU layers at ubatch 128 beat 41
// at ubatch 64). Unknown costs leave the current plan alone.
func TestChooseStagedPrefillPlanAcrossAdmittedPlacements(t *testing.T) {
	caps, _, _, _, current, cfg := ubatchRaiseFixture(t)
	for i := range caps.GPUs {
		caps.GPUs[i].VRAMTotalMB += placement.UnmeasuredCUDAOverheadMB
		caps.GPUs[i].BandwidthMBps = 15760
	}
	caps.HostMemoryBandwidthMBps = 80000
	model := &placement.ModelProfile{Path: filepath.Join(t.TempDir(), "glm.gguf"), NumLayers: 46, LeadingDense: 3,
		IsMoE: true, NumExperts: 288, ExpertUsedCount: 8, ExpertBytes: 130000 << 20}
	plan := func(ncpu int, cuda1Model string) admittedPlan {
		s := &placement.Strategy{Type: placement.MoEOffload, ContextSize: 65536, BatchSize: 2048, UBatchSize: 64,
			Parallel: 1, NCPUMoE: ncpu, KVQuality: "q8_0", KVPlacement: "gpu"}
		args := []string{"llama-server", "-m", model.Path, "-c", "65536", "-ub", "64", "--n-cpu-moe", strconv.Itoa(ncpu)}
		devs := []preflightDevice{{Name: "CUDA0", ModelMB: 4000, ContextMB: 2000, ComputeMB: 2100},
			{Name: "CUDA1", ModelMB: map[string]int{"a": 10000, "b": 16000}[cuda1Model], ContextMB: 5000, ComputeMB: 1800}}
		return admittedPlan{s, args, devs}
	}
	fit := fakeUBatchOracle(t, map[string]string{
		// Plan with fewer GPU experts has room for ubatch 128 ...
		"128": `CUDA0 4000 2000 3000\nCUDA1 10000 5000 3000\n`,
	})
	plans := []admittedPlan{plan(43, "a"), plan(41, "b")}
	opts := placement.Options{BackendTag: "llama", BackendHelp: "--op-offload, --no-op-offload"}
	tag := func(*placement.Strategy) string { return "llama" }
	got, ub, _ := chooseStagedPrefillPlan(fit, plans, cfg, caps, model, opts, tag, false)
	if got != 0 || ub != 128 {
		t.Fatalf("chose plan %d at ubatch %d; want the 43-CPU-layer plan raised to 128", got, ub)
	}
	unknown := opts
	unknown.BackendTag = "ik_llama"
	if got, ub, _ := chooseStagedPrefillPlan(fit, plans, cfg, caps, model, unknown, tag, false); got != 1 || ub != 0 {
		t.Fatalf("unknown policy switched plans: plan %d ubatch %d", got, ub)
	}
	_ = current
}
