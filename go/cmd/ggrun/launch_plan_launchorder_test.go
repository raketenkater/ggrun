package main

import (
	"bytes"
	"compress/gzip"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"strings"
	"testing"
	"testing/iotest"

	"github.com/raketenkater/ggrun/pkg/config"
	"github.com/raketenkater/ggrun/pkg/detect"
	"github.com/raketenkater/ggrun/pkg/placement"
)

// Launch-order golden plans (review W11, step 2, tests only).
//
// launch_plans_golden.json witnesses the dry run's plan only. This file plans
// the same cases as a launch without a terminal: planLaunch with cmdLaunch's
// inputs (launchPlanInputs), with the same fakes as goldenPlanDryRun, and
// records:
//
//   - testdata/launch_plans_launchorder_golden.json: the golden matrix's cases
//     as a launch.
//   - testdata/launch_plans_golden_ext.json: extra cases (GPU restriction with
//     a seated reviewer, --cpu on a GPU host, mmap, calibration and cache
//     switches, seeded caches, launch consents) as a dry run and as a launch.
//   - launchOrderDivergence below: for every case, whether the launch's plan,
//     outcome, argv or environment differs from the dry run's.
//
// Regenerate (Linux only):
//
//	go test ./cmd/ggrun -run 'TestGoldenPlan(LaunchOrder|ExtendedCases)' -update-launch-order
//
// Without a local build, a missing or differing file is logged as numbered
// gzip+base64 lines with a per-file tag, and a differing divergence table is
// logged as Go literal lines:
//
//	grep -o 'launch-order-golden-b64 [0-9]* [A-Za-z0-9+/=]*' log | sort -k2,2n |
//	  awk '{printf "%s", $3}' | base64 -d | gunzip > testdata/launch_plans_launchorder_golden.json
//	grep -o 'launch-ext-golden-b64 [0-9]* [A-Za-z0-9+/=]*' log | sort -k2,2n |
//	  awk '{printf "%s", $3}' | base64 -d | gunzip > testdata/launch_plans_golden_ext.json
//
// Launch fakes, beyond those of goldenPlanDryRun (launchOrderInputs):
//   - the arguments are the dry-run replay's (with --inventory and
//     --emit-server-argv-json), so the request differs only by what the steps
//     do; refuseInventoryOnLaunch is skipped and the inventory stands for
//     detect.Detect.
//   - there is no terminal and no --yes; the advisor consent IO and the support
//     helper are stubbed and never run.
//   - the backend offers (reviewed install, unsupported-arch routes,
//     accelerated mainline) are skipped: a non-terminal launch without --yes
//     declines them.
//   - Prepare exports the device variables, with vulkanDeviceOrderEnv and a
//     lister that fails the test in place of applyVulkanDeviceOrder (the
//     fixtures are CUDA backends), and touches no port.
//   - containHostMemory gets validateHostMemoryContainment; the launch's
//     ...Waiting validator re-reads live RAM and sleeps on a refusal.
//   - resumeSessionTokens is stubbed (a 200000-token session).
//
// Excluded, because they are lifecycle or need a process, a port or the
// network: prepareRemoteClaude, ensureClaudeBeforeLaunch, the port and
// pending-release waits, validateAndRepairBackendArgs, and everything from
// planLaunch's return on (process start). rememberClaudeSelfClassify runs; it writes only after an
// interactive approval, which never happens here.

var updateLaunchOrderGolden = flag.Bool("update-launch-order", false, "rewrite testdata/launch_plans_launchorder_golden.json and testdata/launch_plans_golden_ext.json")

const (
	launchOrderGoldenPath = "testdata/launch_plans_launchorder_golden.json"
	launchExtGoldenPath   = "testdata/launch_plans_golden_ext.json"
)

// launchOrderGoldenRAM is the golden inventories' host memory. The extended
// cases add one host with 32 GB, too little to hold the MoE model's experts,
// so the mmap consent and host-memory containment steps have a plan to act on.
const launchOrderGoldenRAM = `"ram":{"total_mb":131072,"free_mb":122880}`

var launchOrderInventories = map[string]string{
	"gpu12-ram32": strings.Replace(goldenPlanInventory(goldenPlanGPU(0, 12288, 16, 504000)),
		launchOrderGoldenRAM, `"ram":{"total_mb":32768,"free_mb":28672}`, 1),
}

// launchOrderCase is a golden case plus what the extended file adds: extra
// environment for the run and a seeded cache ("verified-config" or
// "self-classify-choice").
type launchOrderCase struct {
	goldenPlanCase
	env  map[string]string
	seed string
	// answers are typed at a terminal, one line per question; "" is no terminal.
	answers string
}

// launchOrderRecord is one case in one order. Plan is the dry run's
// ggrun-server-plan-v1 object, built the same way in both orders; Strategy is
// the part of the plan the JSON does not show (companion seats are json:"-").
type launchOrderRecord struct {
	Case     string               `json:"case"`
	Order    string               `json:"order"`
	Args     []string             `json:"args"`
	Seed     string               `json:"seed,omitempty"`
	Env      map[string]string    `json:"env,omitempty"`
	Outcome  string               `json:"outcome"`
	Error    string               `json:"error,omitempty"`
	Plan     *goldenPlanJSON      `json:"plan,omitempty"`
	Strategy *launchOrderStrategy `json:"strategy,omitempty"`
	// PinningEnv is what the launch adds to the child environment for these
	// argv (hostExpertPinningEnv); the plan's environment carries it too
	// (planBackendProcess).
	PinningEnv []string `json:"pinning_env,omitempty"`
}

type launchOrderStrategy struct {
	Type                  placement.StrategyType         `json:"type"`
	ContextSize           int                            `json:"context_size"`
	Parallel              int                            `json:"parallel"`
	MMapRequired          bool                           `json:"mmap_required,omitempty"`
	VerifiedConfigReused  bool                           `json:"verified_config_reused,omitempty"`
	ReviewerReservationMB int                            `json:"reviewer_reservation_mb,omitempty"`
	CompanionSeats        []placement.CompanionPlacement `json:"companion_seats,omitempty"`
}

// launchOrderRun is a replay's record plus what the divergence table needs.
type launchOrderRun struct {
	record      launchOrderRecord
	fingerprint string // launchOrderFingerprint of the plan
	req         *launchRequest
	strategy    *placement.Strategy
	model       *placement.ModelProfile
	be          *backendInfo
	caps        *detect.Capabilities
}

// launchOrderPrepare seeds a run's fresh cache directory before any step reads it.
type launchOrderPrepare func(t *testing.T, cacheDir string, req *launchRequest, model *placement.ModelProfile, caps *detect.Capabilities)

// launchOrderFingerprint covers the strategy fields the argv is built from and
// the request fields the launch-only steps rewrite.
func launchOrderFingerprint(s *placement.Strategy, req *launchRequest) string {
	if s == nil || req == nil {
		return "nil"
	}
	reserved := 0
	if req.ReviewerReservation != nil {
		reserved = req.ReviewerReservation.VRAMMB
	}
	return fmt.Sprintf("%s ctx=%d np=%d b=%d ub=%d ncmoe=%d ot=%q ts=%v sm=%s mg=%d cram=%d mmap=%t/%t kv=%s/%s ckpt=%d seats=%v vc=%t | ctx=%q np=%d/%t nommap=%t forcemmap=%t norev=%t reserve=%d hostreserve=%d",
		s.Type, s.ContextSize, s.Parallel, s.BatchSize, s.UBatchSize, s.NCPUMoE, s.OTString, s.TensorSplit, s.SplitMode, s.MainGPU, s.CRAM,
		s.MMap, s.MMapRequired, s.KVPlacement, s.KVType, s.MaxCheckpoints, s.CompanionPlacements, s.VerifiedConfigReused,
		req.CtxFlag, req.Parallel, req.ParallelSet, req.NoMMap, req.ForceMMap, req.ClaudeReviewerDisabled, reserved, req.PlacementHostReserveMB)
}

func launchOrderProjection(s *placement.Strategy, req *launchRequest) *launchOrderStrategy {
	if s == nil {
		return nil
	}
	p := &launchOrderStrategy{
		Type: s.Type, ContextSize: s.ContextSize, Parallel: s.Parallel,
		MMapRequired: s.MMapRequired, VerifiedConfigReused: s.VerifiedConfigReused,
		CompanionSeats: append([]placement.CompanionPlacement(nil), s.CompanionPlacements...),
	}
	if req != nil && req.ReviewerReservation != nil {
		p.ReviewerReservationMB = req.ReviewerReservation.VRAMMB
	}
	return p
}

// launchOrderReplay plans one case with planLaunch, as cmdDryRun calls it or as
// cmdLaunch does.
func launchOrderReplay(t *testing.T, c launchOrderCase, launch bool, prepare launchOrderPrepare) launchOrderRun {
	t.Helper()
	order := "dry-run"
	if launch {
		order = "launch"
	}
	run := launchOrderRun{record: launchOrderRecord{Case: c.name, Order: order, Args: append([]string{}, c.args...), Seed: c.seed, Env: c.env}}
	if run.record.Args == nil {
		run.record.Args = []string{}
	}
	for _, key := range []string{"CUDA_VISIBLE_DEVICES", "GGML_VK_VISIBLE_DEVICES"} {
		if err := os.Unsetenv(key); err != nil {
			t.Fatal(err)
		}
	}
	cacheDir := t.TempDir()
	t.Setenv("LLM_CACHE_DIR", cacheDir)
	inventory := filepath.Join(t.TempDir(), "inventory.json")
	hw, ok := goldenPlanInventories[c.hw]
	if !ok {
		hw = launchOrderInventories[c.hw]
	}
	if hw == "" || (!ok && strings.Contains(hw, launchOrderGoldenRAM)) {
		t.Fatalf("%s: no inventory %q, or its RAM was not replaced", c.name, c.hw)
	}
	if err := os.WriteFile(inventory, []byte(hw), 0o600); err != nil {
		t.Fatal(err)
	}
	model := goldenPlanModels[c.model]()
	args := append([]string{model.Path}, c.args...)
	args = append(args, "--inventory", inventory, "--emit-server-argv-json")

	req, err := parseLaunchArgs(args)
	if err != nil {
		run.record.Outcome, run.record.Error = "parse-error", err.Error()
		return run
	}
	cfg, err := config.Load()
	if err != nil {
		t.Fatalf("%s: config: %v", c.name, err)
	}
	if cfg.CacheDir != cacheDir {
		t.Fatalf("%s: cache dir %q, want the case's own %q", c.name, cfg.CacheDir, cacheDir)
	}
	be := goldenPlanBackend(t, c.backend)
	run.be = be

	// prepare seeds the cache where planLaunch has the model and the hardware
	// and no backend yet.
	beforeBackend := func(req *launchRequest, m *placement.ModelProfile, caps *detect.Capabilities) {
		if prepare != nil {
			prepare(t, cacheDir, req, m, caps)
		}
		run.req, run.model, run.caps = req, m, caps
	}
	in := goldenPlanInputs(t, c.name, model, be, beforeBackend)
	if c.answers != "" {
		in.Answers = planAnswers{In: iotest.OneByteReader(strings.NewReader(c.answers)), Terminal: true}
		in.Note = printPlanNote // shows the questions
	}
	envPrefix := ""
	if launch {
		// cmdLaunch freezes the identity before planLaunch edits the request.
		req.ProfilePolicyIdentity = requestedLaunchPolicyIdentity(req, model)
		in = launchOrderInputs(t, c.name, in, req, cfg, &envPrefix)
	}
	plan, planErr := planLaunch(req, in)
	if planErr != nil {
		if !goldenPlanIsPlacementError(planErr) {
			t.Fatalf("%s: %s", c.name, planErr.Message)
		}
		run.record.Outcome, run.record.Error = "placement-error", planErr.Err.Error()
		return run
	}
	// The dry run's explainServingOptimization keeps candidate zero (the same
	// strategy) and sets only its ledger, estimate, bottleneck, residency and
	// boundary, none of which the fingerprint reads.
	run.fingerprint = launchOrderFingerprint(plan.Strategy, req)
	run.strategy = plan.Strategy
	if refusal := plan.Refusal; refusal != nil {
		switch {
		case refusal.Err == nil:
			run.record.Outcome, run.record.Error = "fit-refusal", refusal.Message
			return run
		case errors.Is(refusal.Err, errMMapUnapproved):
			run.record.Outcome = "mmap-refusal"
		default:
			run.record.Outcome = "containment-refusal"
		}
		run.record.Error = refusal.Err.Error()
		run.record.Strategy = launchOrderProjection(plan.Strategy, req)
		return run
	}
	run.record.Outcome = "plan"
	if launch {
		// planLaunch leaves what only a dry run shows to the start boundary.
		run.record.PinningEnv = hostExpertPinningEnv(be, plan.ServerArgv)
		plan.Environment, plan.MemoryHighMB, plan.MemoryMaxMB = planBackendProcess(req, plan.Caps, be, plan.ServerArgv, envPrefix)
		plan.LaunchScope = claudeLaunchLogScope(req, model, be, plan.ServerArgv)
	}
	run.record.Plan = goldenPlanJSONOf(plan)
	run.record.Strategy = launchOrderProjection(plan.Strategy, req)
	return run
}

// launchOrderInputs turns a dry-run replay's inputs into cmdLaunch's
// (launchPlanInputs) with the fakes the file comment lists. envPrefix receives
// the device variable the launch exports.
func launchOrderInputs(t *testing.T, name string, dry planInputs, req *launchRequest, cfg *config.Config, envPrefix *string) planInputs {
	t.Helper()
	// Every read of the host stays the replay's fake: a launch that starts on
	// this host's sysfs could change a real card's power profile.
	in, real := dry, launchPlanInputs(req, cfg, nil, "", nil)
	in.Policy, in.Config, in.Staged, in.Escalate = real.Policy, real.Config, real.Staged, real.Escalate
	if req.InventoryPath != "" {
		in.Detect = func() (*detect.Capabilities, error) { return dry.Inventory(req.InventoryPath) }
	}
	in.ContainHost = validateHostMemoryContainment
	in.RepairArgv = nil // it runs the backend
	in.Prepare = func(model *placement.ModelProfile, be *backendInfo, caps *detect.Capabilities) error {
		*envPrefix = applyGPUVisibility(req, backendDialect(be))
		if req.vendorSelection != nil || req.vulkanVisible != "" {
			// applyVulkanDeviceOrder leaves these alone.
		} else if vkEnv, vkErr := vulkanDeviceOrderEnv(req, be, caps, dry.ListVulkan); vkErr != nil {
			t.Fatalf("%s: vulkan device order: %v", name, vkErr)
		} else if vkEnv != "" {
			*envPrefix = vkEnv
		}
		forgetClaudeSelfClassifyForExplicitReviewer(req, cfg.CacheDir, model, caps, io.Discard)
		return nil
	}
	return in
}

// launchOrderDivergence is the divergence table: for each case, which of the
// request and strategy ("plan"), outcome (or its error text), strategy record,
// argv and environment differ between the launch and the dry run.
var launchOrderDivergence = []string{}

// launchOrderDivergenceOf compares one case's two orders.
func launchOrderDivergenceOf(dry, launch launchOrderRun) []string {
	var out []string
	add := func(step string) { out = append(out, dry.record.Case+": "+step) }
	if dry.fingerprint != launch.fingerprint {
		add("plan")
	}
	if dry.record.Outcome != launch.record.Outcome || dry.record.Error != launch.record.Error {
		add("outcome")
		return out
	}
	if !reflect.DeepEqual(dry.record.Strategy, launch.record.Strategy) {
		add("strategy")
	}
	if dry.record.Plan != nil && launch.record.Plan != nil {
		if !reflect.DeepEqual(dry.record.Plan.ServerArgv, launch.record.Plan.ServerArgv) {
			add("argv")
		}
		if !reflect.DeepEqual(dry.record.Plan.Environment, launch.record.Plan.Environment) {
			add("environment")
		}
	}
	return out
}

// launchOrderTestEnv is TestGoldenPlanSyntheticMatrix's environment plus the
// switches and seams only the launch-only steps read.
func launchOrderTestEnv(t *testing.T) string {
	t.Helper()
	if runtime.GOOS != "linux" {
		t.Skip("golden launch plans are recorded on Linux")
	}
	home := t.TempDir()
	unset := []string{
		"LD_LIBRARY_PATH", "LLM_SERVER_LIB_HUB", "CUDA_DEVICE_ORDER", "CUDA_SCALE_LAUNCH_QUEUES",
		"CUDA_VISIBLE_DEVICES", "GGML_VK_VISIBLE_DEVICES", "GGML_OP_OFFLOAD_MIN_BATCH",
		"LLAMA_ARG_LOG_VERBOSITY", "GGRUN_CLAUDE_AUTO_REVIEWER", "GGRUN_CLAUDE_REVIEWER_MODEL",
		"GGRUN_CLAUDE_REVIEWER_BIN", "GGRUN_TRACE_PLACEMENT", "LLM_SERVER_SKIP_MMPROJ_CHECK",
		"GGRUN_CLAUDE_AUTO_SELF_REVIEW", "GGRUN_ADVISOR_CONSENT",
	}
	for _, key := range config.EnvKeys {
		unset = append(unset, key, config.GGRUNAlias(key))
	}
	goldenPlanUnsetenv(t, unset...)
	t.Setenv("HOME", home)
	t.Setenv("XDG_CACHE_HOME", filepath.Join(home, ".cache"))
	t.Setenv("XDG_CONFIG_HOME", filepath.Join(home, ".config"))
	t.Setenv("LLM_CONFIG", filepath.Join(home, "missing-config"))
	t.Setenv("LLM_APP_HOME", filepath.Join(home, "app"))
	t.Setenv("LLM_SERVER_SKIP_DRAFT_DOWNLOAD", "1")
	restoreResident, restoreResume := residentReviewerVRAM, resumeSessionTokens
	residentReviewerVRAM = func(string) int { return 0 }
	resumeSessionTokens = func(_, value string) (string, int, bool) { return value, 200000, true }
	t.Cleanup(func() { residentReviewerVRAM, resumeSessionTokens = restoreResident, restoreResume })
	stubPlacementAdvisorConsentIO(t, "", false)
	called := stubSupportIncidentCount(t)
	t.Cleanup(func() {
		if *called != 0 {
			t.Errorf("the support helper ran %d times during a replay", *called)
		}
	})
	return home
}

// launchOrderRunCase runs one case's subtest: env, live-VRAM stubs, then fn.
func launchOrderRunCase(t *testing.T, c launchOrderCase, fn func(t *testing.T)) {
	t.Helper()
	t.Run(c.name, func(t *testing.T) {
		goldenPlanUnsetenv(t, "CUDA_VISIBLE_DEVICES", "GGML_VK_VISIBLE_DEVICES")
		for k, v := range c.env {
			t.Setenv(k, v)
		}
		goldenPlanStubLiveVRAM(t)
		fn(t)
	})
}

func launchOrderMarshal(t *testing.T, record launchOrderRecord) []byte {
	t.Helper()
	b, err := json.Marshal(record)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

// launchOrderCheckStable fails when two runs of one order disagree or when a
// record carries a temporary path.
func launchOrderCheckStable(t *testing.T, home string, first, second launchOrderRun) {
	t.Helper()
	a, b := launchOrderMarshal(t, first.record), launchOrderMarshal(t, second.record)
	if !bytes.Equal(a, b) {
		t.Errorf("%s (%s): two identical runs disagree\nfirst:  %s\nsecond: %s", first.record.Case, first.record.Order, a, b)
	}
	if first.fingerprint != second.fingerprint {
		t.Errorf("%s (%s): two identical runs planned differently: %s / %s", first.record.Case, first.record.Order, first.fingerprint, second.fingerprint)
	}
	if bytes.Contains(a, []byte(t.Name())) || bytes.Contains(a, []byte(home)) {
		t.Errorf("%s (%s): record carries a temporary path, so no golden can hold it: %s", first.record.Case, first.record.Order, a)
	}
}

// launchOrderCompareFile compares records with a golden file. Every outcome
// short of a match logs the computed file under tag; it reports with Errorf so
// a recording run emits every file and the table before failing.
func launchOrderCompareFile(t *testing.T, path, tag string, records []launchOrderRecord) {
	t.Helper()
	got, err := json.MarshalIndent(records, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	got = append(got, '\n')
	if *updateLaunchOrderGolden {
		if err := os.WriteFile(path, got, 0o644); err != nil {
			t.Fatal(err)
		}
		return
	}
	want, err := os.ReadFile(path)
	if os.IsNotExist(err) {
		launchOrderLogEncoded(t, tag, got)
		t.Errorf("%s is missing; recover it from the %s lines above or regenerate with -update-launch-order", path, tag)
		return
	}
	if err != nil {
		t.Fatal(err)
	}
	if bytes.Equal(got, want) {
		return
	}
	var wantRecords []launchOrderRecord
	if err := json.Unmarshal(want, &wantRecords); err != nil {
		launchOrderLogEncoded(t, tag, got)
		t.Errorf("%s is not a launch-order record list: %v", path, err)
		return
	}
	for i := 0; i < max(len(records), len(wantRecords)); i++ {
		var g, w []byte
		if i < len(records) {
			g = launchOrderMarshal(t, records[i])
		}
		if i < len(wantRecords) {
			w = launchOrderMarshal(t, wantRecords[i])
		}
		if !bytes.Equal(g, w) {
			t.Errorf("%s record %d changed\nwant: %s\ngot:  %s", path, i, w, g)
		}
	}
	launchOrderLogEncoded(t, tag, got)
	t.Errorf("launch-order records differ from %s; if the change is intended, regenerate with -update-launch-order", path)
}

// launchOrderCheckDivergence compares the computed table with the cases'
// entries of launchOrderDivergence.
func launchOrderCheckDivergence(t *testing.T, cases []launchOrderCase, got []string) {
	t.Helper()
	names := map[string]bool{}
	for _, c := range cases {
		names[c.name] = true
	}
	want := []string{}
	for _, entry := range launchOrderDivergence {
		name, _, _ := strings.Cut(entry, ": ")
		if names[name] {
			want = append(want, entry)
		}
	}
	if got == nil {
		got = []string{}
	}
	if reflect.DeepEqual(got, want) {
		return
	}
	var b strings.Builder
	for _, entry := range got {
		fmt.Fprintf(&b, "\n\t%q,", entry)
	}
	t.Logf("launch-order divergence, computed:%s", b.String())
	t.Errorf("launch-order divergence differs from launchOrderDivergence\nwant: %q\ngot:  %q", want, got)
}

// launchOrderLogEncoded is goldenPlanLogEncoded with a per-file tag.
func launchOrderLogEncoded(t *testing.T, tag string, data []byte) {
	t.Helper()
	var buf bytes.Buffer
	zw := gzip.NewWriter(&buf)
	if _, err := zw.Write(data); err != nil {
		t.Fatal(err)
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	encoded := base64.StdEncoding.EncodeToString(buf.Bytes())
	const width = 1000
	chunks := (len(encoded) + width - 1) / width
	t.Logf("%s sha256 %x bytes %d chunks %d", tag, sha256.Sum256(data), len(data), chunks)
	for i := 0; i < chunks; i++ {
		t.Logf("%s-b64 %04d %s", tag, i, encoded[i*width:min((i+1)*width, len(encoded))])
	}
}

// TestGoldenPlanLaunchOrder records the golden matrix in launch order. Its
// dry-run replay is checked against launch_plans_golden.json, so the two
// orders are compared on the same fakes.
func TestGoldenPlanLaunchOrder(t *testing.T) {
	home := launchOrderTestEnv(t)
	wantDry, err := os.ReadFile(goldenPlanPath)
	if err != nil {
		t.Fatal(err)
	}
	var dryGolden []goldenPlanRecord
	if err := json.Unmarshal(wantDry, &dryGolden); err != nil {
		t.Fatal(err)
	}
	base := goldenPlanCases()
	if len(dryGolden) != len(base) {
		t.Fatalf("%s holds %d records for %d cases", goldenPlanPath, len(dryGolden), len(base))
	}
	var cases []launchOrderCase
	var records []launchOrderRecord
	var divergence []string
	for i, gc := range base {
		c := launchOrderCase{goldenPlanCase: gc}
		cases = append(cases, c)
		var dry, first, second launchOrderRun
		launchOrderRunCase(t, c, func(t *testing.T) {
			dry = launchOrderReplay(t, c, false, nil)
			first = launchOrderReplay(t, c, true, nil)
			second = launchOrderReplay(t, c, true, nil)
		})
		dryRecord := goldenPlanRecord{Case: dry.record.Case, Args: dry.record.Args, Outcome: dry.record.Outcome, Error: dry.record.Error, Plan: dry.record.Plan}
		if g, w := goldenPlanMarshal(t, dryRecord), goldenPlanMarshal(t, dryGolden[i]); !bytes.Equal(g, w) {
			t.Errorf("%s: the dry-run replay here no longer matches %s\nwant: %s\ngot:  %s", c.name, goldenPlanPath, w, g)
		}
		launchOrderCheckStable(t, home, first, second)
		records = append(records, first.record)
		divergence = append(divergence, launchOrderDivergenceOf(dry, first)...)
	}
	launchOrderCompareFile(t, launchOrderGoldenPath, "launch-order-golden", records)
	launchOrderCheckDivergence(t, cases, divergence)
}

// launchOrderExtCases are the extended cases. --gpus with a seated reviewer
// exercises the companion seat under a restriction; the --mmap variants let
// the steps after the mmap consent run.
func launchOrderExtCases() []launchOrderCase {
	mk := func(name, backend, hw, model string, args ...string) launchOrderCase {
		return launchOrderCase{goldenPlanCase: goldenPlanCase{name: name, backend: backend, hw: hw, model: model, args: args}}
	}
	selfReview := mk("gpu24/dense-small/claude-code+self-review-on", "", "gpu24", "dense-small", "--claude-code")
	selfReview.env = map[string]string{"GGRUN_CLAUDE_AUTO_SELF_REVIEW": "on"}
	verified := mk("gpu24/dense-small/auto+verified-config", "", "gpu24", "dense-small")
	verified.seed = "verified-config"
	choice := mk("gpu12/dense-small/claude-code+self-classify-choice", "", "gpu12", "dense-small", "--claude-code")
	choice.seed = "self-classify-choice"
	return []launchOrderCase{
		mk("mixed3/dense-small/claude-code-gpus-1", "", "mixed3", "dense-small", "--claude-code", "--gpus", "1"),
		mk("mixed3/moe/claude-code-gpus-1,2", "", "mixed3", "moe", "--claude-code", "--gpus", "1,2"),
		mk("mixed3/dense-large/claude-code-gpus-0,2", "", "mixed3", "dense-large", "--claude-code", "--gpus", "0,2"),
		mk("gpu24/dense-small/cpu", "", "gpu24", "dense-small", "--cpu"),
		mk("mixed3/moe/no-mmap", "", "mixed3", "moe", "--no-mmap"),
		mk("gpu24/moe/claude-code-calibrate-off", "", "gpu24", "moe", "--claude-code", "--calibrate", "off"),
		mk("gpu24/moe/claude-code-no-cached-config", "", "gpu24", "moe", "--claude-code", "--no-cached-config"),
		mk("ik-backend/gpu24/moe/auto", "ik", "gpu24", "moe"),
		verified,
		choice,
		mk("gpu12/dense-large/claude-code", "", "gpu12", "dense-large", "--claude-code"),
		mk("gpu12/dense-large/mmap", "", "gpu12", "dense-large", "--mmap"),
		mk("gpu24/dense-small/claude-code", "", "gpu24", "dense-small", "--claude-code"),
		selfReview,
		mk("mixed3/moe/claude-code-mmap", "", "mixed3", "moe", "--claude-code", "--mmap"),
		mk("mixed3/moe/claude-resume", "", "mixed3", "moe", "--claude-resume", "golden-session"),
		mk("gpu12-ram32/moe/auto", "", "gpu12-ram32", "moe"),
		mk("gpu12-ram32/moe/mmap", "", "gpu12-ram32", "moe", "--mmap"),
		mk("gpu12-ram32/moe/no-mmap", "", "gpu12-ram32", "moe", "--no-mmap"),
		mk("gpu12-ram32/dense-large/no-mmap", "", "gpu12-ram32", "dense-large", "--no-mmap"),
		mk("gpu12-ram32/moe/claude-code-mmap", "", "gpu12-ram32", "moe", "--claude-code", "--mmap"),
	}
}

// launchOrderSeed returns the prepare hook for a case's seed. A verified
// config is the case's own launch-order plan with half its context, saved the
// way a promoted launch saves it, so a replay is visible in the argv.
func launchOrderSeed(t *testing.T, c launchOrderCase) launchOrderPrepare {
	t.Helper()
	switch c.seed {
	case "":
		return nil
	case "self-classify-choice":
		return func(t *testing.T, cacheDir string, req *launchRequest, model *placement.ModelProfile, caps *detect.Capabilities) {
			if err := saveClaudeReviewerChoice(cacheDir, claudeReviewerChoiceScope(req, model, caps), claudeReviewerChoiceSelfClassify); err != nil {
				t.Fatalf("%s: seed reviewer choice: %v", c.name, err)
			}
		}
	case "verified-config":
		seed := launchOrderReplay(t, c, true, nil)
		if seed.record.Outcome != "plan" || seed.strategy == nil {
			t.Fatalf("%s: the seeding launch did not plan: %s %s", c.name, seed.record.Outcome, seed.record.Error)
		}
		saved := *seed.strategy
		saved.ContextSize = seed.strategy.ContextSize / 2
		return func(t *testing.T, cacheDir string, _ *launchRequest, _ *placement.ModelProfile, _ *detect.Capabilities) {
			saveVerifiedConfigForLaunch(&config.Config{CacheDir: cacheDir}, seed.req, seed.model, seed.be, seed.caps, &saved, nil)
			if _, err := os.Stat(placement.VerifiedConfigPath(cacheDir, verifiedConfigScopeKey(seed.req, seed.model, seed.be, seed.caps))); err != nil {
				t.Fatalf("%s: seed verified config: %v", c.name, err)
			}
		}
	}
	t.Fatalf("%s: unknown seed %q", c.name, c.seed)
	return nil
}

// The steps that change a plan after its first try run in the dry run as in the
// launch. In each case the named step acts, so leaving it out of one side fails.
func TestDryRunAndLaunchChangeThePlanAlike(t *testing.T) {
	launchOrderTestEnv(t)
	for _, c := range []struct {
		launchOrderCase
		step string // what the step prints
	}{
		{launchOrderCase{goldenPlanCase: goldenPlanCase{name: "containHostMemory", hw: "mixed3", model: "moe",
			args: []string{"--ram-budget", "60000", "--no-mmap"}}}, "[placement] contained re-plan"},
		// Calibration would adjust the slots before planLaunch does; a saved
		// config skips the planner, which does it for a fresh plan.
		{launchOrderCase{goldenPlanCase: goldenPlanCase{name: "claudeCodeSlotAdjust", hw: "gpu24", model: "dense-small",
			args: []string{"--claude-code", "--calibrate", "off"}}, seed: "verified-config"}, "lowering --parallel to"},
		// The first plan's question is declined and the re-plan's accepted.
		{launchOrderCase{goldenPlanCase: goldenPlanCase{name: "planAfterPlacementFailure", hw: "gpu12", model: "dense-large"},
			answers: "n\ny\n"}, "accept offloading to system RAM? [y/N]"},
	} {
		launchOrderRunCase(t, c.launchOrderCase, func(t *testing.T) {
			prepare := launchOrderSeed(t, c.launchOrderCase)
			var runs [2]launchOrderRun
			for i, launch := range []bool{false, true} {
				captured := planLaunchCapture(t)
				runs[i] = launchOrderReplay(t, c.launchOrderCase, launch, prepare)
				stdout, stderr := captured()
				if runs[i].record.Outcome != "plan" || !strings.Contains(stdout+stderr, c.step) {
					t.Errorf("launch=%v: outcome %s %s, or %q did not print:\n%s%s", launch, runs[i].record.Outcome, runs[i].record.Error, c.step, stdout, stderr)
				}
			}
			if diff := launchOrderDivergenceOf(runs[0], runs[1]); len(diff) != 0 {
				t.Errorf("dry run and launch differ: %v", diff)
			}
		})
	}
}

// TestGoldenPlanExtendedCases records the extended cases in both orders.
func TestGoldenPlanExtendedCases(t *testing.T) {
	home := launchOrderTestEnv(t)
	cases := launchOrderExtCases()
	var records []launchOrderRecord
	var divergence []string
	for _, c := range cases {
		var dry, dry2, launch, launch2 launchOrderRun
		launchOrderRunCase(t, c, func(t *testing.T) {
			prepare := launchOrderSeed(t, c)
			dry = launchOrderReplay(t, c, false, prepare)
			dry2 = launchOrderReplay(t, c, false, prepare)
			launch = launchOrderReplay(t, c, true, prepare)
			launch2 = launchOrderReplay(t, c, true, prepare)
		})
		launchOrderCheckStable(t, home, dry, dry2)
		launchOrderCheckStable(t, home, launch, launch2)
		// A seed must bite, or the case witnesses nothing.
		switch c.seed {
		case "verified-config":
			for _, r := range []launchOrderRun{dry, launch} {
				if r.record.Strategy == nil || !r.record.Strategy.VerifiedConfigReused {
					t.Errorf("%s (%s): the seeded verified config was not replayed: %+v", c.name, r.record.Order, r.record.Strategy)
				}
			}
		case "self-classify-choice":
			for _, r := range []launchOrderRun{dry, launch} {
				if r.req == nil || !r.req.ClaudeReviewerDisabled || r.req.ReviewerReservation != nil {
					t.Errorf("%s (%s): the remembered self-classify choice did not drop the reviewer", c.name, r.record.Order)
				}
			}
		}
		records = append(records, dry.record, launch.record)
		divergence = append(divergence, launchOrderDivergenceOf(dry, launch)...)
	}
	launchOrderCompareFile(t, launchExtGoldenPath, "launch-ext-golden", records)
	launchOrderCheckDivergence(t, cases, divergence)
}
