package main

import (
	"bytes"
	"errors"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/raketenkater/ggrun/pkg/amdprofile"
	"github.com/raketenkater/ggrun/pkg/detect"
	"github.com/raketenkater/ggrun/pkg/placement"
)

func amdVulkanSelection(addresses ...string) *launchRequest {
	sel := &vendorSelection{Dialect: "vulkan"}
	for _, a := range addresses {
		sel.Devices = append(sel.Devices, vendorDevice{Display: detect.PCIDisplay{Address: a, Vendor: "amd", Driver: "amdgpu"}})
	}
	return &launchRequest{vendorSelection: sel}
}

// Invariant: only a Vulkan launch on selected amdgpu cards, under the
// experimental gate on Linux, reaches the sysfs files; NVIDIA (no AMD
// selection), CPU-only, ROCm, Windows and the off switch never do. An
// unknown switch value is off.
func TestAMDComputeProfileGate(t *testing.T) {
	vulkan := &backendInfo{Dialect: "vulkan"}
	rocm := amdVulkanSelection("0000:0c:00.0")
	rocm.vendorSelection.Dialect = "rocm"
	for name, tc := range map[string]struct {
		goos  string
		gate  bool
		sw    string
		req   *launchRequest
		be    *backendInfo
		want  string
		noted bool
	}{
		"vulkan amd":        {"linux", true, "", amdVulkanSelection("0000:0c:00.0", "0000:0d:00.0"), vulkan, "0000:0c:00.0,0000:0d:00.0", false},
		"switch on":         {"linux", true, "yes", amdVulkanSelection("0000:0c:00.0"), vulkan, "0000:0c:00.0", false},
		"no selection":      {"linux", true, "", &launchRequest{}, vulkan, "", false},
		"nil request":       {"linux", true, "", nil, vulkan, "", false},
		"rocm":              {"linux", true, "", rocm, &backendInfo{Dialect: "rocm"}, "", false},
		"gate off":          {"linux", false, "", amdVulkanSelection("0000:0c:00.0"), vulkan, "", false},
		"windows":           {"windows", true, "", amdVulkanSelection("0000:0c:00.0"), vulkan, "", false},
		"switch off":        {"linux", true, "0", amdVulkanSelection("0000:0c:00.0"), vulkan, "", true},
		"switch off (word)": {"linux", true, "off", amdVulkanSelection("0000:0c:00.0"), vulkan, "", true},
		"switch unknown":    {"linux", true, "disabled", amdVulkanSelection("0000:0c:00.0"), vulkan, "", true},
		"bad address":       {"linux", true, "", amdVulkanSelection("../../etc"), vulkan, "", false},
	} {
		got, note := amdComputeProfileAddresses(tc.goos, tc.gate, tc.sw, tc.req, tc.be)
		if strings.Join(got, ",") != tc.want || (note != "") != tc.noted {
			t.Fatalf("%s: addresses %v note %q", name, got, note)
		}
	}
}

func fakeAMDCard(t *testing.T, root, address, level, profiles string) {
	t.Helper()
	dir := filepath.Join(root, address)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	for name, body := range map[string]string{amdprofile.LevelFile: level, amdprofile.ProfileFile: profiles} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
}

const (
	amdProfilesDefault = " 0 BOOTUP_DEFAULT*:\n 1 3D_FULL_SCREEN :\n 5        COMPUTE :\n 6         CUSTOM :\n"
	amdProfilesCompute = " 0 BOOTUP_DEFAULT :\n 5        COMPUTE*:\n"
)

// markerSysfs writes like the kernel for COMPUTE: the marker moves to it.
func markerSysfs(root string) amdprofile.Sysfs {
	return amdprofile.Sysfs{Root: root, Write: func(path, value string) error {
		if filepath.Base(path) == amdprofile.ProfileFile && value == "5" {
			return os.WriteFile(path, []byte(amdProfilesCompute), 0o644)
		}
		return os.WriteFile(path, []byte(value), 0o644)
	}}
}

type fakeAMDHolder struct{ intents, helds int }

func (f *fakeAMDHolder) Lock(string) (func(), error)  { return func() {}, nil }
func (f *fakeAMDHolder) Intent(amdprofile.Card) error { f.intents++; return nil }
func (f *fakeAMDHolder) Held(amdprofile.Card) error   { f.helds++; return nil }
func (f *fakeAMDHolder) Drop(amdprofile.Card) error   { return nil }
func (f *fakeAMDHolder) Join(string) (amdprofile.JoinResult, error) {
	return amdprofile.JoinResult{}, nil
}

// The selection-time plan only reads, and names the cards that will run
// COMPUTE as the calibration scope component.
func TestAMDComputeProfilePlanReadsOnly(t *testing.T) {
	root := t.TempDir()
	fakeAMDCard(t, root, "0000:0c:00.0", "auto\n", amdProfilesDefault)
	fakeAMDCard(t, root, "0000:0d:00.0", "manual\n", amdProfilesCompute)
	sys := amdprofile.Sysfs{Root: root, Write: func(path, value string) error {
		t.Fatalf("the plan wrote %s=%s", path, value)
		return nil
	}}
	started := false
	p := newAMDProfilePlan(sys, []string{"0000:0d:00.0", "0000:0c:00.0"}, t.TempDir(), func(amdprofile.Sysfs, string, func(string)) (amdprofile.Holder, error) {
		started = true
		return nil, errors.New("unused")
	})
	if started || p.scope != "compute:0000:0c:00.0,0000:0d:00.0" {
		t.Fatalf("scope %q started %v", p.scope, started)
	}
	req := &launchRequest{amdProfile: p}
	if amdPowerProfileScope(req) != p.scope || amdPowerProfileScope(&launchRequest{}) != "" {
		t.Fatal("scope component")
	}
}

// Invariant 9: the calibration and verified-config keys of a launch that
// holds COMPUTE differ from the same launch without it, and a launch without
// a plan keeps its key; the plan clears a cached verified key.
func TestAMDComputeProfileKeysEvidence(t *testing.T) {
	model := &placement.ModelProfile{Path: "/m.gguf", SizeBytes: 1 << 30}
	be := &backendInfo{Dialect: "vulkan", Path: "/llama-server"}
	caps := &detect.Capabilities{}
	plain := &launchRequest{}
	held := &launchRequest{amdProfile: &amdProfilePlan{scope: "compute:0000:0c:00.0"}}
	strategy := &placement.Strategy{ContextSize: 4096, Parallel: 1}
	if calibrationScopeKey(plain, model, be, caps, strategy) == calibrationScopeKey(held, model, be, caps, strategy) {
		t.Fatal("calibration key ignores the power profile")
	}
	opts := placement.Options{}
	if verifiedScopeKeyString(model, be, caps, opts, "") == verifiedScopeKeyString(model, be, caps, opts, amdPowerProfileScope(held)) {
		t.Fatal("verified-config key ignores the power profile")
	}
	if verifiedScopeKeyString(model, be, caps, opts, "") != verifiedScopeKeyString(model, be, caps, opts, amdPowerProfileScope(plain)) {
		t.Fatal("a launch without a plan changed its key")
	}
}

// A release before exec re-arms the plan: if the exec fails and a backend
// starts after all, the profile is applied again.
func TestReleaseReArmsTheAppliedPlan(t *testing.T) {
	root := t.TempDir()
	fakeAMDCard(t, root, "0000:0c:00.0", "auto\n", amdProfilesDefault)
	holder := &fakeAMDHolder{}
	p := newAMDProfilePlan(markerSysfs(root), []string{"0000:0c:00.0"}, t.TempDir(), func(amdprofile.Sysfs, string, func(string)) (amdprofile.Holder, error) { return holder, nil })
	req := &launchRequest{amdProfile: p}
	var log bytes.Buffer
	ensureAMDComputeProfile(req, &log)
	releaseAMDComputeProfile()
	if p.applied {
		t.Fatal("not re-armed")
	}
	fakeAMDCard(t, root, "0000:0c:00.0", "auto\n", amdProfilesDefault) // as the guardian restored it
	ensureAMDComputeProfile(req, &log)
	if holder.intents != 2 {
		t.Fatalf("intents %d", holder.intents)
	}
	activeAMDPlan = nil
}

// The start-time step acts once per launch, however often the backend
// starts (calibration candidates, recovery restarts), and logs the set,
// the restore and the manual undo.
func TestEnsureAMDComputeProfileOncePerLaunch(t *testing.T) {
	root := t.TempDir()
	fakeAMDCard(t, root, "0000:0c:00.0", "auto\n", amdProfilesDefault)
	fakeAMDCard(t, root, "0000:0d:00.0", "manual\n", amdProfilesCompute)
	holder := &fakeAMDHolder{}
	starts := 0
	p := newAMDProfilePlan(markerSysfs(root), []string{"0000:0c:00.0", "0000:0d:00.0"}, t.TempDir(), func(amdprofile.Sysfs, string, func(string)) (amdprofile.Holder, error) {
		starts++
		return holder, nil
	})
	req := &launchRequest{amdProfile: p}
	var log bytes.Buffer
	for i := 0; i < 3; i++ {
		ensureAMDComputeProfile(req, &log)
	}
	if starts != 1 || holder.intents != 1 || holder.helds != 1 {
		t.Fatalf("starts %d intents %d helds %d", starts, holder.intents, holder.helds)
	}
	out := log.String()
	for _, want := range []string{
		"0000:0c:00.0 set to COMPUTE (was BOOTUP_DEFAULT at level auto); restored when the last ggrun launch holding the card stops; by hand, as root: echo 0 > " + filepath.Join(root, "0000:0c:00.0", amdprofile.ProfileFile),
		"0000:0d:00.0: COMPUTE is already active; left as is, and not restored by ggrun",
	} {
		if !strings.Contains(out, want) {
			t.Fatalf("log lacks %q:\n%s", want, out)
		}
	}
	ensureAMDComputeProfile(&launchRequest{}, &log) // no plan: nothing
	ensureAMDComputeProfile(nil, &log)
}

func TestAMDComputeProfileNotWritableIsOneNeutralLine(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("root ignores file modes")
	}
	root := t.TempDir()
	for _, a := range []string{"0000:0c:00.0", "0000:0d:00.0"} {
		fakeAMDCard(t, root, a, "auto\n", amdProfilesDefault)
		for _, f := range []string{amdprofile.LevelFile, amdprofile.ProfileFile} {
			if err := os.Chmod(filepath.Join(root, a, f), 0o444); err != nil {
				t.Fatal(err)
			}
		}
	}
	started := false
	p := newAMDProfilePlan(amdprofile.Sysfs{Root: root}, []string{"0000:0c:00.0", "0000:0d:00.0"}, t.TempDir(), func(amdprofile.Sysfs, string, func(string)) (amdprofile.Holder, error) {
		started = true
		return &fakeAMDHolder{}, nil
	})
	if p.scope != "" {
		t.Fatalf("scope %q for cards that keep their profile", p.scope)
	}
	var log bytes.Buffer
	p.apply(&log)
	if started {
		t.Fatal("guardian started with nothing to change")
	}
	lines := strings.Split(strings.TrimSpace(log.String()), "\n")
	if len(lines) != 1 || !strings.Contains(lines[0], "0000:0c:00.0, 0000:0d:00.0") || !strings.Contains(lines[0], "docs/usage.md") ||
		!strings.Contains(lines[0], amdComputeProfileEnv+"=0") || strings.Contains(lines[0], "slower") {
		t.Fatalf("want one neutral actionable line, got:\n%s", log.String())
	}
}

func TestAMDComputeProfileGuardFailureChangesNothing(t *testing.T) {
	root := t.TempDir()
	fakeAMDCard(t, root, "0000:0c:00.0", "auto\n", amdProfilesDefault)
	sys := markerSysfs(root)
	inner := sys.Write
	writes := 0
	sys.Write = func(path, value string) error { writes++; return inner(path, value) }
	p := newAMDProfilePlan(sys, []string{"0000:0c:00.0"}, t.TempDir(), func(amdprofile.Sysfs, string, func(string)) (amdprofile.Holder, error) {
		return nil, errors.New("exec failed")
	})
	var log bytes.Buffer
	p.apply(&log)
	out := log.String()
	if writes != 0 || !strings.Contains(out, "not changed on 0000:0c:00.0: the restore guardian did not start (exec failed)") {
		t.Fatalf("writes %d log:\n%s", writes, out)
	}
	// The launch runs idle while its keys say COMPUTE: nothing is saved.
	req := &launchRequest{amdProfile: p}
	var save bytes.Buffer
	if amdProfileEvidenceSettled(req, &save) || amdProfileEvidenceSettled(req, &save) {
		t.Fatal("evidence settled although the card never ran COMPUTE")
	}
	if n := strings.Count(save.String(), "saves no calibration decision"); n != 1 {
		t.Fatalf("want the line once, got:\n%s", save.String())
	}
}

// Invariant: the write step has one call, the first statement of the
// production backend start (after planning and admission, so a refused launch
// never reaches it); the read-only plan has one call, in planLaunch; and every
// exec relaunch releases the guardian first.
func TestAMDComputeProfileCallSites(t *testing.T) {
	fset := token.NewFileSet()
	files, err := filepath.Glob("*.go")
	if err != nil {
		t.Fatal(err)
	}
	callers := map[string][]string{}
	for _, f := range files {
		if strings.HasSuffix(f, "_test.go") {
			continue
		}
		file, err := parser.ParseFile(fset, f, nil, 0)
		if err != nil {
			t.Fatal(err)
		}
		for _, decl := range file.Decls {
			fn, ok := decl.(*ast.FuncDecl)
			if !ok || fn.Body == nil {
				continue
			}
			ast.Inspect(fn.Body, func(n ast.Node) bool {
				if call, ok := n.(*ast.CallExpr); ok {
					if id, ok := call.Fun.(*ast.Ident); ok {
						callers[id.Name] = append(callers[id.Name], fn.Name.Name)
					}
				}
				return true
			})
			if fn.Name.Name == "startLaunchProcess" {
				first, ok := fn.Body.List[0].(*ast.ExprStmt)
				var call *ast.CallExpr
				if ok {
					call, _ = first.X.(*ast.CallExpr)
				}
				id, _ := func() (*ast.Ident, bool) {
					if call == nil {
						return nil, false
					}
					i, ok := call.Fun.(*ast.Ident)
					return i, ok
				}()
				if id == nil || id.Name != "ensureAMDComputeProfile" {
					t.Fatal("ensureAMDComputeProfile is not the first statement of startLaunchProcess")
				}
			}
			if strings.HasPrefix(fn.Name.Name, "relaunch") {
				released := false
				ast.Inspect(fn.Body, func(n ast.Node) bool {
					call, ok := n.(*ast.CallExpr)
					if !ok {
						return true
					}
					if id, ok := call.Fun.(*ast.Ident); ok && id.Name == "releaseAMDComputeProfile" {
						released = true
					}
					if sel, ok := call.Fun.(*ast.SelectorExpr); ok && sel.Sel.Name == "Exec" && !released {
						t.Fatalf("%s execs without releasing the AMD power profile guardian", fn.Name.Name)
					}
					return true
				})
			}
		}
	}
	if got := strings.Join(callers["ensureAMDComputeProfile"], ","); got != "startLaunchProcess" {
		t.Fatalf("ensureAMDComputeProfile called from %q", got)
	}
	// The second caller restarts the admitted argv of a backend that died while
	// serving; the write step acts once per launch, so it changes nothing there.
	starts := callers["startLaunchProcess"]
	sort.Strings(starts)
	if got := strings.Join(starts, ","); got != "startLaunchWithCUDAOOMRecoveryStateMode,startServingAgain" {
		t.Fatalf("startLaunchProcess called from %q", got)
	}
	if got := strings.Join(callers["planAMDComputeProfile"], ","); got != "planLaunch" {
		t.Fatalf("planAMDComputeProfile called from %q", got)
	}
}

// R5-1: the evidence gate follows what the cards run, in both directions,
// and stays closed once it closed.
func TestAMDProfileEvidenceFollowsTheOutcome(t *testing.T) {
	root := t.TempDir()
	fakeAMDCard(t, root, "0000:0c:00.0", "auto\n", amdProfilesDefault)
	holder := &fakeAMDHolder{}
	p := newAMDProfilePlan(markerSysfs(root), []string{"0000:0c:00.0"}, t.TempDir(), func(amdprofile.Sysfs, string, func(string)) (amdprofile.Holder, error) { return holder, nil })
	req := &launchRequest{amdProfile: p}
	var log bytes.Buffer
	if !amdProfileEvidenceSettled(req, &log) {
		t.Fatal("not applied yet: nothing to gate")
	}
	ensureAMDComputeProfile(req, &log)
	if !amdProfileEvidenceSettled(req, &log) {
		t.Fatalf("settled launch gated:\n%s", log.String())
	}
	// The kernel (or another launch's restore) drops COMPUTE during the hold.
	fakeAMDCard(t, root, "0000:0c:00.0", "auto\n", amdProfilesDefault)
	if amdProfileEvidenceSettled(req, &log) {
		t.Fatal("dropped profile not noticed")
	}
	fakeAMDCard(t, root, "0000:0c:00.0", "manual\n", amdProfilesCompute)
	if amdProfileEvidenceSettled(req, &log) {
		t.Fatal("the gate reopened")
	}
	activeAMDPlan = nil

	// Reverse: predicted idle (an explicit level at selection), COMPUTE at the start.
	root = t.TempDir()
	fakeAMDCard(t, root, "0000:0c:00.0", "high\n", amdProfilesDefault)
	p = newAMDProfilePlan(markerSysfs(root), []string{"0000:0c:00.0"}, t.TempDir(), func(amdprofile.Sysfs, string, func(string)) (amdprofile.Holder, error) { return &fakeAMDHolder{}, nil })
	if p.scope != "" {
		t.Fatalf("scope %q", p.scope)
	}
	fakeAMDCard(t, root, "0000:0c:00.0", "auto\n", amdProfilesDefault)
	req = &launchRequest{amdProfile: p}
	ensureAMDComputeProfile(req, &log)
	if amdProfileEvidenceSettled(req, &log) || !strings.Contains(log.String(), "keyed on its previous profile") {
		t.Fatalf("reverse mismatch not gated:\n%s", log.String())
	}
	activeAMDPlan = nil
}

// joinAMDHolder joins every card it is asked to, as a guardian does for a
// change another ggrun launch holds.
type joinAMDHolder struct {
	fakeAMDHolder
	joins int
}

func (j *joinAMDHolder) Join(address string) (amdprofile.JoinResult, error) {
	j.joins++
	return amdprofile.JoinResult{Joined: true, Card: amdprofile.Card{Address: address, PrevName: "BOOTUP_DEFAULT", PrevLevel: "auto"}}, nil
}

// A card on COMPUTE starts a guardian only when another ggrun launch's
// record says it holds that change: the launch joins it and its evidence
// stays settled. COMPUTE without a record starts none and is left alone.
func TestAMDComputeProfileJoinsAnotherLaunch(t *testing.T) {
	const a = "0000:0c:00.0"
	for _, record := range []bool{true, false} {
		root, journal := t.TempDir(), t.TempDir()
		fakeAMDCard(t, root, a, "manual\n", amdProfilesCompute)
		if record {
			j := `{"card":{"address":"` + a + `","prev_level":"auto","prev_profile":0,"prev_name":"BOOTUP_DEFAULT","compute":5,"wrote_manual":true,"post_level":"manual","post_profile":5},` +
				`"holders":[{"pid":` + strconv.Itoa(os.Getpid()) + `,"guardian_pid":0}]}`
			if err := os.WriteFile(filepath.Join(journal, a+".json"), []byte(j), 0o600); err != nil {
				t.Fatal(err)
			}
		}
		holder := &joinAMDHolder{}
		started := false
		sys := markerSysfs(root)
		sys.Write = func(p, v string) error { t.Fatalf("wrote %s=%s", p, v); return nil }
		p := newAMDProfilePlan(sys, []string{a}, journal, func(amdprofile.Sysfs, string, func(string)) (amdprofile.Holder, error) {
			started = true
			return holder, nil
		})
		req := &launchRequest{amdProfile: p}
		var log bytes.Buffer
		ensureAMDComputeProfile(req, &log)
		if started != record || holder.joins != map[bool]int{true: 1, false: 0}[record] {
			t.Fatalf("record=%v: guardian started %v joins %d", record, started, holder.joins)
		}
		want := "COMPUTE is already active; left as is, and not restored by ggrun"
		if record {
			want = a + ": COMPUTE was set by another ggrun launch; held with it, and restored when the last ggrun launch holding it stops (was BOOTUP_DEFAULT at level auto)"
		}
		if !strings.Contains(log.String(), want) {
			t.Fatalf("record=%v: log lacks %q:\n%s", record, want, log.String())
		}
		if !amdProfileEvidenceSettled(req, &log) {
			t.Fatalf("record=%v: evidence gated:\n%s", record, log.String())
		}
		activeAMDPlan = nil
	}
}

// R5-4: a key without the profile hashes exactly as on the base commit
// (626cb60, computed there).
func TestVerifiedScopeKeyGoldenWithoutProfile(t *testing.T) {
	t.Setenv("GGRUN_EXPERIMENTAL_AMD", "")
	model := &placement.ModelProfile{Path: "/m.gguf", SizeBytes: 1 << 30, ModelArch: "llama", NumLayers: 32}
	be := &backendInfo{Dialect: "vulkan", Path: "/llama-server", Identity: "id"}
	opts := placement.Options{ContextSize: 4096, Parallel: 1}
	const golden = "e334ac896c7623e61fb282a0f353cb66aa98158a6884b92198d79c3d28a6ce58-plan7"
	if got := verifiedScopeKeyString(model, be, &detect.Capabilities{}, opts, ""); got != golden {
		t.Fatalf("key without a profile changed: %s", got)
	}
	if got := verifiedScopeKeyString(model, be, &detect.Capabilities{}, opts, "compute:0000:0c:00.0"); got == golden {
		t.Fatal("profile not in the key")
	}
}

// The real guardian entry of the ggrun binary (this package's test binary,
// see TestMain), with a truly empty environment: it gets ready and exits
// cleanly on release. No change is announced, so it touches no sysfs file.
func TestRealGuardianEntryWithEmptyEnvironment(t *testing.T) {
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	g, err := amdprofile.StartGuard(amdprofile.Sysfs{Root: t.TempDir()}, amdprofile.GuardOptions{Exe: exe, JournalDir: t.TempDir()})
	if err != nil {
		t.Fatalf("guardian: %v", err)
	}
	if err := g.Release(10 * time.Second); err != nil {
		t.Fatalf("release: %v", err)
	}
}

// R6-1: spec-test, the only writer of speculative performance profiles,
// never measures on an AMD selection, and an AMD-selection launch (the only
// launch that holds a power profile) never finds a spec-test profile.
func TestSpecTestNeverMeasuresAnAMDSelection(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("GGRUN_EXPERIMENTAL_AMD", "1")
	old := gpuSelectorsAccepted
	gpuSelectorsAccepted = false // as in every command but launch and dry-run
	defer func() { gpuSelectorsAccepted = old }()
	if _, err := parseLaunchArgs([]string{"m.gguf", "--gpus", "amd:0"}); err == nil {
		t.Fatal("spec-test's argument parser accepted an AMD selector")
	}
	fset := token.NewFileSet()
	file, err := parser.ParseFile(fset, "spec_test_cmd.go", nil, 0)
	if err != nil {
		t.Fatal(err)
	}
	ast.Inspect(file, func(n ast.Node) bool {
		switch x := n.(type) {
		case *ast.CallExpr:
			if id, ok := x.Fun.(*ast.Ident); ok {
				switch id.Name {
				case "resolveGPUSelectors", "applyVendorSelection", "planAMDComputeProfile", "ensureAMDComputeProfile":
					t.Fatalf("spec-test calls %s", id.Name)
				}
			}
		case *ast.Ident:
			if x.Name == "gpuSelectorsAccepted" {
				t.Fatal("spec-test touches gpuSelectorsAccepted")
			}
		}
		return true
	})
	nvidia := &detect.Capabilities{GPUs: []detect.GPU{{Index: 0, Name: "NVIDIA", PCIBusID: "0000:0b:00.0", Driver: "nvidia", VRAMTotalMB: 24576}}}
	selected := *nvidia
	selected.GPUs = append(append([]detect.GPU(nil), nvidia.GPUs...), vendorDeviceGPU(vendorDevice{Host: 1, Name: "AMD",
		Display: detect.PCIDisplay{Address: "0000:0c:00.0", Vendor: "amd", Driver: "amdgpu", VRAMTotalMB: 32768}}))
	if placement.SpecHardwareIdentity(&selected) == placement.SpecHardwareIdentity(nvidia) {
		t.Fatal("an AMD-selection launch shares spec-test's hardware identity")
	}
}
