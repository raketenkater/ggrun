package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/raketenkater/ggrun/pkg/backends"
	"github.com/raketenkater/ggrun/pkg/config"
	"github.com/raketenkater/ggrun/pkg/detect"
	"github.com/raketenkater/ggrun/pkg/placement"
	"github.com/raketenkater/ggrun/pkg/server"
	"github.com/raketenkater/ggrun/pkg/tui"
)

// One launch plan: for the same request, config and hardware the first server
// command, before any load, is the same from the dry run, from the CLI launch
// and from a TUI launch with nothing changed. The hardware is simulated; the
// backend is a script that answers the parser check and, started for real,
// writes down its argv and exits, and its memory oracle a script that prices
// what it is asked.

// oneLaunchBackend writes the backend and its oracle, whose compute buffer on
// every card is computeMB at microbatch 512, and returns the file the backend
// writes its argv to.
func oneLaunchBackend(t *testing.T, arch string, devices []string, computeMB int) (be func() *backendInfo, started string) {
	t.Helper()
	dir := t.TempDir()
	started = filepath.Join(dir, "started")
	bin := filepath.Join(dir, "llama-server")
	script := "#!/bin/sh\nfor a in \"$@\"; do [ \"$a\" = --version ] && exit 0; done\n" +
		"[ -e '" + started + "' ] || printf '%s\\n' \"$@\" > '" + started + "'\nexit 1\n"
	oracle := `#!/bin/sh
ub=512; ctx=0; dev=` + strings.Join(devices, ",") + `; prev=
for a in "$@"; do
  case $prev in
    -ub|--ubatch-size) ub=$a ;;
    -c|--ctx-size) ctx=$a ;;
    -dev|--device) dev=$a ;;
  esac
  prev=$a
done
for d in $(echo "$dev" | tr , ' '); do
  echo "$d 5000 $((ctx / 200)) $((` + fmt.Sprint(computeMB) + ` * ub / 512))"
done
echo "Host 20000 0 300"
exit 0
` + "\x00" + arch + "\x00\n"
	for path, text := range map[string]string{bin: script, filepath.Join(dir, backends.FitParamsTool): oracle} {
		if err := os.WriteFile(path, []byte(text), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	return func() *backendInfo {
		be := goldenPlanBackend(t, "")
		be.Path, be.Help, be.Version = bin, be.Help+"\n--version  print the version\n", reviewedLazyVersion
		return be
	}, started
}

// oneLaunchHost is the simulated machine of a case: six AMD cards behind a HIP
// build (amdPlanHost) or an NVIDIA inventory.
type oneLaunchHost struct {
	inventory string // goldenPlanInventories; "" is the AMD host
	devices   []string
}

var (
	oneLaunchNVIDIA24 = oneLaunchHost{"gpu24", []string{"CUDA0"}}
	oneLaunchNVIDIA3  = oneLaunchHost{"mixed3", []string{"CUDA0", "CUDA1", "CUDA2"}}
	oneLaunchAMD6     = oneLaunchHost{"", []string{"ROCm0", "ROCm1", "ROCm2", "ROCm3", "ROCm4", "ROCm5"}}
)

// oneLaunchInputs is a dry run's request and inputs on the simulated host, with
// a cache of its own, and the file the backend writes its argv to.
func oneLaunchInputs(t *testing.T, host oneLaunchHost, model *placement.ModelProfile, computeMB int, args []string) (req *launchRequest, in planInputs, started string) {
	t.Helper()
	// A relative cache: the argv can name a chat template under it.
	t.Chdir(t.TempDir())
	t.Setenv("LLM_CACHE_DIR", "cache")
	selectorsOn(t)
	goldenPlanUnsetenv(t, "CUDA_VISIBLE_DEVICES", "GGML_VK_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL")
	be, started := oneLaunchBackend(t, model.ModelArch, host.devices, computeMB)
	req, err := parseLaunchArgs(args)
	if err != nil {
		t.Fatalf("parse %v: %v", args, err)
	}
	in = goldenPlanInputs(t, model.Basename, model, be(), nil)
	root := fakeMI50Sysfs(t, len(amdPlanLinks), false)
	name := host.inventory
	if name == "" {
		name = "gpu24" // amdPlanHost takes only the CPU from it
	}
	inventory := filepath.Join(root, "inventory.json")
	if err := os.WriteFile(inventory, []byte(goldenPlanInventories[name]), 0o600); err != nil {
		t.Fatal(err)
	}
	if host.inventory != "" {
		in.Detect = func() (*detect.Capabilities, error) { return planLaunchSilentInventory(inventory) }
	} else {
		savedRoot, savedDisplays := amdgpuSysfsRoot, hostPCIDisplays
		t.Cleanup(func() { amdgpuSysfsRoot, hostPCIDisplays = savedRoot, savedDisplays })
		amdPlanHost(t, &in, len(host.devices), root)
		amdgpuSysfsRoot, hostPCIDisplays = root, in.HostDisplays
		fakeAdmissionListing(t, mi50HIPListing(make([]int, len(host.devices))), nil)
	}
	in.RepairArgv = validateAndRepairBackendArgs
	return req, in, started
}

// oneLaunchArgv returns the backend's argv (without the binary) as the dry run
// shows it or as the launch starts it, on a cache of its own, and the launch's
// argv before its memory admission.
func oneLaunchArgv(t *testing.T, host oneLaunchHost, model *placement.ModelProfile, computeMB int, launch bool, args []string) (argv, first []string) {
	t.Helper()
	req, in, started := oneLaunchInputs(t, host, model, computeMB, args)
	if !launch {
		plan, _, refusal, planErr := planDryRun(req, in)
		if planErr != nil || refusal != nil || plan.Refusal != nil {
			t.Fatalf("dry run %v: %+v %+v %+v", args, planErr, refusal, plan)
		}
		t.Cleanup(plan.discardScratch)
		if _, err := os.Stat(started); err == nil {
			t.Fatal("the dry run started the backend")
		}
		return server.LoadModeArgs(plan.ServerArgv)[1:], nil
	}
	cfg, err := config.Load()
	if err != nil {
		t.Fatal(err)
	}
	var envPrefix string
	req.ProfilePolicyIdentity = requestedLaunchPolicyIdentity(req, model)
	in = launchOrderInputs(t, model.Basename, in, req, cfg, &envPrefix)
	in.RepairArgv = validateAndRepairBackendArgs
	plan, planErr := planLaunch(req, in)
	if planErr != nil || plan.Refusal != nil {
		t.Fatalf("launch %v: %+v %+v", args, planErr, plan)
	}
	_, _, _, startErr := startLaunchWithCUDAOOMRecoveryState(req, cfg, model, plan.Strategy, plan.Backend, plan.Caps, plan.ServerArgv, 30*time.Second, newLaunchMemoryRecovery())
	data, err := os.ReadFile(started)
	if err != nil {
		t.Fatalf("the launch started no backend: %v (%v)", err, startErr)
	}
	return strings.Split(strings.TrimSuffix(string(data), "\n"), "\n"), server.LoadModeArgs(plan.ServerArgv)[1:]
}

// oneLaunchFakeSMI answers the sample of the cards' use a launch takes before
// its first load.
func oneLaunchFakeSMI(t *testing.T) {
	t.Helper()
	smi := t.TempDir()
	if err := os.WriteFile(filepath.Join(smi, "nvidia-smi"), []byte("#!/bin/sh\necho 300\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", smi+string(os.PathListSeparator)+os.Getenv("PATH"))
}

func TestOneLaunchPlan(t *testing.T) {
	launchOrderTestEnv(t)
	oneLaunchFakeSMI(t)
	const allAMD = "amd:0,amd:1,amd:2,amd:3,amd:4,amd:5"
	// The oracle's compute buffer at microbatch 512: with 600 MiB the first plan
	// fits, with 5000 most do not and the memory admission re-plans.
	replanned := 0
	for _, c := range []struct {
		name      string
		model     func() *placement.ModelProfile
		host      oneLaunchHost
		computeMB int
	}{
		{"nvidia/moe-ngram", amdPlanMoENgram, oneLaunchNVIDIA3, 5000},
		{"nvidia/moe-lookup", amdPlanMoELookup, oneLaunchNVIDIA3, 600},
		{"nvidia/dense-27b", amdPlanDense27B, oneLaunchNVIDIA24, 600},
		{"nvidia/dense-27b/three-cards", amdPlanDense27B, oneLaunchNVIDIA3, 5000},
		{"amd/moe-ngram", amdPlanMoENgram, oneLaunchAMD6, 600},
		{"amd/moe-lookup", amdPlanMoELookup, oneLaunchAMD6, 5000},
		{"amd/dense-27b", amdPlanDense27B, oneLaunchAMD6, 600},
	} {
		launchOrderRunCase(t, launchOrderCase{goldenPlanCase: goldenPlanCase{name: c.name}}, func(t *testing.T) {
			cfg := config.Defaults()
			path := c.model().Path
			args := []string{path}
			// What the screen sends when nothing on it was changed; the cards are
			// the ones `ggrun tui --gpus` was opened with.
			screen := &tui.LaunchRequest{ModelPath: path, Port: cfg.Port, CtxFlag: "fit", KVPlacement: "auto", SupportExpert: "auto"}
			if c.host.inventory == "" {
				args, screen.GPUs = append(args, "--gpus", allAMD), allAMD
			}
			dry, _ := oneLaunchArgv(t, c.host, c.model(), c.computeMB, false, args)
			launch, first := oneLaunchArgv(t, c.host, c.model(), c.computeMB, true, args)
			fromTUI, _ := oneLaunchArgv(t, c.host, c.model(), c.computeMB, true, tuiLaunchArgs(screen, cfg))
			if !slices.Equal(dry, launch) {
				t.Errorf("dry run and launch differ:\n%q\n%q", dry, launch)
			}
			if !slices.Equal(launch, fromTUI) {
				t.Errorf("CLI and TUI launch differ:\n%q\n%q", launch, fromTUI)
			}
			if !slices.Equal(first, launch) {
				replanned++
			}
		})
	}
	if !t.Failed() && replanned < 2 {
		t.Errorf("the memory admission re-planned %d cases: the comparison does not cover it", replanned)
	}
}

// A long hand-typed NVIDIA command starts the server with the argv its golden
// plan records.
func TestOneLaunchPlanTypedArgv(t *testing.T) {
	launchOrderTestEnv(t)
	const name = "nvidia24/dense-30b/typed-argv"
	cases := amdPlanCases()
	at := slices.IndexFunc(cases, func(c amdPlanCase) bool { return c.name == name })
	data, err := os.ReadFile(amdPlanGoldenPath)
	if err != nil || at < 0 {
		t.Fatalf("golden case %s: index %d, %v", name, at, err)
	}
	var records []amdPlanRecord
	if err := json.Unmarshal(data, &records); err != nil {
		t.Fatal(err)
	}
	var want []string
	for _, r := range records {
		if r.Case == name {
			want = r.Plan.ServerArgv[1:]
		}
	}
	launchOrderRunCase(t, launchOrderCase{goldenPlanCase: goldenPlanCase{name: name}}, func(t *testing.T) {
		oneLaunchFakeSMI(t)
		args := append([]string{cases[at].model().Path}, cases[at].args...)
		for _, launch := range []bool{false, true} {
			if got, _ := oneLaunchArgv(t, oneLaunchNVIDIA24, cases[at].model(), 600, launch, args); !slices.Equal(got, want) {
				t.Errorf("launch=%v argv:\n%q\nwant\n%q", launch, got, want)
			}
		}
	})
}

// Where a launch would plan once more, the dry run says so before the second
// plan, so a refusal of that plan is explained.
func TestDryRunExplainsItsSecondPlan(t *testing.T) {
	launchOrderTestEnv(t)
	launchOrderRunCase(t, launchOrderCase{goldenPlanCase: goldenPlanCase{name: "nvidia/dense-30b/second-plan"}}, func(t *testing.T) {
		oneLaunchFakeSMI(t)
		model := amdPlanDense30B()
		for _, c := range []struct {
			name    string
			second  func() (*placement.ModelProfile, error) // what the second plan reads
			refused func(plan *launchPlan, refusal, planErr *planError) bool
		}{
			{"admission refuses it", func() (*placement.ModelProfile, error) { return model, nil },
				func(_ *launchPlan, refusal, planErr *planError) bool { return refusal != nil && planErr == nil }},
			{"it does not plan", func() (*placement.ModelProfile, error) { return nil, os.ErrNotExist },
				func(_ *launchPlan, _, planErr *planError) bool { return planErr != nil }},
		} {
			req, in, _ := oneLaunchInputs(t, oneLaunchNVIDIA24, model, 5000, []string{model.Path})
			reads := 0
			in.Model = func(string) (*placement.ModelProfile, error) {
				if reads++; reads > 1 {
					return c.second()
				}
				return model, nil
			}
			var said []string
			in.Note = func(n planNote) {
				if n.Stream == planStderr && strings.Contains(n.Text, "planning once more") {
					said = append(said, fmt.Sprintf("after %d plans", reads))
				}
			}
			plan, lines, refusal, planErr := planDryRun(req, in)
			plan.discardScratch()
			if reads != 2 || !c.refused(plan, refusal, planErr) {
				t.Errorf("%s: %d plans, refusal %+v, error %+v", c.name, reads, refusal, planErr)
			}
			if !slices.Equal(said, []string{"after 1 plans"}) || strings.Contains(strings.Join(lines, ""), "planning once more") {
				t.Errorf("%s: the second plan was announced %q, lines %q", c.name, said, lines)
			}
		}
	})
}
