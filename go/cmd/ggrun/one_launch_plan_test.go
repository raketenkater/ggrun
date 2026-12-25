//go:build linux

package main

import (
	"cmp"
	"encoding/json"
	"fmt"
	"maps"
	"net"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/raketenkater/ggrun/pkg/backends"
	"github.com/raketenkater/ggrun/pkg/config"
	"github.com/raketenkater/ggrun/pkg/detect"
	"github.com/raketenkater/ggrun/pkg/gguf"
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
//
// The simulated launch runs planLaunch, prepareLaunchDevices and the memory
// admission, not cmdLaunch. Its hardware reads, backend resolution and one-time
// containment check are the test's; TestLaunchPlanInputsDifferOnlyWhereNamed
// pins what else a launch hands planLaunch. Not covered: the offers in
// resolveLaunchBackendWithOffers, the waits, and cmdLaunch's own steps before
// and after planLaunch.

// oneLaunchBackend writes the backend and its oracle, whose compute buffer on
// every card is computeMB at microbatch 512 and whose host weights are hostMB,
// and returns the file the backend writes its argv to. With a file cards-only
// beside it the oracle has no room for a card plan with experts in RAM.
func oneLaunchBackend(t *testing.T, arch string, devices []string, computeMB, hostMB int) (be func() *backendInfo, started string) {
	t.Helper()
	dir := t.TempDir()
	started = filepath.Join(dir, "started")
	bin := filepath.Join(dir, "llama-server")
	cuda := "echo \"$CUDA_DEVICE_ORDER $CUDA_SCALE_LAUNCH_QUEUES\" >> '" + filepath.Join(dir, "cuda") + "'\n"
	script := "#!/bin/sh\n" + cuda + "for a in \"$@\"; do [ \"$a\" = --version ] && exit 0; done\n" +
		"[ -e '" + started + "' ] || printf '%s\\n' \"$@\" > '" + started + "'\nexit 1\n\x00" + arch + "\x00\n"
	oracle := "#!/bin/sh\n" + cuda + `ub=512; ctx=0; np=1; kv=1; dev=` + strings.Join(devices, ",") + `; prev=; set=; more=0
for a in "$@"; do
  [ "$a" = --no-kv-offload ] && kv=0
  case $prev in
    -ub|--ubatch-size) ub=$a ;;
    -c|--ctx-size) ctx=$a ;;
    -np|--parallel) np=$a ;;
    -dev|--device) dev=$a; set=1 ;;
    --n-cpu-moe) [ -n "$set" ] && [ -e "${0%/*}/cards-only" ] && more=30000 ;;
  esac
  prev=$a
done
for d in $(echo "$dev" | tr , ' '); do
  echo "$d 5000 $((ctx / 200)) $((` + fmt.Sprint(computeMB) + ` * ub / 512 + more))"
done
echo "Host ` + fmt.Sprint(hostMB) + ` 0 300"
exit 0
` + "\x00" + arch + "\x00\n"
	for path, text := range map[string]string{bin: script, filepath.Join(dir, backends.FitParamsTool): oracle} {
		if err := os.WriteFile(path, []byte(text), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	return func() *backendInfo {
		be := goldenPlanBackend(t, "")
		be.Path, be.Help, be.Version = bin, be.Help+oneLaunchMoreHelp, reviewedLazyVersion
		return be
	}, started
}

// oneLaunchMoreHelp are the options of a mainline backend that ggrun looks up
// only to hand on a saved value.
const oneLaunchMoreHelp = `
--version                               print the version
-tb,   --threads-batch N                number of threads to use during batch and prompt processing (default: same as --threads)
--spec-type none,draft-simple,ngram-simple,ngram-map-k,ngram-mod  comma-separated list of types of speculative decoding to use (default: none)
--spec-draft-n-max N                    number of tokens to draft for speculative decoding (default: 3)
--spec-draft-ngl, -ngld, --gpu-layers-draft, --n-gpu-layers-draft N  max. number of draft model layers to store in VRAM
`

// oneLaunchHost is the simulated machine of a case: six AMD cards behind a HIP
// build (amdPlanHost) or an NVIDIA inventory.
type oneLaunchHost struct {
	inventory string // goldenPlanInventories; "" is the AMD host
	devices   []string
	contract  bool   // a local loader contract covers the backend and prefers paged tables
	reserved  bool   // beside a reserved NVIDIA card: RESERVED_GPUS, not --gpus, selects the AMD cards
	cardsOnly bool   // the oracle refuses card plans with experts in RAM
	usedMB    []int  // memory in use on the AMD cards, by card
	full      string // MiB the oracle adds to every card's cache: a shell expression on ctx, ub, np and kv (1: on the card)
}

var (
	oneLaunchNVIDIA24 = oneLaunchHost{inventory: "gpu24", devices: []string{"CUDA0"}}
	oneLaunchNVIDIA3  = oneLaunchHost{inventory: "mixed3", devices: []string{"CUDA0", "CUDA1", "CUDA2"}}
	oneLaunchAMD6     = oneLaunchHost{devices: []string{"ROCm0", "ROCm1", "ROCm2", "ROCm3", "ROCm4", "ROCm5"}}
	oneLaunchAMD6Lazy = oneLaunchHost{devices: oneLaunchAMD6.devices, contract: true}
	oneLaunchReserved = oneLaunchHost{devices: oneLaunchAMD6.devices, reserved: true}
	// The host of the card-subset cases, its cards selected by RESERVED_GPUS.
	oneLaunchReservedLazy = oneLaunchHost{devices: oneLaunchAMD6.devices, contract: true, reserved: true}
	// The same two where only the general planner is left.
	oneLaunchAMD6General     = oneLaunchHost{devices: oneLaunchAMD6.devices, contract: true, cardsOnly: true}
	oneLaunchReservedGeneral = oneLaunchHost{devices: oneLaunchAMD6.devices, contract: true, reserved: true, cardsOnly: true}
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
	hostMB := 20000
	if host.contract {
		hostMB += amdPlanNgramTableBytes >> 20 // the contract's oracle counts the table
	}
	be, started := oneLaunchBackend(t, model.ModelArch, host.devices, computeMB, hostMB)
	if host.contract {
		settings, err := os.ReadFile(os.Getenv("LLM_CONFIG"))
		amdPlanWriteContract(t, filepath.Dir(started)) // beside a config file in this folder
		if err == nil {
			amdPlanWrite(t, filepath.Join("config", "config"), string(settings), 0o600)
		}
	}
	if host.cardsOnly {
		if err := os.WriteFile(filepath.Join(filepath.Dir(started), "cards-only"), nil, 0o600); err != nil {
			t.Fatal(err)
		}
	}
	if host.full != "" {
		tool := filepath.Join(filepath.Dir(started), backends.FitParamsTool)
		script, err := os.ReadFile(tool)
		if err != nil {
			t.Fatal(err)
		}
		full := strings.Replace(string(script), "$((ctx / 200))", "$((ctx / 200 + "+host.full+"))", 1)
		if err := os.WriteFile(tool, []byte(full), 0o755); err != nil || full == string(script) {
			t.Fatalf("the oracle of the fixture changed: %v", err)
		}
	}
	var reserved *reservedHost
	if host.reserved {
		reserved = newReservedHost(t, map[string]string{synthNV0: reservedUUID})
		t.Setenv("LLM_AMD_LLAMA_SERVER", filepath.Join(filepath.Dir(started), "llama-server"))
	}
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
		amdPlanHost(t, &in, len(host.devices), nil, root)
		amdgpuSysfsRoot, hostPCIDisplays = root, in.HostDisplays
		listing := strings.SplitAfter(mi50HIPListing(make([]int, len(host.devices))), "\n")
		for k := range host.devices {
			newFakeCard(t, root, mi50Address(k), 110)
			if k < len(host.usedMB) && host.usedMB[k] > 0 {
				writeSysfs(t, filepath.Join(root, "sys", "bus", "pci", "devices", mi50Address(k)), "mem_info_vram_used", strconv.Itoa(host.usedMB[k]<<20))
				listing[k+1] = strings.Replace(listing[k+1], "32700 MiB free", fmt.Sprintf("%d MiB free", 32700-host.usedMB[k]), 1)
			}
		}
		resetStartHooks(t)
		fakeAdmissionListing(t, strings.Join(listing, ""), nil)
	}
	if reserved != nil {
		reserved.use(t, &in)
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
		in.AMDHost = oneLaunchAMDHost
		plan, _, refusal, planErr := planDryRun(req, in)
		if planErr != nil || refusal != nil || plan.Refusal != nil {
			t.Fatalf("dry run %v: %+v %+v %+v", args, planErr, refusal, plan)
		}
		t.Cleanup(plan.discardScratch)
		oneLaunchCheckCUDAEnv(t, host, started)
		if _, err := os.Stat(started); err == nil {
			t.Fatal("the dry run started the backend")
		}
		return server.LoadModeArgs(plan.ServerArgv)[1:], nil
	}
	cfg := req.config
	var envPrefix string
	req.ProfilePolicyIdentity = requestedLaunchPolicyIdentity(req, model)
	in = launchOrderInputs(t, model.Basename, in, req, cfg, &envPrefix)
	in.RepairArgv = launchPlanInputs(req, cfg, model, "").RepairArgv
	if req.Host == config.Defaults().Host {
		// The launch's own step; it probes the port, so not with a typed host.
		in.Prepare = func(model *placement.ModelProfile, be *backendInfo, caps *detect.Capabilities) error {
			return prepareLaunchDevices(req, cfg, oneLaunchAMDHost(cfg), model, be, caps)
		}
	}
	plan, planErr := planLaunch(req, in)
	if planErr != nil || plan.Refusal != nil {
		t.Fatalf("launch %v: %+v %+v", args, planErr, plan)
	}
	if amd := host.inventory == ""; (server.StartGuard != nil) != amd || (server.PreStartCheck != nil) != amd {
		t.Fatalf("launch %v: the AMD temperature stop is not installed for AMD cards only", args)
	}
	_, _, _, startErr := startLaunchWithCUDAOOMRecoveryState(req, cfg, model, plan.Strategy, plan.Backend, plan.Caps, plan.ServerArgv, 30*time.Second, newLaunchMemoryRecovery())
	data, err := os.ReadFile(started)
	if err != nil {
		t.Fatalf("the launch started no backend: %v (%v)", err, startErr)
	}
	oneLaunchCheckCUDAEnv(t, host, started)
	return strings.Split(strings.TrimSuffix(string(data), "\n"), "\n"), server.LoadModeArgs(plan.ServerArgv)[1:]
}

// oneLaunchCheckCUDAEnv checks the CUDA variables that every run of the backend
// and its oracle got: none on the AMD cards, whose build is a HIP one.
func oneLaunchCheckCUDAEnv(t *testing.T, host oneLaunchHost, started string) {
	t.Helper()
	data, err := os.ReadFile(filepath.Join(filepath.Dir(started), "cuda"))
	if err != nil {
		t.Fatalf("neither the backend nor its oracle ran: %v", err)
	}
	for _, line := range strings.Split(strings.TrimSuffix(string(data), "\n"), "\n") {
		if amd := host.inventory == ""; (amd && line != " ") || (!amd && !strings.HasPrefix(line, "PCI_BUS_ID ")) {
			t.Errorf("CUDA_DEVICE_ORDER and CUDA_SCALE_LAUNCH_QUEUES are %q, AMD cards %v", line, amd)
		}
	}
}

// oneLaunchAMDHost is amdHostChecksFromConfig on the simulated cards' sensors.
func oneLaunchAMDHost(cfg *config.Config) amdHostChecks {
	host := amdHostChecksFromConfig(cfg)
	host.Root = amdgpuSysfsRoot
	return host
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

// oneLaunchFreePort is a port nothing listens on: a launch probes its port.
func oneLaunchFreePort(t *testing.T) int {
	t.Helper()
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()
	return l.Addr().(*net.TCPAddr).Port
}

// The launch hands planLaunch the dry run's inputs except for the fields named
// here. A new difference is a new way for the two plans to part: check it, and
// have launchOrderInputs take it, before adding it to the list.
func TestLaunchPlanInputsDifferOnlyWhereNamed(t *testing.T) {
	dry := reflect.ValueOf(dryRunPlanInputs(printPlanNote))
	in := launchPlanInputs(&launchRequest{}, &config.Config{}, &placement.ModelProfile{}, "staged")
	launch := reflect.ValueOf(in)
	var differ []string
	for i := 0; i < dry.NumField(); i++ {
		if !samePlanInput(dry.Field(i), launch.Field(i)) {
			differ = append(differ, dry.Type().Field(i).Name)
		}
	}
	// Detect: a launch does not wait for steady memory on cards it does not use
	// (TestLaunchDetectionReadsItsOwnCardsLikeTheDryRun).
	want := []string{"Policy", "Answers", "Detect", "Model", "ResolveBackend", "Config", "Staged", "Prepare", "ContainHost", "Escalate", "ListVulkanFresh"}
	slices.Sort(differ)
	slices.Sort(want)
	if !slices.Equal(differ, want) {
		t.Errorf("launchPlanInputs differs from dryRunPlanInputs in\n%v, want\n%v", differ, want)
	}
	if in.Policy != (planPolicy{Launch: true}) {
		t.Errorf("policy %+v", in.Policy)
	}
	for name, f := range map[string][2]any{
		"ContainHost":     {in.ContainHost, validateHostMemoryContainmentWaiting},
		"Escalate":        {in.Escalate, escalatePlacementFailure},
		"ListVulkanFresh": {in.ListVulkanFresh, listVulkanOutputUnderFresh},
	} {
		if reflect.ValueOf(f[0]).Pointer() != reflect.ValueOf(f[1]).Pointer() {
			t.Errorf("the launch's %s is another function", name)
		}
	}
}

// samePlanInput compares two inputs; functions are the same when their code is.
func samePlanInput(a, b reflect.Value) bool {
	switch a.Kind() {
	case reflect.Func:
		return a.Pointer() == b.Pointer()
	case reflect.Struct:
		for i := 0; i < a.NumField(); i++ {
			if !samePlanInput(a.Field(i), b.Field(i)) {
				return false
			}
		}
		return true
	}
	return a.Equal(b)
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
		lazy      bool // the argv says --lazy-mode on
		// The argv's --device of a card-subset plan, "all" where that planner
		// hands over; "general" plans with GGRUN_PLANNER=general.
		subset string
	}{
		{"nvidia/moe-ngram", amdPlanMoENgram, oneLaunchNVIDIA3, 5000, false, ""},
		{"nvidia/moe-lookup", amdPlanMoELookup, oneLaunchNVIDIA3, 600, true, ""},
		{"nvidia/dense-27b", amdPlanDense27B, oneLaunchNVIDIA24, 600, false, ""},
		{"nvidia/dense-27b/three-cards", amdPlanDense27B, oneLaunchNVIDIA3, 5000, false, ""},
		{"amd/moe-ngram", amdPlanMoENgram, oneLaunchAMD6, 600, false, "general"},
		{"amd/moe-ngram/loader-contract", amdPlanMoENgram, oneLaunchAMD6Lazy, 600, true, "general"},
		{"amd/moe-lookup", amdPlanMoELookup, oneLaunchAMD6, 5000, true, "general"},
		{"amd/dense-27b", amdPlanDense27B, oneLaunchAMD6, 600, false, ""},
		{"amd/moe-ngram/card-subset", amdPlanMoENgram, oneLaunchAMD6Lazy, 600, true, "ROCm0,ROCm1,ROCm4"},
		{"amd/moe-ngram/card-subset/less-context", amdPlanMoENgram, oneLaunchAMD6Lazy, 25370, true, "ROCm0,ROCm1,ROCm4"},
		{"amd/moe-ngram/card-subset/experts-in-ram", amdPlanMoENgram, oneLaunchAMD6Lazy, 28000, true, "ROCm4,ROCm0,ROCm1,ROCm2,ROCm3,ROCm5"},
		{"amd/moe-ngram/card-subset/general-planner", amdPlanMoENgram, oneLaunchAMD6General, 28000, true, "all"},
		{"reserved/moe-lookup", amdPlanMoELookup, oneLaunchReserved, 5000, true, "general"},
		{"reserved/dense-27b", amdPlanDense27B, oneLaunchReserved, 600, false, ""},
		{"reserved/moe-ngram/loader-contract", amdPlanMoENgram, oneLaunchReservedLazy, 600, true, "general"},
		{"reserved/moe-ngram/card-subset", amdPlanMoENgram, oneLaunchReservedLazy, 600, true, "ROCm0,ROCm1,ROCm4"},
		{"reserved/moe-ngram/card-subset/less-context", amdPlanMoENgram, oneLaunchReservedLazy, 25370, true, "ROCm0,ROCm1,ROCm4"},
		{"reserved/moe-ngram/card-subset/experts-in-ram", amdPlanMoENgram, oneLaunchReservedLazy, 28000, true, "ROCm4,ROCm0,ROCm1,ROCm2,ROCm3,ROCm5"},
		{"reserved/moe-ngram/card-subset/general-planner", amdPlanMoENgram, oneLaunchReservedGeneral, 28000, true, "all"},
	} {
		launchOrderRunCase(t, launchOrderCase{goldenPlanCase: goldenPlanCase{name: c.name}}, func(t *testing.T) {
			if c.subset == "general" {
				t.Setenv("GGRUN_PLANNER", "general")
				c.subset = ""
			}
			cfg := config.Defaults()
			path := c.model().Path
			port := oneLaunchFreePort(t)
			args := []string{path, "--port", strconv.Itoa(port)}
			// What the screen sends when nothing on it was changed; the cards are
			// the ones `ggrun tui --gpus` was opened with.
			screen := &tui.LaunchRequest{ModelPath: path, Port: port, CtxFlag: "fit", KVPlacement: "auto", SupportExpert: "auto"}
			if c.host.reserved {
				// A configured backend is for the other cards; the screen shows it.
				t.Setenv("LLM_BACKEND", "vulkan")
				screen.Backend = "auto"
			} else if c.host.inventory == "" {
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
			for from, argv := range map[string][]string{"dry run": dry, "CLI": launch, "TUI": fromTUI} {
				at := slices.Index(argv, placement.SparseLookupLazyFlag)
				if got := at >= 0 && at+1 < len(argv) && argv[at+1] == "on"; got != c.lazy {
					t.Errorf("%s: %s on is %v, want %v: %q", from, placement.SparseLookupLazyFlag, got, c.lazy, argv)
				}
				if devices := argValue(argv, "--device"); c.subset != "" && cmp.Or(devices, "all") != c.subset {
					t.Errorf("%s: --device %q, want %s: %q", from, devices, c.subset, argv)
				}
			}
			if !slices.Equal(first, launch) {
				replanned++
			} else if c.subset != "" && c.computeMB > 600 {
				t.Error("the memory admission kept the card-subset plan")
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
// plan, so a refusal of that plan is explained. The AMD cards' checks belong to
// the first plan and print once.
func TestDryRunExplainsItsSecondPlan(t *testing.T) {
	launchOrderTestEnv(t)
	launchOrderRunCase(t, launchOrderCase{goldenPlanCase: goldenPlanCase{name: "nvidia/dense-30b/second-plan"}}, func(t *testing.T) {
		oneLaunchFakeSMI(t)
		model := amdPlanDense30B()
		amd := []string{"--gpus", "amd:0,amd:1,amd:2,amd:3,amd:4,amd:5"}
		for _, c := range []struct {
			name    string
			host    oneLaunchHost
			compute int
			args    []string
			second  func() (*placement.ModelProfile, error) // what the second plan reads
			refused func(plan *launchPlan, refusal, planErr *planError) bool
		}{
			{"admission refuses it", oneLaunchNVIDIA24, 5000, nil, func() (*placement.ModelProfile, error) { return model, nil },
				func(_ *launchPlan, refusal, planErr *planError) bool { return refusal != nil && planErr == nil }},
			{"it does not plan", oneLaunchNVIDIA24, 5000, nil, func() (*placement.ModelProfile, error) { return nil, os.ErrNotExist },
				func(_ *launchPlan, _, planErr *planError) bool { return planErr != nil }},
			{"AMD cards", oneLaunchAMD6, 1000000, amd, func() (*placement.ModelProfile, error) { return model, nil },
				func(_ *launchPlan, refusal, planErr *planError) bool { return refusal != nil && planErr == nil }},
		} {
			req, in, _ := oneLaunchInputs(t, c.host, model, c.compute, append([]string{model.Path}, c.args...))
			in.AMDHost = oneLaunchAMDHost
			reads := 0
			in.Model = func(string) (*placement.ModelProfile, error) {
				if reads++; reads > 1 {
					return c.second()
				}
				return model, nil
			}
			var said []string
			stops := 0
			in.Note = func(n planNote) {
				if n.Stream == planStderr && strings.Contains(n.Text, "planning once more") {
					said = append(said, fmt.Sprintf("after %d plans", reads))
				}
				if strings.Contains(n.Text, "AMD temperature stop") {
					stops++
				}
			}
			plan, lines, refusal, planErr := planDryRun(req, in)
			plan.discardScratch()
			if reads != 2 || !c.refused(plan, refusal, planErr) {
				t.Errorf("%s: %d plans, refusal %+v, error %+v", c.name, reads, refusal, planErr)
			}
			if want := len(c.args) / 2; stops != want {
				t.Errorf("%s: %d lines on the AMD temperature stop, want %d", c.name, stops, want)
			}
			if !slices.Equal(said, []string{"after 1 plans"}) || strings.Contains(strings.Join(lines, ""), "planning once more") {
				t.Errorf("%s: the second plan was announced %q, lines %q", c.name, said, lines)
			}
		}
	})
}

// A staged model is what the server opens: a launch passes the path it staged,
// a dry run the path of the copy a launch would use.
func TestOneLaunchPlanPassesTheStagedModel(t *testing.T) {
	launchOrderTestEnv(t)
	launchOrderRunCase(t, launchOrderCase{goldenPlanCase: goldenPlanCase{name: "gpu24/staged"}}, func(t *testing.T) {
		// A table on the stage directory's own device is never copied.
		root, err := os.MkdirTemp("/dev/shm", "ggrun-stage-test-")
		if err != nil {
			t.Skipf("no second file system to stage on: %v", err)
		}
		t.Cleanup(func() { _ = os.RemoveAll(root) })
		src := t.TempDir()
		srcDev, srcErr := fileDevice(src)
		rootDev, rootErr := fileDevice(root)
		if srcErr != nil || rootErr != nil || srcDev == rootDev {
			t.Skipf("no second file system to stage on: devices %d %d, %v %v", srcDev, rootDev, srcErr, rootErr)
		}
		entry, table := filepath.Join(src, "M-00001-of-00002.gguf"), filepath.Join(src, "M-00002-of-00002.gguf")
		writeEngramGGUF(t, entry)
		writeEngramGGUF(t, table)
		ranges, err := gguf.ReadTensorRanges(table)
		if err != nil {
			t.Fatal(err)
		}
		t.Setenv("LLM_NGRAM_STAGING", config.NgramStagingAlways)
		t.Setenv("LLM_NGRAM_STAGE_DIR", root)

		plan := func(launch bool) (argv []string, staged string) {
			req, model := planLaunchFixture(t, "gpu24", "dense-small")
			req.ModelPath = entry
			for _, r := range ranges { // the second shard holds only tables
				model.SparseLookupRanges = append(model.SparseLookupRanges, placement.SparseLookupRange{Shard: filepath.Base(table), Offset: r.Offset, Bytes: r.Bytes})
			}
			in := goldenPlanInputs(t, "staged", model, goldenPlanBackend(t, ""), nil)
			in.Inventory = planLaunchSilentInventory
			if launch {
				cfg, err := config.Load()
				if err != nil {
					t.Fatal(err)
				}
				env := defaultNgramStageEnv(nil)
				env.FreeBytes = func(string) (int64, error) { return 1 << 40, nil }
				if staged, err = stageLookupTables(cfg, entry, model, false, env, func(string) {}); err != nil {
					t.Fatal(err)
				}
				var envPrefix string
				in = launchOrderInputs(t, "staged", in, req, cfg, &envPrefix)
				in.Staged = staged
			}
			p, planErr := planLaunch(req, in)
			if planErr != nil || p.Refusal != nil {
				t.Fatalf("launch=%v: %+v %+v", launch, planErr, p)
			}
			return p.ServerArgv, staged
		}
		launched, staged := plan(true)
		if !strings.HasPrefix(staged, root) || modelArg(launched) != staged {
			t.Errorf("launch: -m %q, staged %q", modelArg(launched), staged)
		}
		if dry, _ := plan(false); modelArg(dry) != staged {
			t.Errorf("dry run: -m %q, a launch staged %q", modelArg(dry), staged)
		}
	})
}

// A dry run with the card-subset planner takes the launch's re-plans with the
// saved layout results, writes nothing to them, and says once which layout it
// ends with. A second plan starts with the planner's state of a new launch.
func TestDryRunWithTheCardSubsetPlanner(t *testing.T) {
	launchOrderTestEnv(t)
	oneLaunchFakeSMI(t)
	const amd = "amd:0,amd:1,amd:2,amd:3,amd:4,amd:5"
	for _, c := range []struct {
		name      string
		computeMB int
		args      []string
		results   []placement.LayoutResult
		line      string // the one layout line, up to the reason
		plans     int
		devices   []int
		refused   bool
		cardsOnly bool
	}{
		{name: "saved result", computeMB: 600, results: []placement.LayoutResult{amdPlanLayoutResult("layer", []int{16, 8, 8, 4}, []float64{12.5, 12, 12, 12.5}, 400, 25)},
			line: "layer split on 4 of 6 cards", plans: 1, devices: []int{4, 0, 1, 2}},
		{name: "saved result refused", computeMB: 25370, results: []placement.LayoutResult{amdPlanLayoutResult("layer", []int{16, 8, 8, 4}, []float64{12.5, 12, 12, 12.5}, 400, 25)},
			line: "less context on the same cards after a memory refusal", plans: 1, devices: []int{4, 0, 1, 2}},
		{name: "experts in RAM", computeMB: 28000, line: "stay in RAM", plans: 1, devices: []int{4, 0, 1, 2, 3, 5}},
		{name: "general planner", computeMB: 28000, line: "so the general planner runs", plans: 1, cardsOnly: true},
		{name: "not its class", computeMB: 5000, args: []string{"--kv", "cpu"}, line: "the KV cache is not on the cards, so the general planner runs", plans: 1},
		{name: "planned twice", computeMB: 1000000, line: "layer split on 3 of 6 cards", plans: 2, devices: []int{0, 1, 4}, refused: true},
	} {
		launchOrderRunCase(t, launchOrderCase{goldenPlanCase: goldenPlanCase{name: c.name}}, func(t *testing.T) {
			t.Setenv("GGRUN_PLANNER", "subset")
			model, host := amdPlanMoENgram(), oneLaunchAMD6Lazy
			host.cardsOnly = c.cardsOnly
			req, in, _ := oneLaunchInputs(t, host, model, c.computeMB, append([]string{model.Path, "--gpus", amd}, c.args...))
			for _, result := range c.results {
				saveLayoutResult(t, "cache", result)
			}
			if err := os.MkdirAll("cache", 0o755); err != nil {
				t.Fatal(err)
			}
			// All but what every dry run keeps about the backend's files and the
			// model's chat template.
			records := func() map[string]string {
				files := dirContents(t, "cache")
				maps.DeleteFunc(files, func(path, _ string) bool {
					return path == "cache/arch-literals.json" || strings.HasPrefix(path, "cache/chat-templates/")
				})
				return files
			}
			before := records()
			plans, said := 0, ""
			in.Model = func(string) (*placement.ModelProfile, error) { plans++; return model, nil }
			in.Note = func(n planNote) { said += n.Text }
			stop := captureStderrForPureEnv(t)
			plan, lines, refusal, planErr := planDryRun(req, in)
			said += strings.Join(lines, "\n") + stop()
			if planErr != nil || plan.Refusal != nil || (refusal != nil) != c.refused || plans != c.plans {
				t.Fatalf("%d plans, refusal %+v, error %+v", plans, refusal, planErr)
			}
			defer plan.discardScratch()
			if n := strings.Count(said, "layout: "); n != 1 || !strings.Contains(said, c.line) || strings.Contains(said, "[planner]") {
				t.Errorf("%d layout lines, want one with %q:\n%s", n, c.line, said)
			}
			st := plan.Req.cardSubset
			if !slices.Equal(plan.Strategy.Devices, c.devices) || st.off != (c.devices == nil) {
				t.Errorf("devices %v, want %v; planner off %v", plan.Strategy.Devices, c.devices, st.off)
			}
			if c.plans == 2 && (plan.Req == req || len(st.refused) == 0) {
				t.Errorf("the second plan did not ask the planner again: %d refusals", len(st.refused))
			}
			if after := records(); !reflect.DeepEqual(before, after) {
				t.Errorf("the dry run changed the saved records:\n%v\n%v", before, after)
			}
			if copied, err := placement.LoadLayoutResults(plan.scratch.CacheDir); err != nil || len(copied) != len(c.results) {
				t.Errorf("%d layout results in the private copy, want %d: %v", len(copied), len(c.results), err)
			}
		})
	}
	// The planner that made the first plan is fixed before the admission, as in
	// a launch, so its re-plans cannot switch to the other one.
	launchOrderRunCase(t, launchOrderCase{goldenPlanCase: goldenPlanCase{name: "settled before the admission"}}, func(t *testing.T) {
		t.Setenv("GGRUN_PLANNER", "subset")
		model := amdPlanMoENgram()
		req, in, _ := oneLaunchInputs(t, oneLaunchAMD6Lazy, model, 600, []string{model.Path, "--gpus", amd, "--kv", "cpu"})
		plan, planErr := planLaunch(req, in)
		if planErr != nil || plan.Refusal != nil || req.cardSubset.off {
			t.Fatalf("plan %+v, error %+v, planner off %v", plan, planErr, req.cardSubset.off)
		}
		defer plan.discardScratch()
		if _, refusal, _ := dryRunPreflight(plan, false); refusal != nil || !req.cardSubset.off {
			t.Fatalf("refusal %+v, planner off %v", refusal, req.cardSubset.off)
		}
	})
}

func argValue(args []string, flag string) string {
	for i, a := range args {
		if a == flag && i+1 < len(args) {
			return args[i+1]
		}
	}
	return ""
}
