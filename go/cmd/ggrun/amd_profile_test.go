package main

import (
	"bytes"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/raketenkater/ggrun/pkg/amdprofile"
	"github.com/raketenkater/ggrun/pkg/detect"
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
// selection), CPU-only, ROCm, Windows and the off switch never do.
func TestAMDComputeProfileGate(t *testing.T) {
	vulkan := &backendInfo{Dialect: "vulkan"}
	rocm := amdVulkanSelection("0000:19:00.0")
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
		"vulkan amd":        {"linux", true, "", amdVulkanSelection("0000:19:00.0", "0000:1a:00.0"), vulkan, "0000:19:00.0,0000:1a:00.0", false},
		"switch on":         {"linux", true, "1", amdVulkanSelection("0000:19:00.0"), vulkan, "0000:19:00.0", false},
		"no selection":      {"linux", true, "", &launchRequest{}, vulkan, "", false},
		"nil request":       {"linux", true, "", nil, vulkan, "", false},
		"rocm":              {"linux", true, "", rocm, &backendInfo{Dialect: "rocm"}, "", false},
		"gate off":          {"linux", false, "", amdVulkanSelection("0000:19:00.0"), vulkan, "", false},
		"windows":           {"windows", true, "", amdVulkanSelection("0000:19:00.0"), vulkan, "", false},
		"switch off":        {"linux", true, "0", amdVulkanSelection("0000:19:00.0"), vulkan, "", true},
		"switch off (word)": {"linux", true, "off", amdVulkanSelection("0000:19:00.0"), vulkan, "", true},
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

const amdProfilesDefault = " 0 BOOTUP_DEFAULT*:\n 1 3D_FULL_SCREEN :\n 5        COMPUTE :\n 6         CUSTOM :\n"

// markerSysfs writes like the kernel for COMPUTE: the marker moves to it.
func markerSysfs(root string) amdprofile.Sysfs {
	return amdprofile.Sysfs{Root: root, Write: func(path, value string) error {
		if filepath.Base(path) == amdprofile.ProfileFile && value == "5" {
			return os.WriteFile(path, []byte(" 0 BOOTUP_DEFAULT :\n 5        COMPUTE*:\n"), 0o644)
		}
		return os.WriteFile(path, []byte(value), 0o644)
	}}
}

func TestApplyAMDComputeProfileLogsAndHolds(t *testing.T) {
	root := t.TempDir()
	fakeAMDCard(t, root, "0000:19:00.0", "auto\n", amdProfilesDefault)
	fakeAMDCard(t, root, "0000:1a:00.0", "manual\n", " 0 BOOTUP_DEFAULT :\n 5        COMPUTE*:\n")
	s := markerSysfs(root)
	var held []amdprofile.Card
	var log bytes.Buffer
	applyAMDComputeProfile(s, []string{"0000:19:00.0", "0000:1a:00.0"}, &log, func(c []amdprofile.Card) error { held = c; return nil })
	if len(held) != 1 || held[0].Address != "0000:19:00.0" || held[0].PrevName != "BOOTUP_DEFAULT" {
		t.Fatalf("held %+v", held)
	}
	out := log.String()
	for _, want := range []string{
		"0000:19:00.0 set to COMPUTE (was BOOTUP_DEFAULT at level auto); restored to that when ggrun stops",
		"0000:1a:00.0: COMPUTE is already active; left as is, and not restored by ggrun",
	} {
		if !strings.Contains(out, want) {
			t.Fatalf("log lacks %q:\n%s", want, out)
		}
	}
}

func TestApplyAMDComputeProfileNotWritableIsOneLine(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("root ignores file modes")
	}
	root := t.TempDir()
	for _, a := range []string{"0000:19:00.0", "0000:1a:00.0"} {
		fakeAMDCard(t, root, a, "auto\n", amdProfilesDefault)
		for _, f := range []string{amdprofile.LevelFile, amdprofile.ProfileFile} {
			if err := os.Chmod(filepath.Join(root, a, f), 0o444); err != nil {
				t.Fatal(err)
			}
		}
	}
	var log bytes.Buffer
	called := false
	applyAMDComputeProfile(amdprofile.Sysfs{Root: root}, []string{"0000:19:00.0", "0000:1a:00.0"}, &log, func([]amdprofile.Card) error { called = true; return nil })
	if called {
		t.Fatal("guardian started with nothing held")
	}
	lines := strings.Split(strings.TrimSpace(log.String()), "\n")
	if len(lines) != 1 || !strings.Contains(lines[0], "0000:19:00.0, 0000:1a:00.0") || !strings.Contains(lines[0], "udev rule") || !strings.Contains(lines[0], amdComputeProfileEnv+"=0") {
		t.Fatalf("want one actionable line, got:\n%s", log.String())
	}
}

func TestApplyAMDComputeProfileHoldFailureSaysNotKept(t *testing.T) {
	root := t.TempDir()
	fakeAMDCard(t, root, "0000:19:00.0", "auto\n", amdProfilesDefault)
	var log bytes.Buffer
	applyAMDComputeProfile(markerSysfs(root), []string{"0000:19:00.0"}, &log, func([]amdprofile.Card) error { return errors.New("no guardian; the previous state was put back") })
	if out := log.String(); !strings.Contains(out, "not kept: no guardian") || strings.Contains(out, "set to COMPUTE") {
		t.Fatalf("log:\n%s", out)
	}
}

// Invariant: cmdLaunch has one call, after the AMD selection is resolved (it
// needs the dialect and the addresses) and before any backend starts.
func TestAMDComputeProfileSingleLaunchCallSite(t *testing.T) {
	src, err := os.ReadFile("main.go")
	if err != nil {
		t.Fatal(err)
	}
	s := string(src)
	if n := strings.Count(s, "holdAMDComputeProfile("); n != 1 {
		t.Fatalf("%d call sites, want 1", n)
	}
	launch := s[strings.Index(s, "func cmdLaunch("):]
	launch = launch[:strings.Index(launch, "\nfunc ")]
	call := strings.Index(launch, "holdAMDComputeProfile(")
	sel := strings.Index(launch, "applyVendorSelection(")
	start := strings.Index(launch, "startLaunchWithCUDAOOMRecoveryState(")
	if call < 0 || sel < 0 || start < 0 || !(sel < call && call < start) {
		t.Fatalf("order: selection %d, call %d, first start %d", sel, call, start)
	}
}
