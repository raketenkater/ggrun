package main

import (
	"errors"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"strings"
	"testing"

	"github.com/raketenkater/ggrun/pkg/detect"
)

// Every command that can start a backend does it behind the temperature stop,
// or is listed here with the reason why it needs none.
func TestEveryStartingCommandHasTheAMDStop(t *testing.T) {
	exempt := map[string]string{
		"cmdFreeToken": "accepts NVIDIA GPUs only",
		"cmdSupport":   "its helper runs on the CPU",
		"cmdDryRun":    "its memory preflight loads no model (configForPreflight.DryRun)",
	}
	files, err := parser.ParseDir(token.NewFileSet(), ".", func(f os.FileInfo) bool { return !strings.HasSuffix(f.Name(), "_test.go") }, 0)
	if err != nil {
		t.Fatal(err)
	}
	const planned = "planLaunch(launchPlanInputs)"
	uses, guarded := map[string][]string{}, map[string]bool{}
	for _, file := range files["main"].Files {
		for _, decl := range file.Decls {
			fn, ok := decl.(*ast.FuncDecl)
			if !ok || fn.Body == nil {
				continue
			}
			name := fn.Name.Name
			ast.Inspect(fn.Body, func(n ast.Node) bool {
				switch n := n.(type) {
				case *ast.CallExpr:
					// A launch installs the stop while it plans: prepareLaunchDevices,
					// which launchPlanInputs puts into the inputs
					// (TestLaunchPlanInputsInstallTheAMDStop).
					if fn, ok := n.Fun.(*ast.Ident); ok && fn.Name == "planLaunch" && len(n.Args) == 2 {
						if in, ok := n.Args[1].(*ast.CallExpr); ok {
							if fn, ok := in.Fun.(*ast.Ident); ok && fn.Name == "launchPlanInputs" {
								uses[name] = append(uses[name], planned)
							}
						}
					}
				case *ast.SelectorExpr:
					if pkg, ok := n.X.(*ast.Ident); ok {
						uses[name] = append(uses[name], pkg.Name+"."+n.Sel.Name)
					}
					uses[name] = append(uses[name], n.Sel.Name)
				case *ast.Ident:
					uses[name] = append(uses[name], n.Name)
				}
				return true
			})
		}
	}
	const start = "a backend start"
	for name, used := range uses {
		for _, u := range used {
			switch {
			case strings.HasPrefix(u, "server.StartWithTimeout"), u == "placement.ProbeKVViaVRAMDelta", u == "advisor.Runner":
				uses[name] = append(uses[name], start)
			case u == "installAMDGuard", u == "amdKVProbeRefusal", u == planned:
				guarded[name] = true
			}
		}
	}
	delete(uses, "main") // also a common local name; the walk starts at the commands
	// unguarded is a call path from fn to a backend start that passes no guard.
	var unguarded func(fn string, seen map[string]bool) []string
	unguarded = func(fn string, seen map[string]bool) []string {
		if seen[fn] || guarded[fn] {
			return nil
		}
		seen[fn] = true
		for _, u := range uses[fn] {
			if u == start {
				return []string{fn}
			}
			if _, ours := uses[u]; ours {
				if path := unguarded(u, seen); path != nil {
					return append([]string{fn}, path...)
				}
			}
		}
		return nil
	}
	for name := range uses {
		if !strings.HasPrefix(name, "cmd") {
			continue
		}
		path := unguarded(name, map[string]bool{})
		if _, ok := exempt[name]; path != nil && !ok {
			t.Errorf("%s starts a backend without installAMDGuard: %s", name, strings.Join(path, " > "))
		}
	}
	for _, name := range []string{"cmdLaunch", "cmdDaemon", "runSpecTest", "cmdMemoryProbe", "cmdKVProbe"} {
		if !guarded[name] {
			t.Errorf("%s has no AMD guard", name)
		}
	}
	// A launch's plan inputs come from dryRunPlanInputs, so only the dry run
	// itself adds the dry run's checks.
	if dryRunPlanInputs(nil).AMDHost != nil || !strings.Contains(strings.Join(uses["cmdDryRun"], " "), "AMDHost") {
		t.Error("the AMD checks of the dry run belong into cmdDryRun")
	}
}

func TestKVProbeRefusesAMDGPUs(t *testing.T) {
	if err := amdKVProbeRefusal(vulkaninfoMI50Caps(2)); err == nil || !strings.Contains(err.Error(), "temperature stop") {
		t.Errorf("AMD GPUs: %v", err)
	}
	for _, caps := range []*detect.Capabilities{synthTwoNVIDIA(), {}} {
		if err := amdKVProbeRefusal(caps); err != nil {
			t.Errorf("no AMD GPU: %v", err)
		}
	}
}

// One failed read is repeated, a hung or final one is not.
func TestAMDPersist(t *testing.T) {
	bad := &amdUnreadableError{PCI: "card", Path: "temp2_input", Err: errors.New("busy")}
	hung := &amdUnreadableError{PCI: "card", Path: "temp2_input", Err: errAMDNoAnswer}
	other := errors.New("no usable stop value")
	for _, tc := range []struct {
		name  string
		errs  []error
		want  error
		calls int
	}{
		{"readable", []error{nil}, nil, 1},
		{"one bad read", []error{bad, nil}, nil, 2},
		{"two bad reads", []error{bad, bad, nil}, bad, 2},
		{"hung", []error{hung, nil}, hung, 1},
		{"not a read error", []error{other, nil}, other, 1},
	} {
		calls := 0
		asleep, err := amdPersist(t.TempDir(), "card", func() error { calls++; return tc.errs[calls-1] })
		if asleep || err != tc.want || calls != tc.calls {
			t.Errorf("%s: asleep %v, %v after %d reads", tc.name, asleep, err, calls)
		}
	}
}
