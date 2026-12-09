package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/raketenkater/ggrun/pkg/placement"
)

// localBuild is a fake thin-launcher build: the loader lives in a sibling
// library, as in modern llama.cpp builds.
type localBuild struct {
	dir    string
	server string
	sums   map[string]string
}

func newLocalBuild(t *testing.T) localBuild {
	t.Helper()
	dir := t.TempDir()
	b := localBuild{dir: dir, server: filepath.Join(dir, "llama-server"), sums: map[string]string{}}
	for name, content := range map[string]string{
		"llama-server": "launcher", "libllama.so.1": "loader", "llama-fit-params": "fit launcher", "libfit-impl.so": "fit impl",
	} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(content), 0o755); err != nil {
			t.Fatal(err)
		}
		sum := sha256.Sum256([]byte(content))
		b.sums[name] = hex.EncodeToString(sum[:])
	}
	return b
}

func (b localBuild) backend() *backendInfo {
	// An unreviewed commit: only a local contract can cover it.
	return &backendInfo{Path: b.server, Identity: "local-test", Help: reviewedLazyHelp, Version: "version: 1 (build 1, commit 0123abcd)"}
}

func (b localBuild) entry() map[string]any {
	return map[string]any{
		"id":        "lab-lazy-test/v1",
		"server":    map[string]string{"llama-server": b.sums["llama-server"], "libllama.so.1": b.sums["libllama.so.1"]},
		"fit":       map[string]string{"llama-fit-params": b.sums["llama-fit-params"], "libfit-impl.so": b.sums["libfit-impl.so"]},
		"kinds":     []string{"engram"},
		"platforms": []string{runtime.GOOS},
		"flag":      placement.SparseLookupLazyFlag,
		"oracle":    string(sparseLookupOracleInclusiveV1),
		"review":    "test review",
	}
}

// writeLocalContracts points the config directory at a fresh temp dir and
// writes the contract file there; it returns the file path.
func writeLocalContracts(t *testing.T, content string) string {
	t.Helper()
	cfgDir := t.TempDir()
	t.Setenv("LLM_CONFIG", filepath.Join(cfgDir, "config"))
	path := filepath.Join(cfgDir, localSparseLookupLoadersFile)
	if content != "" {
		if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return path
}

func localContractsJSON(t *testing.T, entries ...map[string]any) string {
	t.Helper()
	data, err := json.Marshal(map[string]any{"version": 1, "contracts": entries})
	if err != nil {
		t.Fatal(err)
	}
	return string(data)
}

func TestLocalLoaderContractMatchingBuildIsFileBacked(t *testing.T) {
	b := newLocalBuild(t)
	path := writeLocalContracts(t, localContractsJSON(t, b.entry()))
	be := b.backend()
	if err := checkLocalSparseLookupLoaders(be, engramModel()); err != nil {
		t.Fatal(err)
	}
	got, evidence, flag := sparseLookupCapabilityFor(be, engramModel())
	if got != placement.SparseLookupFileBacked || flag != placement.SparseLookupLazyFlag ||
		!strings.Contains(evidence, "lab-lazy-test/v1") || !strings.Contains(evidence, path) {
		t.Fatalf("matching local contract: %q flag %q (%s)", got, flag, evidence)
	}
	if oracle := sparseLookupOracleFor(be, engramModel()); oracle != sparseLookupOracleInclusiveV1 {
		t.Fatalf("oracle accounting: %q", oracle)
	}
	// The start-time scope must agree with the plan.
	if !backendReviewedLazyLoader(be) || !argsLazySparseLookup(be, []string{"-m", "x.gguf", "--lazy-mode", "on"}) {
		t.Fatal("start scope does not see the local contract")
	}
	// Reached through a symlink, as a .bin entry, the resolved build matches.
	link := filepath.Join(t.TempDir(), "llama-server-vulkan")
	if err := os.Symlink(b.server, link); err != nil {
		t.Skip("symlinks unavailable:", err)
	}
	viaLink := b.backend()
	viaLink.Path = link
	if got, _, _ := sparseLookupCapabilityFor(viaLink, engramModel()); got != placement.SparseLookupFileBacked {
		t.Fatalf("symlinked backend path: %q", got)
	}
}

func TestLocalLoaderContractOtherBuildUnchanged(t *testing.T) {
	b := newLocalBuild(t)
	writeLocalContracts(t, localContractsJSON(t, b.entry()))
	// Same launcher, rebuilt loader library: the launcher hash alone must not match.
	if err := os.WriteFile(filepath.Join(b.dir, "libllama.so.1"), []byte("another diff"), 0o755); err != nil {
		t.Fatal(err)
	}
	be := b.backend()
	if got, evidence, _ := sparseLookupCapabilityFor(be, engramModel()); got != placement.SparseLookupUnknown || !strings.Contains(evidence, "no reviewed lazy-loader contract") {
		t.Fatalf("rebuilt library matched: %q (%s)", got, evidence)
	}
	if backendReviewedLazyLoader(be) || argsLazySparseLookup(be, []string{"--lazy-mode", "on"}) {
		t.Fatal("start scope trusted a non-matching build")
	}
	if oracle := sparseLookupOracleFor(be, engramModel()); oracle != sparseLookupOracleUnknown {
		t.Fatalf("oracle for a non-matching build: %q", oracle)
	}

	// An entry that does not list the resolved server binary covers nothing.
	c := newLocalBuild(t)
	e := c.entry()
	e["server"] = map[string]string{"libllama.so.1": c.sums["libllama.so.1"]}
	writeLocalContracts(t, localContractsJSON(t, e))
	if got, _, _ := sparseLookupCapabilityFor(c.backend(), engramModel()); got != placement.SparseLookupUnknown {
		t.Fatalf("entry without the server binary matched: %q", got)
	}

	// Another table kind and another platform stay uncovered.
	d := newLocalBuild(t)
	writeLocalContracts(t, localContractsJSON(t, d.entry()))
	other := engramModel()
	other.SparseLookupKind = "synthetic-rowtable"
	if got, _, _ := sparseLookupCapabilityFor(d.backend(), other); got != placement.SparseLookupUnknown {
		t.Fatalf("other kind inherited the local contract: %q", got)
	}
	if c, _ := sparseLookupLoaderFor(d.backend(), "engram", "plan9"); c != nil {
		t.Fatal("local contract matched an uncovered platform")
	}

	// No contract file: no change and no error.
	writeLocalContracts(t, "")
	if err := checkLocalSparseLookupLoaders(d.backend(), engramModel()); err != nil {
		t.Fatal(err)
	}
	if got, _, _ := sparseLookupCapabilityFor(d.backend(), engramModel()); got != placement.SparseLookupUnknown {
		t.Fatalf("no file: %q", got)
	}
}

// The oracle accounting belongs to the fit tool: without its hashes matching,
// the loader contract still applies but the Host row is used as reported.
func TestLocalLoaderContractOracleNeedsMatchingFitTool(t *testing.T) {
	b := newLocalBuild(t)
	writeLocalContracts(t, localContractsJSON(t, b.entry()))
	if err := os.WriteFile(filepath.Join(b.dir, "libfit-impl.so"), []byte("other fit"), 0o755); err != nil {
		t.Fatal(err)
	}
	be := b.backend()
	if got, _, _ := sparseLookupCapabilityFor(be, engramModel()); got != placement.SparseLookupFileBacked {
		t.Fatalf("loader contract lost with the fit tool: %q", got)
	}
	if oracle := sparseLookupOracleFor(be, engramModel()); oracle != sparseLookupOracleUnknown {
		t.Fatalf("mismatched fit tool kept its accounting: %q", oracle)
	}

	c := newLocalBuild(t)
	e := c.entry()
	delete(e, "fit")
	e["oracle"] = string(sparseLookupOracleUnknown)
	writeLocalContracts(t, localContractsJSON(t, e))
	if oracle := sparseLookupOracleFor(c.backend(), engramModel()); oracle != sparseLookupOracleUnknown {
		t.Fatalf("entry without fit hashes: %q", oracle)
	}
}

func TestLocalLoaderContractMalformedFileIsRefused(t *testing.T) {
	b := newLocalBuild(t)
	edit := func(f func(map[string]any)) string {
		e := b.entry()
		f(e)
		return localContractsJSON(t, e)
	}
	for name, content := range map[string]string{
		"not json":           "{contracts:",
		"trailing data":      localContractsJSON(t, b.entry()) + " {}",
		"unknown field":      edit(func(e map[string]any) { e["commit"] = "0123abcd" }),
		"wrong version":      strings.Replace(localContractsJSON(t, b.entry()), `"version":1`, `"version":2`, 1),
		"empty id":           edit(func(e map[string]any) { e["id"] = " " }),
		"public id":          edit(func(e map[string]any) { e["id"] = reviewedSparseLookupLoaders[0].ID }),
		"duplicate id":       localContractsJSON(t, b.entry(), b.entry()),
		"no server files":    edit(func(e map[string]any) { e["server"] = map[string]string{} }),
		"bad digest":         edit(func(e map[string]any) { e["server"] = map[string]string{"llama-server": "abc"} }),
		"path in name":       edit(func(e map[string]any) { e["server"] = map[string]string{"../llama-server": b.sums["llama-server"]} }),
		"fit without tool":   edit(func(e map[string]any) { e["fit"] = map[string]string{"libfit-impl.so": b.sums["libfit-impl.so"]} }),
		"no kinds":           edit(func(e map[string]any) { e["kinds"] = []string{} }),
		"no platforms":       edit(func(e map[string]any) { e["platforms"] = []string{""} }),
		"wrong flag":         edit(func(e map[string]any) { e["flag"] = "--no-mmap" }),
		"unknown oracle":     edit(func(e map[string]any) { e["oracle"] = "host-row-guess/v9" }),
		"oracle without fit": edit(func(e map[string]any) { delete(e, "fit") }),
		"empty review":       edit(func(e map[string]any) { e["review"] = "" }),
	} {
		path := writeLocalContracts(t, content)
		be := b.backend()
		err := checkLocalSparseLookupLoaders(be, engramModel())
		if err == nil || !strings.Contains(err.Error(), path) {
			t.Errorf("%s: want an error naming %s, got %v", name, path, err)
			continue
		}
		got, evidence, _ := sparseLookupCapabilityFor(be, engramModel())
		if got != placement.SparseLookupUnknown || !strings.Contains(evidence, path) {
			t.Errorf("%s: malformed file gave %q (%s)", name, got, evidence)
		}
	}
	// A model without a lookup tier is not refused over the file.
	writeLocalContracts(t, "{contracts:")
	if err := checkLocalSparseLookupLoaders(b.backend(), &placement.ModelProfile{}); err != nil {
		t.Fatalf("model without a tier refused: %v", err)
	}
}
