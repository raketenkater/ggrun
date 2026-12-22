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
		"unknown preference": edit(func(e map[string]any) { e["prefer"] = "layer" }),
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
	// The file is refused for every launch, not only for lookup-tier models.
	path := writeLocalContracts(t, "{contracts:")
	if err := checkLocalSparseLookupLoaders(b.backend(), &placement.ModelProfile{}); err == nil || !strings.Contains(err.Error(), path) {
		t.Fatalf("model without a tier: want an error naming %s, got %v", path, err)
	}
	if err := checkLocalSparseLookupLoaders(nil, nil); err == nil {
		t.Fatal("no backend: malformed file accepted")
	}
}

// A contract's preference reaches placement only for the kinds it covers and
// the build it matches; without the field the default order stays.
func TestLocalLoaderContractPreference(t *testing.T) {
	b := newLocalBuild(t)
	ngram := &placement.ModelProfile{SparseLookupBytes: 1 << 30, SparseLookupKind: "ngram"}
	e := b.entry()
	e["kinds"], e["prefer"] = []string{"ngram"}, "paged"
	path := writeLocalContracts(t, localContractsJSON(t, e))
	if err := checkLocalSparseLookupLoaders(b.backend(), ngram); err != nil {
		t.Fatalf("%s: %v", path, err)
	}
	if got, _, _ := sparseLookupCapabilityFor(b.backend(), ngram); got != placement.SparseLookupFileBacked {
		t.Fatalf("capability %q", got)
	}
	if got := sparseLookupPreferenceFor(b.backend(), ngram); got != placement.SparseLookupPaged {
		t.Fatalf("preference %q, want paged", got)
	}
	opts := placementOptionsFromRequest(&launchRequest{}, ngram, b.backend(), t.TempDir())
	if opts.SparseLookupPrefer != placement.SparseLookupPaged {
		t.Fatalf("launch options carry preference %q", opts.SparseLookupPrefer)
	}
	if got := sparseLookupPreferenceFor(b.backend(), engramModel()); got != "" {
		t.Fatalf("another table kind inherited preference %q", got)
	}
	delete(e, "prefer")
	writeLocalContracts(t, localContractsJSON(t, e))
	if got := sparseLookupPreferenceFor(b.backend(), ngram); got != "" {
		t.Fatalf("absent field gave preference %q", got)
	}
	if got := sparseLookupPreferenceFor(reviewedLazyBackend(), engramModel()); got != "" {
		t.Fatalf("a public contract changed its order: %q", got)
	}
}

// A contract for the model's table kind that is not in use is said once, with
// the reason; a file without such an entry, or none, stays silent.
func TestLocalLoaderContractNotInUseIsSaidOnce(t *testing.T) {
	ngram := &placement.ModelProfile{SparseLookupBytes: 1 << 30, SparseLookupKind: "ngram"}
	check := func(be *backendInfo, model *placement.ModelProfile) string {
		t.Helper()
		stop := captureStderrForPureEnv(t)
		err := checkLocalSparseLookupLoaders(be, model)
		if err == nil {
			err = checkLocalSparseLookupLoaders(be, model)
		}
		out := stop()
		if err != nil {
			t.Fatal(err)
		}
		return out
	}
	b := newLocalBuild(t)
	e := b.entry()
	e["kinds"] = []string{"ngram"}
	path := writeLocalContracts(t, localContractsJSON(t, e))
	if out := check(b.backend(), ngram); strings.Contains(out, "not in use") {
		t.Fatalf("a matching contract warned: %q", out)
	}
	contradicted := b.backend()
	contradicted.SparseLookupCapability, contradicted.SparseLookupEvidence = placement.SparseLookupAnonymous, "live contradiction: test"
	if out := check(contradicted, ngram); strings.Count(out, "not in use") != 1 || !strings.Contains(out, "live contradiction: test") {
		t.Fatalf("persisted contradiction: %q", out)
	}

	b = newLocalBuild(t) // the same contract, another build: only the library differs
	if err := os.WriteFile(filepath.Join(b.dir, "libllama.so.1"), []byte("rebuilt"), 0o755); err != nil {
		t.Fatal(err)
	}
	if out := check(b.backend(), engramModel()); out != "" {
		t.Fatalf("no entry for this table kind, but: %q", out)
	}
	if out := check(b.backend(), &placement.ModelProfile{}); out != "" {
		t.Fatalf("a model without tables: %q", out)
	}
	if out := check(b.backend(), ngram); strings.Count(out, "\n") != 1 || !strings.Contains(out, path) || !strings.Contains(out, b.server) || !strings.Contains(out, "planned without it") {
		t.Fatalf("rebuilt library: want one line naming the file and the backend, got %q", out)
	}
	writeLocalContracts(t, "")
	b = newLocalBuild(t)
	if out := check(b.backend(), ngram); out != "" {
		t.Fatalf("no contract file, but: %q", out)
	}
}

// A long-lived process replans: a library replaced after a first match must
// end the match, and an unlisted library in the directory is another build.
func TestLocalLoaderContractFollowsTheFilesOnDisk(t *testing.T) {
	b := newLocalBuild(t)
	writeLocalContracts(t, localContractsJSON(t, b.entry()))
	be := b.backend()
	if got, _, _ := sparseLookupCapabilityFor(be, engramModel()); got != placement.SparseLookupFileBacked {
		t.Fatalf("first match: %q", got)
	}
	if err := os.WriteFile(filepath.Join(b.dir, "libllama.so.1"), []byte("swapped"), 0o755); err != nil {
		t.Fatal(err)
	}
	if got, _, _ := sparseLookupCapabilityFor(be, engramModel()); got != placement.SparseLookupUnknown {
		t.Fatalf("library swapped after a match still matched: %q", got)
	}
	if backendReviewedLazyLoader(be) {
		t.Fatal("start scope kept the stale match")
	}

	c := newLocalBuild(t)
	writeLocalContracts(t, localContractsJSON(t, c.entry()))
	if err := os.WriteFile(filepath.Join(c.dir, "libggml-extra.so"), []byte("unlisted"), 0o755); err != nil {
		t.Fatal(err)
	}
	if got, _, _ := sparseLookupCapabilityFor(c.backend(), engramModel()); got != placement.SparseLookupUnknown {
		t.Fatalf("unlisted library in the build directory: %q", got)
	}

	// Launcher-only entry: the loader library it does not list ends the match.
	d := newLocalBuild(t)
	e := d.entry()
	e["server"] = map[string]string{"llama-server": d.sums["llama-server"]}
	writeLocalContracts(t, localContractsJSON(t, e))
	if got, _, _ := sparseLookupCapabilityFor(d.backend(), engramModel()); got != placement.SparseLookupUnknown {
		t.Fatalf("launcher-only entry matched: %q", got)
	}
}

// A listed name that is a symlink (an soname) is checked by its target's
// content and covers the target file.
func TestLocalLoaderContractSymlinkedLibrary(t *testing.T) {
	b := newLocalBuild(t)
	real := filepath.Join(b.dir, "libllama.so.1")
	if err := os.Rename(real, real+".2.3"); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink("libllama.so.1.2.3", real); err != nil {
		t.Skip("symlinks unavailable:", err)
	}
	writeLocalContracts(t, localContractsJSON(t, b.entry()))
	if got, _, _ := sparseLookupCapabilityFor(b.backend(), engramModel()); got != placement.SparseLookupFileBacked {
		t.Fatalf("symlinked library: %q", got)
	}
	if err := os.WriteFile(real+".2.3", []byte("other loader"), 0o755); err != nil {
		t.Fatal(err)
	}
	if got, _, _ := sparseLookupCapabilityFor(b.backend(), engramModel()); got != placement.SparseLookupUnknown {
		t.Fatalf("symlink target changed but still matched: %q", got)
	}
}
