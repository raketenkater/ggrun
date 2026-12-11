package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/raketenkater/ggrun/pkg/config"
	"github.com/raketenkater/ggrun/pkg/detect"
	"github.com/raketenkater/ggrun/pkg/gguf"
	"github.com/raketenkater/ggrun/pkg/placement"
)

// ngramFixture is a three-shard model in src whose shard 3 holds only the
// lookup table, and a stage root in its own directory. Devices, file-system
// type, free space and the probe are injected: everything under t.TempDir()
// is one real device.
type ngramFixture struct {
	src, root string
	shards    []string
	srcDev    uint64
	fuse      bool
	free      int64
	probe     func(string, int64) (time.Duration, error)
	probes    int
}

func newNgramFixture(t *testing.T) *ngramFixture {
	t.Helper()
	base := t.TempDir()
	f := &ngramFixture{src: filepath.Join(base, "src"), root: filepath.Join(base, "stage"), srcDev: 2, free: 1 << 40}
	if err := os.MkdirAll(f.src, 0o755); err != nil {
		t.Fatal(err)
	}
	for i, body := range []string{"weights-1", "weights-2", "the lookup table bytes"} {
		path := filepath.Join(f.src, "M-0000"+string(rune('1'+i))+"-of-00003.gguf")
		if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
		f.shards = append(f.shards, path)
	}
	old := time.Date(2026, 11, 13, 17, 49, 0, 123456789, time.UTC)
	if err := os.Chtimes(f.shards[2], old, old); err != nil {
		t.Fatal(err)
	}
	f.probe = func(string, int64) (time.Duration, error) {
		t.Fatal("the probe must not run here")
		return 0, nil
	}
	return f
}

func (f *ngramFixture) env() ngramStageEnv {
	return ngramStageEnv{
		Device: func(path string) (uint64, error) {
			if strings.HasPrefix(path, f.src) {
				return f.srcDev, nil
			}
			return 1, nil
		},
		IsFUSE:    func(path string) bool { return f.fuse && strings.HasPrefix(path, f.src) },
		FreeBytes: func(string) (int64, error) { return f.free, nil },
		Probe: func(p string, n int64) (time.Duration, error) {
			f.probes++
			return f.probe(p, n)
		},
		ReadRanges: func(path string) ([]gguf.TensorRange, error) {
			switch filepath.Base(path) {
			case "M-00001-of-00003.gguf":
				return nil, nil // split metadata only
			case "M-00002-of-00003.gguf":
				return []gguf.TensorRange{{Name: "blk.0.ffn_down.weight", Offset: 64, Bytes: 10}}, nil
			default:
				return []gguf.TensorRange{{Name: "per_layer_token_embd.weight", Offset: 64, Bytes: 10}}, nil
			}
		},
		Timeout: time.Second,
	}
}

func (f *ngramFixture) plan(t *testing.T, mode string) *ngramStagePlan {
	t.Helper()
	plan, err := planNgramStaging(mode, f.root, f.shards[0], nil, f.env())
	if err != nil {
		t.Fatal(err)
	}
	return plan
}

// staged is the table shard's path in the stage directory.
func (f *ngramFixture) staged() string {
	plan, err := planNgramStaging(config.NgramStagingAlways, f.root, f.shards[0], nil, f.env())
	if err != nil {
		panic(err)
	}
	return filepath.Join(plan.Dir, "M-00003-of-00003.gguf")
}

func actionOf(plan *ngramStagePlan, i int) string { return plan.Shards[i].Action }

func TestNgramStagingFreshCopyBuildsTheStageDirectory(t *testing.T) {
	f := newNgramFixture(t)
	plan := f.plan(t, config.NgramStagingAlways)
	if actionOf(plan, 2) != ngramActionCopy || actionOf(plan, 0) != ngramActionLink || actionOf(plan, 1) != ngramActionLink {
		t.Fatalf("actions: %+v", plan.Shards)
	}
	if _, err := os.Stat(f.root); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("planning wrote the stage root: %v", err)
	}
	dir := plan.Dir
	if filepath.Dir(dir) != f.root || !strings.HasPrefix(filepath.Base(dir), "M-") || len(filepath.Base(dir)) != len("M-")+8 {
		t.Fatalf("stage dir %q is not <root>/<model>-<source hash>", dir)
	}
	if plan.Entry != filepath.Join(dir, "M-00001-of-00003.gguf") || plan.CopyBytes != int64(len("the lookup table bytes")) {
		t.Fatalf("entry %q copy %d", plan.Entry, plan.CopyBytes)
	}
	if err := applyNgramStaging(plan, f.env()); err != nil {
		t.Fatal(err)
	}
	copied := filepath.Join(dir, "M-00003-of-00003.gguf")
	st, err := os.Lstat(copied)
	if err != nil || !st.Mode().IsRegular() {
		t.Fatalf("table shard is not a real file: %v %v", st, err)
	}
	if data, _ := os.ReadFile(copied); string(data) != "the lookup table bytes" {
		t.Fatalf("copied bytes %q", data)
	}
	src, _ := os.Stat(f.shards[2])
	if !st.ModTime().Equal(src.ModTime()) {
		t.Fatalf("copy mtime %v, source %v", st.ModTime(), src.ModTime())
	}
	for i := 0; i < 2; i++ {
		dest, err := os.Readlink(filepath.Join(dir, filepath.Base(f.shards[i])))
		if err != nil || dest != f.shards[i] {
			t.Fatalf("shard %d link: %q %v", i+1, dest, err)
		}
	}
	if _, err := os.Stat(copied + ngramStageMarkerSuffix); err != nil {
		t.Fatalf("no marker after a verified copy: %v", err)
	}
	if _, err := os.Stat(copied + ngramStagePartial); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("partial file left behind: %v", err)
	}
}

func TestNgramStagingReusesAValidMarker(t *testing.T) {
	f := newNgramFixture(t)
	if err := applyNgramStaging(f.plan(t, config.NgramStagingAlways), f.env()); err != nil {
		t.Fatal(err)
	}
	copied := f.staged()
	before, _ := os.Stat(copied)
	plan := f.plan(t, config.NgramStagingAlways)
	if actionOf(plan, 2) != ngramActionReuse || plan.CopyBytes != 0 || plan.Entry == "" {
		t.Fatalf("not reused: %+v copy %d entry %q", plan.Shards[2], plan.CopyBytes, plan.Entry)
	}
	if err := applyNgramStaging(plan, f.env()); err != nil {
		t.Fatal(err)
	}
	after, _ := os.Stat(copied)
	if !os.SameFile(before, after) {
		t.Fatal("a reused copy was rewritten")
	}
}

func TestNgramStagingRecopiesAStaleSource(t *testing.T) {
	for _, change := range []string{"size", "mtime"} {
		t.Run(change, func(t *testing.T) {
			f := newNgramFixture(t)
			if err := applyNgramStaging(f.plan(t, config.NgramStagingAlways), f.env()); err != nil {
				t.Fatal(err)
			}
			if change == "size" {
				st, _ := os.Stat(f.shards[2])
				if err := os.WriteFile(f.shards[2], []byte("a longer lookup table, re-downloaded"), 0o644); err != nil {
					t.Fatal(err)
				}
				if err := os.Chtimes(f.shards[2], st.ModTime(), st.ModTime()); err != nil {
					t.Fatal(err)
				}
			} else {
				later := time.Date(2026, 12, 1, 0, 0, 0, 0, time.UTC)
				if err := os.Chtimes(f.shards[2], later, later); err != nil {
					t.Fatal(err)
				}
			}
			plan := f.plan(t, config.NgramStagingAlways)
			if actionOf(plan, 2) != ngramActionCopy {
				t.Fatalf("stale copy not re-copied: %+v", plan.Shards[2])
			}
			if err := applyNgramStaging(plan, f.env()); err != nil {
				t.Fatal(err)
			}
			want, _ := os.ReadFile(f.shards[2])
			got, _ := os.ReadFile(f.staged())
			if !bytes.Equal(got, want) {
				t.Fatalf("staged %q, source %q", got, want)
			}
			if again := f.plan(t, config.NgramStagingAlways); actionOf(again, 2) != ngramActionReuse {
				t.Fatalf("fresh marker not valid: %+v", again.Shards[2])
			}
		})
	}
}

func TestNgramStagingRefusesTooLittleFreeSpace(t *testing.T) {
	f := newNgramFixture(t)
	f.free = 100 << 20
	_, err := planNgramStaging(config.NgramStagingAlways, f.root, f.shards[0], nil, f.env())
	if err == nil {
		t.Fatal("staging accepted a disk without room")
	}
	for _, want := range []string{"needs 1.0 GiB", "only 100.0 MiB is free", f.root} {
		if !strings.Contains(err.Error(), want) {
			t.Fatalf("refusal %q lacks %q", err, want)
		}
	}
}

func TestNgramStagingAlwaysStagesAFUSESourceWithoutProbing(t *testing.T) {
	f := newNgramFixture(t)
	f.fuse = true
	plan := f.plan(t, config.NgramStagingAuto)
	if actionOf(plan, 2) != ngramActionCopy || !strings.Contains(plan.Shards[2].Reason, "FUSE") {
		t.Fatalf("FUSE source not staged: %+v", plan.Shards[2])
	}
	if f.probes != 0 {
		t.Fatal("a FUSE source was probed")
	}
}

func TestNgramStagingFUSEReadsRunUnderADeadline(t *testing.T) {
	f := newNgramFixture(t)
	f.fuse = true
	env := f.env()
	env.Timeout = 50 * time.Millisecond
	block := make(chan struct{})
	defer close(block)
	env.ReadRanges = func(string) ([]gguf.TensorRange, error) {
		<-block
		return nil, nil
	}
	_, err := planNgramStaging(config.NgramStagingAuto, f.root, f.shards[0], nil, env)
	if err == nil || !strings.Contains(err.Error(), "did not finish within") {
		t.Fatalf("a hanging FUSE read was not cut off: %v", err)
	}
}

func TestNgramStagingSameDeviceShardCountsAsStaged(t *testing.T) {
	f := newNgramFixture(t)
	f.srcDev = 1 // the stage root's device
	plan := f.plan(t, config.NgramStagingAlways)
	if actionOf(plan, 2) != ngramActionInPlace || plan.Entry != "" || plan.CopyBytes != 0 {
		t.Fatalf("same-device shard staged again: %+v entry %q", plan.Shards[2], plan.Entry)
	}
	if !strings.Contains(strings.Join(plan.lines(true), "\n"), "in place, already staged (same device") {
		t.Fatalf("decision lines: %q", plan.lines(true))
	}
}

func TestNgramStagingAutoProbeDecides(t *testing.T) {
	f := newNgramFixture(t)
	f.probe = func(string, int64) (time.Duration, error) { return 100 * time.Microsecond, nil }
	if plan := f.plan(t, config.NgramStagingAuto); actionOf(plan, 2) != ngramActionInPlace || plan.Entry != "" {
		t.Fatalf("fast source staged: %+v", plan.Shards[2])
	}
	f.probe = func(string, int64) (time.Duration, error) { return 9 * time.Millisecond, nil }
	if plan := f.plan(t, config.NgramStagingAuto); actionOf(plan, 2) != ngramActionCopy || plan.Entry == "" {
		t.Fatalf("slow source read in place: %+v", plan.Shards[2])
	}
	if f.probes != 2 {
		t.Fatalf("probes %d", f.probes)
	}
}

func TestNgramStagingLeavesAMixedShardInPlace(t *testing.T) {
	f := newNgramFixture(t)
	env := f.env()
	env.ReadRanges = func(string) ([]gguf.TensorRange, error) {
		return []gguf.TensorRange{{Name: "per_layer_token_embd.weight", Offset: 0, Bytes: 5}, {Name: "blk.0.attn_q.weight", Offset: 5, Bytes: 5}}, nil
	}
	plan, err := planNgramStaging(config.NgramStagingAlways, f.root, f.shards[0], nil, env)
	if err != nil || plan.Entry != "" || plan.CopyBytes != 0 {
		t.Fatalf("mixed shard staged: %+v %v", plan, err)
	}
}

func TestNgramStagingUsesTheParsersSparseRanges(t *testing.T) {
	f := newNgramFixture(t)
	env := f.env()
	env.ReadRanges = func(path string) ([]gguf.TensorRange, error) {
		if filepath.Base(path) == "M-00003-of-00003.gguf" {
			return []gguf.TensorRange{{Name: "blk.1.engram_embd.weight", Offset: 64, Bytes: 10}}, nil
		}
		return nil, nil
	}
	sparse := []placement.SparseLookupRange{{Shard: "M-00003-of-00003.gguf", Offset: 64, Bytes: 10}}
	plan, err := planNgramStaging(config.NgramStagingAlways, f.root, f.shards[0], sparse, env)
	if err != nil || actionOf(plan, 2) != ngramActionCopy {
		t.Fatalf("adapter table not staged: %+v %v", plan, err)
	}
}

// Off (the default) reads nothing and leaves the argv as it was.
func TestNgramStagingOffLeavesTheArgvUnchanged(t *testing.T) {
	panicEnv := ngramStageEnv{
		Device:     func(string) (uint64, error) { panic("read with staging off") },
		IsFUSE:     func(string) bool { panic("read with staging off") },
		ReadRanges: func(string) ([]gguf.TensorRange, error) { panic("read with staging off") },
	}
	cfg := &config.Config{CacheDir: t.TempDir(), NgramStaging: config.NgramStagingOff}
	var lines []string
	staged, err := stageLookupTables(cfg, "/models/M-00001-of-00003.gguf", nil, false, panicEnv, func(l string) { lines = append(lines, l) })
	if err != nil || staged != "" || len(lines) != 0 {
		t.Fatalf("off: %q %v %q", staged, err, lines)
	}

	req := &launchRequest{ModelPath: "/models/M-00001-of-00003.gguf", CtxFlag: "fit", Parallel: 1, ParallelSet: true}
	be := &backendInfo{Path: "/x/llama-server", Identity: "test"}
	strategy := func() *placement.Strategy {
		return &placement.Strategy{Type: placement.SingleGPU, ContextSize: 8192, Parallel: 1, BatchSize: 2048, UBatchSize: 512}
	}
	caps := &detect.Capabilities{}
	model := &placement.ModelProfile{}
	plain := buildLaunchServerArgs(req, cfg, be, caps, model, strategy())
	req.stagedModelPath = "/stage/M/M-00001-of-00003.gguf"
	staged2 := buildLaunchServerArgs(req, cfg, be, caps, model, strategy())
	if modelArg(plain) != req.ModelPath || modelArg(staged2) != req.stagedModelPath {
		t.Fatalf("-m: %q / %q", modelArg(plain), modelArg(staged2))
	}
	if strings.Replace(formatCommand(staged2), req.stagedModelPath, req.ModelPath, 1) != formatCommand(plain) {
		t.Fatalf("staging changed more than -m:\n%s\n%s", formatCommand(plain), formatCommand(staged2))
	}
}

func modelArg(argv []string) string {
	for i := 0; i+1 < len(argv); i++ {
		if argv[i] == "-m" {
			return argv[i+1]
		}
	}
	return ""
}

func TestNgramStagingDirKeepsSameNamedModelsApart(t *testing.T) {
	a, b := newNgramFixture(t), newNgramFixture(t)
	b.root = a.root
	if filepath.Dir(a.staged()) == filepath.Dir(b.staged()) {
		t.Fatal("two models of one name in different directories share a stage directory")
	}
}

// The source-size half of the marker check, on its own: a marker whose
// staged size matches but whose recorded source size does not is stale.
func TestNgramStagingMarkerChecksTheSourceSize(t *testing.T) {
	f := newNgramFixture(t)
	if err := applyNgramStaging(f.plan(t, config.NgramStagingAlways), f.env()); err != nil {
		t.Fatal(err)
	}
	markerPath := f.staged() + ngramStageMarkerSuffix
	data, err := os.ReadFile(markerPath)
	if err != nil {
		t.Fatal(err)
	}
	var m ngramMarker
	if err := json.Unmarshal(data, &m); err != nil {
		t.Fatal(err)
	}
	m.SourceSize++
	data, _ = json.Marshal(m)
	if err := os.WriteFile(markerPath, data, 0o644); err != nil {
		t.Fatal(err)
	}
	if plan := f.plan(t, config.NgramStagingAlways); actionOf(plan, 2) != ngramActionCopy {
		t.Fatalf("a marker with another source size was reused: %+v", plan.Shards[2])
	}
}

// A copy that fails leaves neither a marker (the old one is removed first)
// nor a temporary file, so the next launch copies again.
func TestNgramStagingFailedCopyLeavesNoValidMarker(t *testing.T) {
	f := newNgramFixture(t)
	if err := applyNgramStaging(f.plan(t, config.NgramStagingAlways), f.env()); err != nil {
		t.Fatal(err)
	}
	later := time.Date(2026, 12, 1, 0, 0, 0, 0, time.UTC)
	if err := os.Chtimes(f.shards[2], later, later); err != nil {
		t.Fatal(err)
	}
	plan := f.plan(t, config.NgramStagingAlways)
	if actionOf(plan, 2) != ngramActionCopy {
		t.Fatalf("stale copy not planned: %+v", plan.Shards[2])
	}
	// The source changes again between the plan and the copy.
	if err := os.WriteFile(f.shards[2], []byte("rewritten during the launch"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := applyNgramStaging(plan, f.env()); err == nil || !strings.Contains(err.Error(), "source changed") {
		t.Fatalf("copy of a changed source: %v", err)
	}
	if _, err := os.Stat(f.staged() + ngramStageMarkerSuffix); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("the old marker survived a failed re-copy: %v", err)
	}
	if ngramMarkerValid(plan.Dir, plan.Shards[2]) {
		t.Fatal("a failed copy left a valid marker")
	}
	if left, _ := filepath.Glob(filepath.Join(plan.Dir, "*.partial-*")); len(left) != 0 {
		t.Fatalf("temporary files left: %v", left)
	}
	if again := f.plan(t, config.NgramStagingAlways); actionOf(again, 2) != ngramActionCopy {
		t.Fatalf("after a failed copy: %+v", again.Shards[2])
	}
}

// Two launches staging the same model at once: one copies, the other waits
// for the lock and reuses the copy; the target is byte-correct.
func TestNgramStagingConcurrentLaunchesShareOneCopy(t *testing.T) {
	f := newNgramFixture(t)
	big := bytes.Repeat([]byte("0123456789abcdef"), 1<<18) // 4 MiB
	if err := os.WriteFile(f.shards[2], big, 0o644); err != nil {
		t.Fatal(err)
	}
	plan := f.plan(t, config.NgramStagingAlways)
	errs := make(chan error, 2)
	for range 2 {
		go func() { errs <- applyNgramStaging(plan, f.env()) }()
	}
	for range 2 {
		if err := <-errs; err != nil {
			t.Fatal(err)
		}
	}
	got, err := os.ReadFile(f.staged())
	if err != nil || !bytes.Equal(got, big) {
		t.Fatalf("staged copy is not byte-correct (%d of %d bytes): %v", len(got), len(big), err)
	}
	if again := f.plan(t, config.NgramStagingAlways); actionOf(again, 2) != ngramActionReuse {
		t.Fatalf("after concurrent staging: %+v", again.Shards[2])
	}
	if left, _ := filepath.Glob(filepath.Join(plan.Dir, "*.partial-*")); len(left) != 0 {
		t.Fatalf("temporary files left: %v", left)
	}
}

func TestNgramStagingLockIsExclusive(t *testing.T) {
	path := filepath.Join(t.TempDir(), ngramStageLockName)
	unlock, busy, err := tryLockFile(path)
	if err != nil || busy {
		t.Fatalf("first lock: busy %v err %v", busy, err)
	}
	if _, busy, err := tryLockFile(path); err != nil || !busy {
		t.Fatalf("second lock while held: busy %v err %v", busy, err)
	}
	unlock()
	unlock2, busy, err := tryLockFile(path)
	if err != nil || busy {
		t.Fatalf("lock after release: busy %v err %v", busy, err)
	}
	unlock2()
}
