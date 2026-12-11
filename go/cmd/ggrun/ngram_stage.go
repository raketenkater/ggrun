package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math/rand/v2"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync/atomic"
	"time"

	"github.com/raketenkater/ggrun/pkg/config"
	"github.com/raketenkater/ggrun/pkg/gguf"
	modelstore "github.com/raketenkater/ggrun/pkg/models"
	"github.com/raketenkater/ggrun/pkg/placement"
)

// Lookup-table staging (NGRAM_STAGING, opt-in). A split model whose lookup
// table (an n-gram or per-layer embedding table the backend reads row by row)
// sits alone in its own shard can serve that shard from a fast disk while the
// other shards stay where they are. The shard is copied once into a
// persistent per-model directory under NGRAM_STAGE_DIR, beside symlinks to the
// other shards (llama-server finds split files by name next to -m), and a
// marker that records the source's path, size and modification time is
// written only after the copy is verified. A valid marker is reused; nothing
// is deleted when the server ends.
//
// A table shard on the same device as the stage directory already counts as
// staged and is read in place. A FUSE source is always staged, and every read
// from it runs under a deadline (a FUSE mount can hang). Otherwise "always"
// stages, and "auto" stages only when a short random-read probe of the source
// is slow. Tables are found as in `ggrun cache hold`: the parser's sparse
// lookup ranges plus the lookup tensors found by name in each shard's table.

const (
	ngramStageMarkerSuffix = ".ggrun-staged.json"
	ngramStagePartial      = ".partial-*"
	ngramStageLockName     = ".ggrun-stage.lock"
	// ngramStageLockWait bounds the wait for another launch that is staging
	// into the same directory.
	ngramStageLockWait = 30 * time.Minute
	// ngramStageReserve stays free on the stage disk after a copy.
	ngramStageReserve = int64(1 << 30)
	// The auto probe: this many 4 KiB reads at random offsets; a median
	// latency at or under ngramProbeFastMedian reads in place (solid-state
	// storage), a slower one (a spinning disk) stages.
	ngramProbeReads      = 32
	ngramProbeReadBytes  = 4096
	ngramProbeFastMedian = 2 * time.Millisecond
	ngramProbeTimeout    = 10 * time.Second
	// ngramStageTimeout bounds each step that reads a FUSE source (stat and
	// header reads) and any stall of a copy.
	ngramStageTimeout = 60 * time.Second
)

// Shard actions.
const (
	ngramActionInPlace = "in place" // a table shard the server reads where it is
	ngramActionReuse   = "reuse"    // a staged copy with a valid marker
	ngramActionCopy    = "copy"     // a table shard to copy into the stage directory
	ngramActionLink    = "link"     // a shard the stage directory links to
)

// ngramStageEnv is what staging reads from the host; tests replace it.
type ngramStageEnv struct {
	Device     func(path string) (uint64, error) // device of path, following symlinks
	IsFUSE     func(path string) bool
	FreeBytes  func(dir string) (int64, error)
	Probe      func(path string, size int64) (time.Duration, error) // median random-read latency
	ReadRanges func(path string) ([]gguf.TensorRange, error)
	Timeout    time.Duration
	Progress   io.Writer
}

func defaultNgramStageEnv(progress io.Writer) ngramStageEnv {
	return ngramStageEnv{
		Device: fileDevice, IsFUSE: isFUSEPath, FreeBytes: diskFreeBytes,
		Probe: probeRandomReads, ReadRanges: gguf.ReadTensorRanges,
		Timeout: ngramStageTimeout, Progress: progress,
	}
}

type ngramStageShard struct {
	Source  string // the shard's path next to the entry shard (may be a symlink)
	Name    string
	Size    int64
	ModTime time.Time
	Table   bool // the shard holds lookup tables and nothing else
	Mixed   bool // the shard holds lookup tables and model weights
	Action  string
	Reason  string
}

// ngramStagePlan is one launch's staging decision. Entry is the server's -m
// ("" leaves it unchanged); planning writes nothing.
type ngramStagePlan struct {
	Mode      string
	Root      string // NGRAM_STAGE_DIR
	Dir       string // the model's directory under Root
	Entry     string
	Shards    []ngramStageShard
	CopyBytes int64
	FreeBytes int64
	Note      string // why nothing is staged, when no shard is a table shard
}

// ngramStageRoot is the configured stage directory, or its default.
func ngramStageRoot(cfg *config.Config) string {
	if cfg.NgramStageDir != "" {
		return cfg.NgramStageDir
	}
	return filepath.Join(cfg.CacheDir, "ngram-stage")
}

// withDeadline runs fn and gives up after d. A read stuck in a hung FUSE
// mount cannot be interrupted, so the goroutine is left behind; the caller
// fails instead of hanging with it.
func withDeadline(d time.Duration, what string, fn func() error) error {
	if d <= 0 {
		return fn()
	}
	done := make(chan error, 1)
	go func() { done <- fn() }()
	select {
	case err := <-done:
		return err
	case <-time.After(d):
		return fmt.Errorf("%s did not finish within %s", what, d)
	}
}

// nearestExisting is path or its closest existing ancestor.
func nearestExisting(path string) string {
	for p := filepath.Clean(path); ; p = filepath.Dir(p) {
		if _, err := os.Stat(p); err == nil || filepath.Dir(p) == p {
			return p
		}
	}
}

// planNgramStaging decides what a launch stages. It reads stat data, GGUF
// headers, the stage directory and (auto, local disk only) a few random
// blocks of the source; it never creates, copies or removes anything.
func planNgramStaging(mode, root, modelPath string, sparse []placement.SparseLookupRange, env ngramStageEnv) (*ngramStagePlan, error) {
	if mode == "" || mode == config.NgramStagingOff {
		return nil, nil
	}
	plan := &ngramStagePlan{Mode: mode, Root: root}
	files, sharded, err := modelstore.ResolveGGUFShardFiles(modelPath)
	if err != nil {
		return nil, err
	}
	if !sharded || len(files) < 2 {
		plan.Note = "not a split model"
		return plan, nil
	}
	if abs, err := filepath.Abs(root); err == nil {
		plan.Root = abs
	}
	// The source directory's hash keeps two models of one name apart.
	srcDir, err := filepath.Abs(filepath.Dir(files[0]))
	if err != nil {
		return nil, err
	}
	sum := sha256.Sum256([]byte(srcDir))
	plan.Dir = filepath.Join(plan.Root, shardPartsPrefix(filepath.Base(files[0]))+"-"+hex.EncodeToString(sum[:4]))
	sparseByShard := map[string]map[int64]bool{}
	for _, r := range sparse {
		if sparseByShard[r.Shard] == nil {
			sparseByShard[r.Shard] = map[int64]bool{}
		}
		sparseByShard[r.Shard][r.Offset] = true
	}

	rootDev, err := env.Device(nearestExisting(plan.Root))
	if err != nil {
		return nil, fmt.Errorf("stage directory %s: %w", plan.Root, err)
	}
	type inspected struct {
		shard ngramStageShard
		dev   uint64
		fuse  bool
	}
	var all []inspected
	for _, f := range files {
		abs, err := filepath.Abs(f)
		if err != nil {
			return nil, err
		}
		var in inspected
		in.shard = ngramStageShard{Source: abs, Name: filepath.Base(f)}
		// Even the file-system check can hang on a dead FUSE mount.
		if err := withDeadline(env.Timeout, "checking the file system of "+in.shard.Name, func() error {
			in.fuse = env.IsFUSE(abs)
			return nil
		}); err != nil {
			return nil, err
		}
		inspect := func() error {
			st, err := os.Stat(abs)
			if err != nil {
				return err
			}
			in.shard.Size, in.shard.ModTime = st.Size(), st.ModTime()
			if in.dev, err = env.Device(abs); err != nil {
				return err
			}
			ranges, err := env.ReadRanges(abs)
			if err != nil {
				return fmt.Errorf("reading the tensor table of %s: %w", in.shard.Name, err)
			}
			lookup, other := 0, 0
			for _, r := range ranges {
				if r.Bytes <= 0 {
					continue
				}
				if cacheHoldLookupTensors[r.Name] || sparseByShard[in.shard.Name][r.Offset] {
					lookup++
				} else {
					other++
				}
			}
			in.shard.Table = lookup > 0 && other == 0
			in.shard.Mixed = lookup > 0 && other > 0
			return nil
		}
		timeout := time.Duration(0)
		if in.fuse {
			timeout = env.Timeout
		}
		if err := withDeadline(timeout, "reading "+in.shard.Name, inspect); err != nil {
			return nil, err
		}
		all = append(all, in)
	}

	staged := false
	for i := range all {
		s := &all[i].shard
		if !s.Table {
			s.Action = ngramActionLink
			if s.Mixed {
				s.Action, s.Reason = ngramActionInPlace, "its lookup table shares the shard with model weights"
			}
			continue
		}
		switch {
		case all[i].dev == rootDev:
			s.Action, s.Reason = ngramActionInPlace, "already staged (same device as "+plan.Root+")"
		case ngramMarkerValid(plan.Dir, *s):
			s.Action, s.Reason = ngramActionReuse, "staged copy with a valid marker in "+plan.Dir
		case all[i].fuse:
			s.Action, s.Reason = ngramActionCopy, "the source is on a FUSE file system"
		case mode == config.NgramStagingAlways:
			s.Action, s.Reason = ngramActionCopy, "NGRAM_STAGING=always"
		default:
			median, err := runProbe(env, s.Source, s.Size)
			switch {
			case err != nil:
				s.Action, s.Reason = ngramActionCopy, "random-read probe failed: "+err.Error()
			case median > ngramProbeFastMedian:
				s.Action, s.Reason = ngramActionCopy, fmt.Sprintf("random reads take %s (median of %d), slower than %s", median.Round(10*time.Microsecond), ngramProbeReads, ngramProbeFastMedian)
			default:
				s.Action, s.Reason = ngramActionInPlace, fmt.Sprintf("random reads take %s (median of %d): fast enough to read in place", median.Round(10*time.Microsecond), ngramProbeReads)
			}
		}
		if s.Action == ngramActionCopy {
			plan.CopyBytes += s.Size
		}
		if s.Action == ngramActionCopy || s.Action == ngramActionReuse {
			staged = true
		}
	}
	for _, in := range all {
		plan.Shards = append(plan.Shards, in.shard)
	}
	if !staged {
		return plan, nil
	}
	for i := range plan.Shards {
		if plan.Shards[i].Action == ngramActionInPlace {
			plan.Shards[i].Action = ngramActionLink
		}
	}
	plan.Entry = filepath.Join(plan.Dir, plan.Shards[0].Name)
	if plan.CopyBytes > 0 {
		free, err := env.FreeBytes(nearestExisting(plan.Root))
		if err != nil {
			return nil, fmt.Errorf("free space of %s: %w", plan.Root, err)
		}
		plan.FreeBytes = free
		if plan.CopyBytes+ngramStageReserve > free {
			return plan, fmt.Errorf("lookup-table staging needs %s in %s (%s to copy + %s kept free), but only %s is free; free space there, set NGRAM_STAGE_DIR to a larger disk, or set NGRAM_STAGING=off",
				cacheSize(plan.CopyBytes+ngramStageReserve), plan.Root, cacheSize(plan.CopyBytes), cacheSize(ngramStageReserve), cacheSize(free))
		}
	}
	return plan, nil
}

// shardPartsPrefix is the model name of a split shard file name
// ("<name>-00001-of-00004.gguf" -> "<name>").
func shardPartsPrefix(base string) string {
	trimmed := strings.TrimSuffix(base, ".gguf")
	if i := strings.LastIndex(trimmed, "-of-"); i > 0 {
		if j := strings.LastIndex(trimmed[:i], "-"); j > 0 {
			return trimmed[:j]
		}
	}
	return trimmed
}

func runProbe(env ngramStageEnv, path string, size int64) (time.Duration, error) {
	var median time.Duration
	err := withDeadline(ngramProbeTimeout, "the random-read probe", func() error {
		var err error
		median, err = env.Probe(path, size)
		return err
	})
	return median, err
}

// probeRandomReads times ngramProbeReads reads of 4 KiB at random aligned
// offsets and returns the median. Buffered reads: a warm page cache can make
// a slow disk look fast, which only means reading in place.
func probeRandomReads(path string, size int64) (time.Duration, error) {
	f, err := os.Open(path)
	if err != nil {
		return 0, err
	}
	defer f.Close()
	blocks := size / ngramProbeReadBytes
	if blocks < 1 {
		return 0, fmt.Errorf("%s is smaller than one probe read", filepath.Base(path))
	}
	buf := make([]byte, ngramProbeReadBytes)
	times := make([]time.Duration, 0, ngramProbeReads)
	for range ngramProbeReads {
		off := rand.Int64N(blocks) * ngramProbeReadBytes
		start := time.Now()
		if _, err := f.ReadAt(buf, off); err != nil && !errors.Is(err, io.EOF) {
			return 0, err
		}
		times = append(times, time.Since(start))
	}
	sort.Slice(times, func(i, j int) bool { return times[i] < times[j] })
	return times[len(times)/2], nil
}

// ngramMarker is written beside a staged copy once the copy is verified.
type ngramMarker struct {
	Source        string `json:"source"`
	SourceSize    int64  `json:"source_size"`
	SourceMtimeNs int64  `json:"source_mtime_ns"`
	Size          int64  `json:"size"`
}

// ngramMarkerValid: the marker names this source at its current size and
// modification time, and the staged file is a regular file of that size.
func ngramMarkerValid(dir string, s ngramStageShard) bool {
	data, err := os.ReadFile(filepath.Join(dir, s.Name+ngramStageMarkerSuffix))
	if err != nil {
		return false
	}
	var m ngramMarker
	if json.Unmarshal(data, &m) != nil {
		return false
	}
	st, err := os.Lstat(filepath.Join(dir, s.Name))
	return err == nil && st.Mode().IsRegular() && m.Source == s.Source &&
		m.SourceSize == s.Size && m.SourceMtimeNs == s.ModTime.UnixNano() &&
		m.Size == s.Size && st.Size() == s.Size
}

// lines are the decision as printed by the dry run and the launch.
func (p *ngramStagePlan) lines(dryRun bool) []string {
	if p == nil {
		return nil
	}
	head := "[ngram-stage] " + p.Mode + ": "
	if p.Note != "" {
		return []string{head + p.Note + "; nothing to stage, -m unchanged"}
	}
	var out []string
	tables := 0
	for _, s := range p.Shards {
		if !s.Table && !s.Mixed {
			continue
		}
		tables++
		action := s.Action
		if action == ngramActionLink {
			action = ngramActionInPlace + " (linked)"
		}
		if action == ngramActionCopy && dryRun {
			action = "would copy"
		}
		out = append(out, fmt.Sprintf("%s%s (%s lookup table): %s, %s", head, s.Name, cacheSize(s.Size), action, s.Reason))
	}
	if tables == 0 {
		return []string{head + "no shard holds only lookup tables; nothing to stage, -m unchanged"}
	}
	if p.Entry == "" {
		return append(out, head+"nothing copied or linked; -m unchanged")
	}
	links := 0
	for _, s := range p.Shards {
		if s.Action == ngramActionLink {
			links++
		}
	}
	copyText := "nothing to copy"
	if p.CopyBytes > 0 {
		verb := "copy"
		if dryRun {
			verb = "would copy"
		}
		copyText = fmt.Sprintf("%s %s (%s free in %s)", verb, cacheSize(p.CopyBytes), cacheSize(p.FreeBytes), p.Root)
	}
	return append(out, fmt.Sprintf("%s%s, %d shard(s) linked; -m %s", head, copyText, links, p.Entry))
}

// applyNgramStaging makes the plan's stage directory: copies, links and
// markers. It removes only what it replaces in that directory. One launch at
// a time stages into a directory (a lock file in it); a launch that waited
// reuses what the other one copied.
func applyNgramStaging(plan *ngramStagePlan, env ngramStageEnv) error {
	if plan == nil || plan.Entry == "" {
		return nil
	}
	if err := os.MkdirAll(plan.Dir, 0o755); err != nil {
		return err
	}
	unlock, err := lockStageDir(plan.Dir, env.Progress)
	if err != nil {
		return err
	}
	defer unlock()
	for _, s := range plan.Shards {
		target := filepath.Join(plan.Dir, s.Name)
		switch s.Action {
		case ngramActionCopy:
			if ngramMarkerValid(plan.Dir, s) {
				continue // staged by the launch this one waited for
			}
			if err := copyStagedShard(s, target, env); err != nil {
				return err
			}
		case ngramActionLink:
			if err := linkStagedShard(s.Source, target); err != nil {
				return err
			}
		}
	}
	return nil
}

// lockStageDir takes the directory's staging lock, waiting at most
// ngramStageLockWait for another launch to release it.
func lockStageDir(dir string, progress io.Writer) (func(), error) {
	path := filepath.Join(dir, ngramStageLockName)
	deadline := time.Now().Add(ngramStageLockWait)
	announced := false
	for {
		unlock, busy, err := tryLockFile(path)
		if err != nil || !busy {
			return unlock, err
		}
		if time.Now().After(deadline) {
			return nil, fmt.Errorf("another launch has been staging into %s for over %s; remove nothing, retry when it is done", dir, ngramStageLockWait)
		}
		if !announced && progress != nil {
			fmt.Fprintf(progress, "[ngram-stage] waiting for another launch that is staging into %s\n", dir)
			announced = true
		}
		time.Sleep(500 * time.Millisecond)
	}
}

func linkStagedShard(source, target string) error {
	if dest, err := os.Readlink(target); err == nil && dest == source {
		return nil
	}
	tmp := target + ".link"
	_ = os.Remove(tmp)
	if err := os.Symlink(source, tmp); err != nil {
		return err
	}
	return os.Rename(tmp, target)
}

type progressWriter struct {
	w io.Writer
	n atomic.Int64
}

func (p *progressWriter) Write(b []byte) (int, error) {
	n, err := p.w.Write(b)
	p.n.Add(int64(n))
	return n, err
}

// copyStagedShard copies one table shard: the old marker goes first, the
// bytes go to a new temporary file (fsynced, size-checked, given the source's
// mtime) that is renamed over the target, and the marker is written last. A
// failed copy removes its temporary file and leaves no marker. A copy that
// stops making progress for env.Timeout fails.
func copyStagedShard(s ngramStageShard, target string, env ngramStageEnv) (err error) {
	marker := target + ngramStageMarkerSuffix
	if err := os.Remove(marker); err != nil && !errors.Is(err, os.ErrNotExist) {
		return err
	}
	out, err := os.CreateTemp(filepath.Dir(target), filepath.Base(target)+ngramStagePartial)
	if err != nil {
		return err
	}
	partial := out.Name()
	if err := out.Chmod(0o644); err != nil { // CreateTemp makes 0600
		out.Close()
		_ = os.Remove(partial)
		return err
	}
	defer func() {
		if err != nil {
			_ = os.Remove(partial)
		}
	}()
	pw := &progressWriter{w: out}
	done := make(chan error, 1)
	go func() {
		in, err := os.Open(s.Source)
		if err != nil {
			done <- err
			return
		}
		defer in.Close()
		if st, err := in.Stat(); err != nil || st.Size() != s.Size || !st.ModTime().Equal(s.ModTime) {
			done <- fmt.Errorf("source changed before copying: %s", s.Source)
			return
		}
		if _, err := io.CopyBuffer(pw, io.LimitReader(in, s.Size), make([]byte, 8<<20)); err != nil {
			done <- err
			return
		}
		if st, err := in.Stat(); err != nil || st.Size() != s.Size || !st.ModTime().Equal(s.ModTime) {
			done <- fmt.Errorf("source changed while copying: %s", s.Source)
			return
		}
		done <- out.Sync()
	}()
	if env.Progress != nil {
		fmt.Fprintf(env.Progress, "[ngram-stage] copying %s (%s) to %s\n", s.Name, cacheSize(s.Size), filepath.Dir(target))
	}
	tick := time.NewTicker(time.Second)
	defer tick.Stop()
	last, lastChange, lastReport := int64(-1), time.Now(), time.Now()
	for {
		select {
		case err := <-done:
			closeErr := out.Close()
			if err == nil {
				err = closeErr
			}
			if err == nil && pw.n.Load() != s.Size {
				err = fmt.Errorf("copied %d of %d bytes of %s", pw.n.Load(), s.Size, s.Name)
			}
			if err == nil {
				err = finishStagedCopy(s, partial, target, marker)
			}
			if err != nil {
				return fmt.Errorf("staging %s: %w", s.Name, err)
			}
			return nil
		case now := <-tick.C:
			n := pw.n.Load()
			if n != last {
				last, lastChange = n, now
			} else if env.Timeout > 0 && now.Sub(lastChange) >= env.Timeout {
				return fmt.Errorf("staging %s: no progress for %s at %s of %s; the source may hang",
					s.Name, env.Timeout, cacheSize(n), cacheSize(s.Size))
			}
			if env.Progress != nil && now.Sub(lastReport) >= 10*time.Second {
				fmt.Fprintf(env.Progress, "[ngram-stage]   %s / %s copied\n", cacheSize(n), cacheSize(s.Size))
				lastReport = now
			}
		}
	}
}

func finishStagedCopy(s ngramStageShard, partial, target, marker string) error {
	st, err := os.Stat(partial)
	if err != nil {
		return err
	}
	if st.Size() != s.Size {
		return fmt.Errorf("the copy has %d bytes, the source %d", st.Size(), s.Size)
	}
	// ggrun's model identity includes size and mtime: keep the source's.
	if err := os.Chtimes(partial, s.ModTime, s.ModTime); err != nil {
		return err
	}
	if err := os.Rename(partial, target); err != nil {
		return err
	}
	data, err := json.Marshal(ngramMarker{Source: s.Source, SourceSize: s.Size, SourceMtimeNs: s.ModTime.UnixNano(), Size: s.Size})
	if err != nil {
		return err
	}
	tmp := marker + ".tmp"
	if err := os.WriteFile(tmp, append(data, '\n'), 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, marker)
}

// stageLookupTables is the launch's and the dry run's staging step: it plans,
// reports through note and, unless dryRun, applies. It returns the server's
// -m ("" = unchanged).
func stageLookupTables(cfg *config.Config, modelPath string, model *placement.ModelProfile, dryRun bool, env ngramStageEnv, note func(string)) (string, error) {
	mode := cfg.NgramStaging
	if mode == "" || mode == config.NgramStagingOff {
		return "", nil
	}
	if !ngramStagingSupported {
		note("[ngram-stage] lookup-table staging is supported on Linux only; -m unchanged")
		return "", nil
	}
	var sparse []placement.SparseLookupRange
	if model != nil {
		sparse = model.SparseLookupRanges
	}
	plan, err := planNgramStaging(mode, ngramStageRoot(cfg), modelPath, sparse, env)
	for _, line := range plan.lines(dryRun) {
		note(line)
	}
	if err != nil {
		return "", err
	}
	if !dryRun {
		if err := applyNgramStaging(plan, env); err != nil {
			return "", err
		}
	}
	if plan == nil {
		return "", nil
	}
	return plan.Entry, nil
}
