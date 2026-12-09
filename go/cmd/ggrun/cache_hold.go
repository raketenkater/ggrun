package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"

	"github.com/raketenkater/ggrun/pkg/detect"
	"github.com/raketenkater/ggrun/pkg/gguf"
	modelstore "github.com/raketenkater/ggrun/pkg/models"
	"github.com/raketenkater/ggrun/pkg/placement"
	"github.com/raketenkater/ggrun/pkg/server"
)

// `ggrun cache hold` (opt-in, Linux only) keeps a model's resident byte ranges
// in RAM between launches, so repeated test launches of a big model do not
// reload it from a slow disk. One detached helper (this binary re-executed as
// __cache-hold) maps the shard files read-only and mlock()s every byte a launch
// reads except sparse lookup tables (DeepSeek-V4.1 Engram), which the backend
// reads lazily and which would only crowd out the weights. The server's own
// mmap shares the locked page-cache pages, so nothing is held twice and the
// launch argv does not change.
//
// This file holds the platform-free parts: the lock plan, the budget, the
// state file and the locking loop. cache_hold_linux.go maps, locks and signals.

const (
	cacheHoldCommand   = "__cache-hold"
	cacheHoldStateName = "cache-hold.json"
	cacheHoldLogName   = "cache-hold.log"
	// cacheHoldMemlockSpare stays unlocked out of RLIMIT_MEMLOCK for the rest
	// of the session; cacheHoldRAMReserve stays unlocked out of MemTotal for
	// the server, the OS and the KV cache.
	cacheHoldMemlockSpare = int64(1) << 30
	cacheHoldRAMReserve   = int64(32) << 30
	// cacheHoldChunk is one mlock call: progress, an exact budget stop and a
	// prompt answer to SIGTERM.
	cacheHoldChunk = int64(256) << 20
)

// cacheHoldRange is one byte range of a shard file the helper locks.
type cacheHoldRange struct {
	Path   string `json:"path"`
	Offset int64  `json:"offset"`
	Bytes  int64  `json:"bytes"`
}

// cacheHoldPlan is what the parent hands the helper on stdin.
type cacheHoldPlan struct {
	Model   string           `json:"model"`
	Files   []string         `json:"files"`
	Sizes   []int64          `json:"sizes"`
	Ranges  []cacheHoldRange `json:"ranges"`
	Planned int64            `json:"planned_bytes"`
	Budget  int64            `json:"budget_bytes"`
	Sparse  int64            `json:"sparse_bytes"`
}

// cacheHoldState is the helper's state file. The helper is its only writer;
// release and status identify the helper by PID and start time together.
type cacheHoldState struct {
	PID     int    `json:"pid"`
	Start   string `json:"start"` // /proc/<pid>/stat field 22
	Model   string `json:"model"`
	Planned int64  `json:"planned_bytes"`
	Budget  int64  `json:"budget_bytes"`
	Sparse  int64  `json:"sparse_bytes"`
	Locked  int64  `json:"locked_bytes"`
	Phase   string `json:"phase"` // "locking" or "held"
	Note    string `json:"note,omitempty"`
	Since   string `json:"since"`
	// Files and Sizes are the shard files the helper maps; launch credits the
	// hold only while the model still resolves to exactly these.
	Files []string `json:"files"`
	Sizes []int64  `json:"sizes"`
}

func cacheHoldStatePath(cacheDir string) string { return filepath.Join(cacheDir, cacheHoldStateName) }

// cacheHoldModelKey is the identity hold, release and launch compare: the
// absolute, cleaned path of the model as launch resolves it.
func cacheHoldModelKey(path, modelDir string) string {
	p := resolveModelPath(path, modelDir)
	if abs, err := filepath.Abs(p); err == nil {
		return abs
	}
	return filepath.Clean(p)
}

// cacheHoldLookupTensors are token-indexed lookup tables a backend reads row
// by row (per-layer and n-gram embeddings; DeepSeek-V4.1 exports carry their
// Engram table under this name without the parser's adapter metadata). They
// are never locked, whatever the parser classified.
var cacheHoldLookupTensors = map[string]bool{"per_layer_token_embd.weight": true}

// cacheHoldLookupRanges finds cacheHoldLookupTensors in each shard's tensor
// table.
func cacheHoldLookupRanges(files []string, read func(string) ([]gguf.TensorRange, error)) ([]placement.SparseLookupRange, error) {
	var out []placement.SparseLookupRange
	for _, f := range files {
		ranges, err := read(f)
		if err != nil {
			return nil, fmt.Errorf("reading the tensor table of %s: %w", filepath.Base(f), err)
		}
		for _, r := range ranges {
			if cacheHoldLookupTensors[r.Name] && r.Bytes > 0 {
				out = append(out, placement.SparseLookupRange{Shard: filepath.Base(f), Offset: r.Offset, Bytes: r.Bytes})
			}
		}
	}
	return out, nil
}

// cacheHoldRanges is every byte of the shard files except the lookup tables:
// the parser's sparse lookup ranges and the lookup tensors found by name.
// Edges that touch a table are shrunk inward to page boundaries, so no page
// that holds table bytes is ever locked (mlock rounds outward); the cost is
// under two pages per table. The parser's tables must be fully located:
// without ranges that add up to its table bytes the plan would lock them. It
// also returns the excluded bytes (overlapping exclusions counted once).
func cacheHoldRanges(files []string, sizes []int64, sparse []placement.SparseLookupRange, sparseBytes int64, lookup []placement.SparseLookupRange, pageSize int64) ([]cacheHoldRange, int64, error) {
	if len(files) != len(sizes) {
		return nil, 0, fmt.Errorf("internal: %d files, %d sizes", len(files), len(sizes))
	}
	if pageSize <= 0 {
		pageSize = 4096
	}
	byShard := map[string]int{}
	for i, f := range files {
		byShard[filepath.Base(f)] = i
	}
	cuts := make([][]placement.SparseLookupRange, len(files))
	add := func(r placement.SparseLookupRange) (int64, error) {
		i, ok := byShard[r.Shard]
		if !ok {
			return 0, fmt.Errorf("lookup table range names shard %q, which is not part of this model", r.Shard)
		}
		if r.Offset < 0 || r.Bytes <= 0 || r.Offset > sizes[i]-r.Bytes {
			return 0, fmt.Errorf("lookup table range %s+%d (%d bytes) lies outside the %d-byte file", r.Shard, r.Offset, r.Bytes, sizes[i])
		}
		cuts[i] = append(cuts[i], r)
		return r.Bytes, nil
	}
	var located int64
	for _, r := range sparse {
		n, err := add(r)
		if err != nil {
			return nil, 0, err
		}
		located += n
	}
	if located != sparseBytes {
		return nil, 0, fmt.Errorf("the parser located %d of %d sparse lookup table bytes; refusing, since the rest could be locked (update ggrun so its GGUF parser reports the table ranges)", located, sparseBytes)
	}
	for _, r := range lookup {
		if _, err := add(r); err != nil {
			return nil, 0, err
		}
	}
	var out []cacheHoldRange
	var excluded int64
	for i, f := range files {
		sort.Slice(cuts[i], func(a, b int) bool { return cuts[i][a].Offset < cuts[i][b].Offset })
		cursor, cursorAtTable := int64(0), false
		emit := func(start, end int64, startAtTable, endAtTable bool) {
			if startAtTable {
				start = (start + pageSize - 1) / pageSize * pageSize
			}
			if endAtTable {
				end = end / pageSize * pageSize
			}
			if end > start {
				out = append(out, cacheHoldRange{Path: f, Offset: start, Bytes: end - start})
			}
		}
		for _, c := range cuts[i] {
			end := c.Offset + c.Bytes
			if c.Offset < cursor { // overlaps the previous table: exclude the union
				if end > cursor {
					excluded += end - cursor
					cursor = end
				}
				continue
			}
			emit(cursor, c.Offset, cursorAtTable, true)
			excluded += c.Bytes
			cursor, cursorAtTable = end, true
		}
		emit(cursor, sizes[i], cursorAtTable, false)
	}
	return out, excluded, nil
}

// cacheHoldBudget caps the bytes to lock: the plan, RLIMIT_MEMLOCK minus
// 1 GiB, MemTotal minus 32 GiB and the user's --budget-gib (0 = none).
// memlock is math.MaxInt64 for an unlimited limit. It refuses when a limit
// leaves nothing to lock, and says which limit set the budget.
func cacheHoldBudget(planned, requested, memlock, memTotal int64) (int64, string, error) {
	if planned <= 0 {
		return 0, "", errors.New("the model has no bytes to hold")
	}
	lockCap := int64(math.MaxInt64)
	if memlock != math.MaxInt64 {
		lockCap = memlock - cacheHoldMemlockSpare
	}
	if lockCap <= 0 {
		return 0, "", fmt.Errorf("the memlock limit (RLIMIT_MEMLOCK) is %s; cache hold keeps %s of it free and needs more than that. Raise the memlock limit for your user (it should cover the bytes to hold plus 1 GiB), log in again, and retry",
			cacheSize(memlock), cacheSize(cacheHoldMemlockSpare))
	}
	if memTotal <= 0 {
		return 0, "", errors.New("cannot read MemTotal from /proc/meminfo")
	}
	ramCap := memTotal - cacheHoldRAMReserve
	if ramCap <= 0 {
		return 0, "", fmt.Errorf("host RAM is %s; cache hold leaves %s unlocked, so there is nothing to lock", cacheSize(memTotal), cacheSize(cacheHoldRAMReserve))
	}
	budget, why := planned, "the whole plan"
	if lockCap < budget {
		budget, why = lockCap, "the memlock limit minus 1 GiB"
	}
	if ramCap < budget {
		budget, why = ramCap, "MemTotal minus 32 GiB"
	}
	if requested > 0 && requested < budget {
		budget, why = requested, "--budget-gib"
	}
	return budget, why, nil
}

// lockCacheHoldRanges locks ranges in order, one chunk per lock call, until
// they are done, the budget is reached, stop says so or a lock fails. It
// returns the bytes locked and, when it stopped short, why.
func lockCacheHoldRanges(ranges []cacheHoldRange, budget, chunk int64, lock func(path string, off, n int64) error, stop func() bool, progress func(locked int64)) (int64, string) {
	var locked int64
	for _, r := range ranges {
		end := r.Offset + r.Bytes
		for off := r.Offset; off < end; {
			if stop() {
				return locked, "stopped by a signal while locking"
			}
			n := min(chunk, end-off, budget-locked)
			if n <= 0 {
				return locked, fmt.Sprintf("budget %s reached at %s offset %d", cacheSize(budget), filepath.Base(r.Path), off)
			}
			if err := lock(r.Path, off, n); err != nil {
				return locked, fmt.Sprintf("mlock of %s at offset %d failed: %v", filepath.Base(r.Path), off, err)
			}
			locked += n
			off += n
			progress(locked)
		}
	}
	return locked, ""
}

func cacheSize(b int64) string {
	switch {
	case b == math.MaxInt64:
		return "unlimited"
	case b < 1<<30 && b > -1<<30:
		return fmt.Sprintf("%.1f MiB", float64(b)/(1<<20))
	}
	return fmt.Sprintf("%.1f GiB", float64(b)/(1<<30))
}

// readCacheHoldState reads the state file; nil without one.
func readCacheHoldState(path string) (*cacheHoldState, error) {
	st, _, err := readCacheHoldStateBytes(path)
	return st, err
}

// readCacheHoldStateBytes also returns the file's bytes, so a caller can
// remove exactly the file it judged.
func readCacheHoldStateBytes(path string) (*cacheHoldState, []byte, error) {
	data, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil, nil
	}
	if err != nil {
		return nil, nil, err
	}
	var st cacheHoldState
	if err := json.Unmarshal(data, &st); err != nil {
		return nil, data, fmt.Errorf("unreadable cache hold state %s: %w", path, err)
	}
	return &st, data, nil
}

// cacheHoldAlive says whether the process the state names still runs: the
// same PID with the same start time. A PID of 0 or 1 never matches, so a
// corrupt file can never make release signal a process group or init.
func cacheHoldAlive(st *cacheHoldState, startTime func(int) string) bool {
	return st != nil && st.PID > 1 && st.Start != "" && startTime(st.PID) == st.Start
}

// removeCacheHoldStateIf removes path only while it still holds judged: a
// helper that claimed the file since it was read keeps its state.
func removeCacheHoldStateIf(path string, judged []byte) error {
	now, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		return err
	}
	if !bytes.Equal(now, judged) {
		return nil
	}
	if err := os.Remove(path); err != nil && !errors.Is(err, os.ErrNotExist) {
		return err
	}
	return nil
}

// liveCacheHold returns the running hold, or nil. A state file whose process
// is gone (or unreadable) is removed, and stale names it for the caller.
func liveCacheHold(path string, startTime func(int) string) (st *cacheHoldState, stale *cacheHoldState, err error) {
	st, data, err := readCacheHoldStateBytes(path)
	if err != nil {
		if data == nil {
			return nil, nil, err
		}
		if rmErr := removeCacheHoldStateIf(path, data); rmErr != nil {
			return nil, nil, err
		}
		return nil, &cacheHoldState{Note: err.Error()}, nil
	}
	if st == nil {
		return nil, nil, nil
	}
	if cacheHoldAlive(st, startTime) {
		return st, nil, nil
	}
	if err := removeCacheHoldStateIf(path, data); err != nil {
		return nil, nil, err
	}
	return nil, st, nil
}

// heldCacheHold is the running hold of exactly this model, or nil: the state's
// process runs, it names the model as launch resolves it, and it holds the
// same shard files at the same sizes. Any phase counts, also a hold that has
// locked nothing yet. It never removes anything.
func heldCacheHold(cacheDir, modelPath, modelDir string, startTime func(int) string) *cacheHoldState {
	st, err := readCacheHoldState(cacheHoldStatePath(cacheDir))
	if err != nil || !cacheHoldAlive(st, startTime) {
		return nil
	}
	key := cacheHoldModelKey(modelPath, modelDir)
	if st.Model != key {
		return nil
	}
	files, _, err := modelstore.ResolveGGUFShardFiles(key)
	if err != nil || len(files) != len(st.Files) || len(st.Sizes) != len(st.Files) {
		return nil
	}
	for i, f := range files {
		fi, err := os.Stat(f)
		if err != nil || f != st.Files[i] || fi.Size() != st.Sizes[i] {
			return nil
		}
	}
	return st
}

// cacheHoldRef is a launch's link to the hold of its model. Every use re-reads
// the state file, so a hold that is still locking, or was released during the
// launch, counts with what it holds at that moment.
type cacheHoldRef struct {
	cacheDir, modelPath, modelDir string
	startTime                     func(int) string
	// creditedMB is what the launch's host RAM reading was raised by.
	creditedMB int
}

// current is the hold now, or nil once it is gone.
func (r *cacheHoldRef) current() *cacheHoldState {
	if r == nil {
		return nil
	}
	return heldCacheHold(r.cacheDir, r.modelPath, r.modelDir, r.startTime)
}

// creditMB is the credit for a MemAvailable reading of availableMB taken now:
// the hold's locked MiB, at most the launch's settled credit, and never so much
// that the reading would pass totalMB (0 = unknown).
func (r *cacheHoldRef) creditMB(availableMB, totalMB int) int {
	st := r.current()
	if st == nil {
		return 0
	}
	credit := min(int(st.Locked>>20), r.creditedMB)
	if totalMB > 0 {
		credit = min(credit, totalMB-availableMB)
	}
	return max(0, credit)
}

// applyCacheHoldCredit is the first step of the hold credit, before any plan
// exists. Locked pages leave MemAvailable (the kernel moves them to the
// unevictable list), although the server's own mapping shares those of them
// the plan keeps in host RAM; without a credit a hold would shrink the plan or
// refuse it. This step raises caps.RAM.FreeMB by all of this model's locked
// bytes (never past MemTotal), so the first plan is the plan without the hold;
// trimCacheHoldCredit then cuts the credit to that plan's host weights. It
// returns the launch's link to the hold, nil without one, and prints nothing.
func applyCacheHoldCredit(caps *detect.Capabilities, cacheDir, modelPath, modelDir string, startTime func(int) string) *cacheHoldRef {
	ref := &cacheHoldRef{cacheDir: cacheDir, modelPath: modelPath, modelDir: modelDir, startTime: startTime, creditedMB: math.MaxInt}
	if caps == nil || ref.current() == nil {
		return nil
	}
	ref.creditedMB = ref.creditMB(caps.RAM.FreeMB, caps.RAM.TotalMB)
	caps.RAM.FreeMB += ref.creditedMB
	return ref
}

// planHostWeightsMB is the weight bytes a plan keeps in host RAM, from the
// figures the planner already computes: every weight for a CPU-only plan, the
// CPU-resident routed experts otherwise (0 where the planner derives none,
// which only makes the credit smaller).
func planHostWeightsMB(s *placement.Strategy, model *placement.ModelProfile) int {
	if s == nil {
		return 0
	}
	if s.Type == placement.CPUOnly && model != nil {
		return int((model.SizeBytes - model.SparseLookupBytes) >> 20)
	}
	return max(0, s.ReclaimableHostWeightsMB)
}

// trimCacheHoldCredit is the second step, run on the launch's first plan. The
// hold locks every weight outside the lookup tables, also those the plan
// uploads to GPUs, whose pages a launch without a hold could reclaim. Only the
// locked bytes the plan keeps in host RAM are shared with the server, so the
// credit becomes min(locked, the plan's host weights) and the GPU-tensor
// pages count as used. When that lowers the credit, caps is lowered by the
// difference and the plan recomputed, until the credit is within the host
// weights of the plan in use (three rounds at most; the last plan stands
// with its own host weights as the credit). It prints the launch's one hold line.
func trimCacheHoldCredit(ref *cacheHoldRef, caps *detect.Capabilities, model *placement.ModelProfile, strategy *placement.Strategy,
	compute func() (*placement.Strategy, error), note func(string)) (*placement.Strategy, error) {
	if ref == nil || caps == nil {
		return strategy, nil
	}
	lower := func(to int) {
		if to < ref.creditedMB {
			caps.RAM.FreeMB -= ref.creditedMB - to
			ref.creditedMB = to
		}
	}
	for round := 0; ; round++ {
		allowed := min(ref.creditedMB, planHostWeightsMB(strategy, model))
		if allowed >= ref.creditedMB {
			break
		}
		lower(allowed)
		if round == 2 {
			break
		}
		next, err := compute()
		if err != nil {
			return nil, err
		}
		strategy = next
	}
	lower(min(ref.creditedMB, planHostWeightsMB(strategy, model)))
	st := ref.current()
	heldMB := 0
	phase := "released"
	pid := 0
	if st != nil {
		heldMB, phase, pid = int(st.Locked>>20), st.Phase, st.PID
	}
	line := fmt.Sprintf("[cache] hold pid %d keeps %d MiB of this model locked (%s); credited %d MiB of it back to host RAM, the plan's host-resident weights (see ggrun cache status)", pid, heldMB, phase, ref.creditedMB)
	if phase == "locking" {
		line += "; the hold is still locking, so available RAM can keep falling during this launch"
	}
	note(line)
	return strategy, nil
}

// cacheHoldAvailableMB is a MemAvailable reader with the hold's current
// credit added, for the re-reads the containment check makes after planning.
func cacheHoldAvailableMB(read func() int, ref *cacheHoldRef, totalMB int) func() int {
	if ref == nil {
		return read
	}
	return func() int {
		now := read()
		if now <= 0 {
			return 0
		}
		return now + ref.creditMB(now, totalMB)
	}
}

// cacheHoldLoadModeWarning is printed by every hold: the hold helps only a
// launch that maps the model.
const cacheHoldLoadModeWarning = "[cache] warning: the hold shares its pages only with a server that maps the model (ggrun's default load mode). " +
	"--no-mmap, --load-mode none, mlock or dio copy the weights instead, so they would be held twice; ggrun launch refuses such a start while this hold runs"

// cacheHoldLoadModeCheck runs before every backend start of a launch whose
// model a hold covers, whatever the hold has locked so far. Its pages are
// shared only when the server maps the model: a copying (--no-mmap,
// --load-mode none or mlock) or direct-I/O (--load-mode dio) start would hold
// the bytes twice, so it is refused. "auto" may or may not map, so it is
// started with a warning.
func cacheHoldLoadModeCheck(ref *cacheHoldRef, args []string, warn func(string)) error {
	st := ref.current()
	if st == nil {
		return nil
	}
	mode, err := server.ParseLoadMode(args)
	if err != nil {
		return nil // the backend reports an unknown mode itself
	}
	mapped, known := mode.Mapped()
	switch {
	case known && !mapped:
		return fmt.Errorf("ggrun cache hold pid %d covers this model (%s locked, %s), but this start loads it with --load-mode %s, which copies the weights instead of mapping the held pages, so they would be held twice; run ggrun cache release first, or launch with --mmap",
			st.PID, cacheSize(st.Locked), st.Phase, mode.Spelling())
	case !known:
		warn(fmt.Sprintf("[cache] this start uses --load-mode %s, which maps the model only where every device supports it; otherwise the %s held by pid %d are copied and held twice", mode.Spelling(), cacheSize(st.Locked), st.PID))
	}
	return nil
}

// writeCacheHoldState writes st atomically. With claim it creates the file
// only when none exists (link of a complete temp file), so two helpers can
// never both own it.
func writeCacheHoldState(path string, st *cacheHoldState, claim bool) error {
	data, err := json.MarshalIndent(st, "", "  ")
	if err != nil {
		return err
	}
	tmp := fmt.Sprintf("%s.%d.tmp", path, os.Getpid())
	if err := os.WriteFile(tmp, append(data, '\n'), 0o644); err != nil {
		return err
	}
	defer os.Remove(tmp)
	if claim {
		return os.Link(tmp, path)
	}
	return os.Rename(tmp, path)
}
