package main

import (
	"errors"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/raketenkater/ggrun/pkg/detect"
	"github.com/raketenkater/ggrun/pkg/gguf"
	"github.com/raketenkater/ggrun/pkg/placement"
)

func TestCacheHoldRangesExcludeSparseTablesPageInward(t *testing.T) {
	files := []string{"/m/x-00001-of-00002.gguf", "/m/x-00002-of-00002.gguf"}
	sizes := []int64{10000, 30000}
	// The table starts and ends mid-page: the pages it touches stay unlocked.
	sparse := []placement.SparseLookupRange{{Shard: "x-00002-of-00002.gguf", Offset: 5000, Bytes: 10000}}
	got, excluded, err := cacheHoldRanges(files, sizes, sparse, 10000, nil, 4096)
	if err != nil || excluded != 10000 {
		t.Fatal(excluded, err)
	}
	want := []cacheHoldRange{
		{Path: files[0], Offset: 0, Bytes: 10000}, // whole first shard, EOF not rounded
		{Path: files[1], Offset: 0, Bytes: 4096},  // [0,5000) shrunk to [0,4096)
		{Path: files[1], Offset: 16384, Bytes: 30000 - 16384},
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("ranges = %+v\nwant %+v", got, want)
	}
	for _, r := range got {
		if r.Path == files[1] && r.Offset < 15000 && r.Offset+r.Bytes > 5000 {
			t.Fatalf("range %+v overlaps the sparse table", r)
		}
	}
}

// Lookup tensors found by name are excluded beside the parser's ranges, and an
// overlap between the two is excluded once.
func TestCacheHoldRangesExcludeLookupTensorsByName(t *testing.T) {
	files := []string{"/m/a.gguf", "/m/b.gguf"}
	tables := map[string][]gguf.TensorRange{
		"/m/a.gguf": {{Name: "token_embd.weight", Offset: 0, Bytes: 8192}, {Name: "blk.0.engram_embd.weight", Offset: 8192, Bytes: 8192}},
		"/m/b.gguf": {{Name: "per_layer_token_embd.weight", Offset: 4096, Bytes: 16384}, {Name: "output.weight", Offset: 20480, Bytes: 4096}},
	}
	lookup, err := cacheHoldLookupRanges(files, func(f string) ([]gguf.TensorRange, error) { return tables[f], nil })
	if err != nil || len(lookup) != 1 || lookup[0] != (placement.SparseLookupRange{Shard: "b.gguf", Offset: 4096, Bytes: 16384}) {
		t.Fatalf("lookup %+v %v", lookup, err)
	}
	sparse := []placement.SparseLookupRange{{Shard: "a.gguf", Offset: 8192, Bytes: 8192}, {Shard: "b.gguf", Offset: 8192, Bytes: 4096}}
	got, excluded, err := cacheHoldRanges(files, []int64{16384, 24576}, sparse, 12288, lookup, 4096)
	if err != nil {
		t.Fatal(err)
	}
	want := []cacheHoldRange{{Path: "/m/a.gguf", Offset: 0, Bytes: 8192}, {Path: "/m/b.gguf", Offset: 0, Bytes: 4096}, {Path: "/m/b.gguf", Offset: 20480, Bytes: 4096}}
	if !reflect.DeepEqual(got, want) || excluded != 8192+16384 {
		t.Fatalf("ranges %+v excluded %d", got, excluded)
	}
	if _, err := cacheHoldLookupRanges(files, func(string) ([]gguf.TensorRange, error) { return nil, errors.New("bad table") }); err == nil {
		t.Fatal("an unreadable tensor table must refuse the hold")
	}
}

func TestCacheHoldRangesRefuseUnlocatedTables(t *testing.T) {
	files, sizes := []string{"/m/a.gguf"}, []int64{1 << 20}
	for name, tc := range map[string]struct {
		ranges []placement.SparseLookupRange
		bytes  int64
	}{
		"no ranges":      {nil, 4096},
		"short sum":      {[]placement.SparseLookupRange{{Shard: "a.gguf", Offset: 0, Bytes: 100}}, 4096},
		"unknown shard":  {[]placement.SparseLookupRange{{Shard: "b.gguf", Offset: 0, Bytes: 4096}}, 4096},
		"past file end":  {[]placement.SparseLookupRange{{Shard: "a.gguf", Offset: 1<<20 - 10, Bytes: 4096}}, 4096},
		"negative bytes": {[]placement.SparseLookupRange{{Shard: "a.gguf", Offset: 0, Bytes: -1}}, -1},
	} {
		if got, _, err := cacheHoldRanges(files, sizes, tc.ranges, tc.bytes, nil, 4096); err == nil {
			t.Errorf("%s: want a refusal, got %+v", name, got)
		}
	}
}

func TestCacheHoldBudgetCapsAndRefusals(t *testing.T) {
	const gib = int64(1) << 30
	for _, tc := range []struct {
		name                                string
		planned, requested, memlock, memTot int64
		want                                int64
		why                                 string
	}{
		{"whole plan", 100 * gib, 0, math.MaxInt64, 256 * gib, 100 * gib, "the whole plan"},
		{"memlock", 185 * gib, 0, 180 * gib, 212 * gib, 179 * gib, "the memlock limit minus 1 GiB"},
		{"ram", 185 * gib, 0, math.MaxInt64, 200 * gib, 168 * gib, "MemTotal minus 32 GiB"},
		{"user", 185 * gib, 50 * gib, 180 * gib, 212 * gib, 50 * gib, "--budget-gib"},
		{"user above limits", 185 * gib, 500 * gib, 180 * gib, 212 * gib, 179 * gib, "the memlock limit minus 1 GiB"},
	} {
		got, why, err := cacheHoldBudget(tc.planned, tc.requested, tc.memlock, tc.memTot)
		if err != nil || got != tc.want || why != tc.why {
			t.Errorf("%s: budget %d %q %v, want %d %q", tc.name, got, why, err, tc.want, tc.why)
		}
	}
	// The distro default memlock limit (8 MiB) leaves nothing: a clear refusal
	// that names the limit and the fix.
	_, _, err := cacheHoldBudget(100*gib, 0, 8<<20, 212*gib)
	if err == nil || !strings.Contains(err.Error(), "RLIMIT_MEMLOCK") || !strings.Contains(err.Error(), "Raise the memlock limit") {
		t.Fatalf("small memlock: %v", err)
	}
	if _, _, err := cacheHoldBudget(100*gib, 0, math.MaxInt64, 16*gib); err == nil {
		t.Fatal("RAM below the reserve must refuse")
	}
	if _, _, err := cacheHoldBudget(0, 0, math.MaxInt64, 212*gib); err == nil {
		t.Fatal("an empty plan must refuse")
	}
}

func TestLockCacheHoldRangesInOrderUntilBudget(t *testing.T) {
	ranges := []cacheHoldRange{{Path: "a", Offset: 0, Bytes: 10}, {Path: "b", Offset: 100, Bytes: 10}}
	type call struct {
		path   string
		off, n int64
	}
	var calls []call
	fake := func(p string, off, n int64) error { calls = append(calls, call{p, off, n}); return nil }
	never := func() bool { return false }
	var progress []int64
	locked, note := lockCacheHoldRanges(ranges, 14, 4, fake, never, func(n int64) { progress = append(progress, n) })
	if locked != 14 || !strings.Contains(note, "budget") || !strings.Contains(note, "b offset 104") {
		t.Fatalf("locked %d note %q", locked, note)
	}
	want := []call{{"a", 0, 4}, {"a", 4, 4}, {"a", 8, 2}, {"b", 100, 4}}
	if !reflect.DeepEqual(calls, want) || !reflect.DeepEqual(progress, []int64{4, 8, 10, 14}) {
		t.Fatalf("calls %+v progress %v", calls, progress)
	}

	// A failed lock keeps what is locked and says why.
	n := 0
	failing := func(string, int64, int64) error {
		if n++; n == 2 {
			return errors.New("ENOMEM")
		}
		return nil
	}
	if locked, note := lockCacheHoldRanges(ranges, 100, 4, failing, never, func(int64) {}); locked != 4 || !strings.Contains(note, "ENOMEM") {
		t.Fatalf("failing lock: %d %q", locked, note)
	}
	// Everything within the budget: no note.
	if locked, note := lockCacheHoldRanges(ranges, 100, 4, fake, never, func(int64) {}); locked != 20 || note != "" {
		t.Fatalf("full lock: %d %q", locked, note)
	}
	if locked, _ := lockCacheHoldRanges(ranges, 100, 4, fake, func() bool { return true }, func(int64) {}); locked != 0 {
		t.Fatalf("stopped lock locked %d", locked)
	}
}

func TestLiveCacheHoldRemovesStaleState(t *testing.T) {
	dir := t.TempDir()
	path := cacheHoldStatePath(dir)
	startTimes := map[int]string{4242: "777"}
	startTime := func(pid int) string { return startTimes[pid] }

	write := func(st cacheHoldState) {
		t.Helper()
		if err := writeCacheHoldState(path, &st, false); err != nil {
			t.Fatal(err)
		}
	}
	write(cacheHoldState{PID: 4242, Start: "777", Model: "/m/a.gguf"})
	if live, stale, err := liveCacheHold(path, startTime); err != nil || stale != nil || live == nil || live.Model != "/m/a.gguf" {
		t.Fatalf("live hold: %+v %+v %v", live, stale, err)
	}
	// Same PID, another start time: a reused PID, so the state is stale.
	for _, st := range []cacheHoldState{{PID: 4242, Start: "778"}, {PID: 9999, Start: "1"}, {PID: 1, Start: ""}, {PID: 0}, {PID: -1}} {
		write(st)
		live, stale, err := liveCacheHold(path, startTime)
		if err != nil || live != nil || stale == nil {
			t.Fatalf("%+v: live %+v stale %+v err %v", st, live, stale, err)
		}
		if _, err := os.Stat(path); !os.IsNotExist(err) {
			t.Fatalf("%+v: stale state file kept", st)
		}
	}
	// An unreadable file is removed too.
	if err := os.WriteFile(path, []byte("{"), 0o644); err != nil {
		t.Fatal(err)
	}
	if live, stale, err := liveCacheHold(path, startTime); err != nil || live != nil || stale == nil || stale.Note == "" {
		t.Fatalf("corrupt state: %+v %+v %v", live, stale, err)
	}
}

// Invariant: the hold credit is min(locked bytes of the exact held model, the
// plan's host-resident weights). The first step credits all locked bytes, so
// the first plan is the plan without the hold; the trim then cuts it to the
// plan's host weights, so GPU-tensor pages stay counted as used.
func TestCacheHoldCreditIsLockedCappedByHostWeights(t *testing.T) {
	dir := t.TempDir()
	model := filepath.Join(dir, "m.gguf")
	other := filepath.Join(dir, "other.gguf")
	for _, p := range []string{model, other} {
		if err := os.WriteFile(p, make([]byte, 8192), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	starts := map[int]string{4242: "777"}
	startTime := func(pid int) string { return starts[pid] }
	writeState := func(st cacheHoldState) {
		t.Helper()
		if err := writeCacheHoldState(cacheHoldStatePath(dir), &st, false); err != nil {
			t.Fatal(err)
		}
	}
	// 3072 MiB held; MemAvailable without the hold would read 100000.
	live := cacheHoldState{PID: 4242, Start: "777", Model: model, Locked: 3072 << 20, Phase: "held", Files: []string{model}, Sizes: []int64{8192}}
	writeState(live)
	const withoutHold = 100000
	caps := &detect.Capabilities{RAM: detect.RAMInfo{TotalMB: 200000, FreeMB: withoutHold - 3072}}
	ref := applyCacheHoldCredit(caps, dir, model, "", startTime)
	if ref == nil || caps.RAM.FreeMB != withoutHold {
		t.Fatalf("first step: ref %v free %d", ref, caps.RAM.FreeMB)
	}

	// The hold is larger than the plan's host weights (1000 MiB of CPU
	// experts): only the host weights are credited, and the plan is
	// recomputed on the lowered reading.
	plans := []*placement.Strategy{{Type: placement.MoEOffload, ReclaimableHostWeightsMB: 1000}}
	computed := 0
	compute := func() (*placement.Strategy, error) {
		computed++
		return &placement.Strategy{Type: placement.MoEOffload, ReclaimableHostWeightsMB: 1000}, nil
	}
	var notes []string
	note := func(s string) { notes = append(notes, s) }
	got, err := trimCacheHoldCredit(ref, caps, nil, plans[0], compute, note)
	if err != nil || got == nil || computed != 1 {
		t.Fatalf("trim: %v %v computed %d", got, err, computed)
	}
	if ref.creditedMB != 1000 || caps.RAM.FreeMB != withoutHold-3072+1000 {
		t.Fatalf("credited %d free %d", ref.creditedMB, caps.RAM.FreeMB)
	}
	if len(notes) != 1 || !strings.Contains(notes[0], "keeps 3072 MiB") || !strings.Contains(notes[0], "credited 1000 MiB") {
		t.Fatalf("launch line %q", notes)
	}

	// Host weights above the hold: the credit stays the locked bytes, no
	// re-plan.
	caps = &detect.Capabilities{RAM: detect.RAMInfo{TotalMB: 200000, FreeMB: withoutHold - 3072}}
	ref = applyCacheHoldCredit(caps, dir, model, "", startTime)
	computed = 0
	if _, err := trimCacheHoldCredit(ref, caps, nil, &placement.Strategy{Type: placement.MoEOffload, ReclaimableHostWeightsMB: 5000}, compute, note); err != nil || computed != 0 || ref.creditedMB != 3072 || caps.RAM.FreeMB != withoutHold {
		t.Fatalf("small hold: err %v computed %d credited %d free %d", err, computed, ref.creditedMB, caps.RAM.FreeMB)
	}

	// A plan with no host weights (all on GPUs) gets no credit at all.
	caps = &detect.Capabilities{RAM: detect.RAMInfo{TotalMB: 200000, FreeMB: withoutHold - 3072}}
	ref = applyCacheHoldCredit(caps, dir, model, "", startTime)
	gpuOnly := func() (*placement.Strategy, error) { return &placement.Strategy{Type: placement.SingleGPU}, nil }
	if _, err := trimCacheHoldCredit(ref, caps, nil, &placement.Strategy{Type: placement.SingleGPU}, gpuOnly, note); err != nil || ref.creditedMB != 0 || caps.RAM.FreeMB != withoutHold-3072 {
		t.Fatalf("gpu plan: err %v credited %d free %d", err, ref.creditedMB, caps.RAM.FreeMB)
	}

	// A failed re-plan fails the launch.
	caps = &detect.Capabilities{RAM: detect.RAMInfo{TotalMB: 200000, FreeMB: withoutHold - 3072}}
	ref = applyCacheHoldCredit(caps, dir, model, "", startTime)
	if _, err := trimCacheHoldCredit(ref, caps, nil, plans[0], func() (*placement.Strategy, error) { return nil, errors.New("no plan") }, note); err == nil {
		t.Fatal("a failed re-plan must be returned")
	}

	// No credit for another model, a gone helper, a changed file or no state.
	noCredit := func(name, path string) {
		t.Helper()
		caps := &detect.Capabilities{RAM: detect.RAMInfo{TotalMB: 200000, FreeMB: 5000}}
		if ref := applyCacheHoldCredit(caps, dir, path, "", startTime); ref != nil || caps.RAM.FreeMB != 5000 {
			t.Fatalf("%s: ref %v free %d", name, ref, caps.RAM.FreeMB)
		}
	}
	noCredit("another model", other)
	gone := live
	gone.Start = "778" // the PID now belongs to another process
	writeState(gone)
	noCredit("helper gone", model)
	changed := live
	changed.Sizes = []int64{4096} // not the file the helper maps
	writeState(changed)
	noCredit("file changed", model)
	noCredit("no state", filepath.Join(t.TempDir(), "m.gguf"))

	// Never past MemTotal.
	writeState(live)
	caps = &detect.Capabilities{RAM: detect.RAMInfo{TotalMB: 2000, FreeMB: 1000}}
	if ref := applyCacheHoldCredit(caps, dir, model, "", startTime); ref == nil || caps.RAM.FreeMB != 2000 {
		t.Fatalf("capped: ref %v free %d", ref, caps.RAM.FreeMB)
	}
	if _, err := os.Stat(cacheHoldStatePath(dir)); err != nil {
		t.Fatal("the launch side must never remove the state file")
	}

	// A hold that has locked nothing yet still links the launch (the
	// load-mode check needs it) but credits nothing.
	locking := live
	locking.Locked, locking.Phase = 0, "locking"
	writeState(locking)
	caps = &detect.Capabilities{RAM: detect.RAMInfo{TotalMB: 200000, FreeMB: 5000}}
	ref = applyCacheHoldCredit(caps, dir, model, "", startTime)
	if ref == nil || caps.RAM.FreeMB != 5000 {
		t.Fatalf("locking hold: ref %v free %d", ref, caps.RAM.FreeMB)
	}
	notes = nil
	if _, err := trimCacheHoldCredit(ref, caps, nil, plans[0], compute, note); err != nil || len(notes) != 1 || !strings.Contains(notes[0], "still locking") {
		t.Fatalf("locking hold line: %v %q", err, notes)
	}
}

// A CPU-only plan keeps every weight outside the lookup tables in host RAM.
func TestPlanHostWeightsMB(t *testing.T) {
	model := &placement.ModelProfile{SizeBytes: 5000 << 20, SparseLookupBytes: 1000 << 20}
	if got := planHostWeightsMB(&placement.Strategy{Type: placement.CPUOnly}, model); got != 4000 {
		t.Fatalf("cpu-only %d", got)
	}
	if got := planHostWeightsMB(&placement.Strategy{Type: placement.MoEOffload, ReclaimableHostWeightsMB: 700}, model); got != 700 {
		t.Fatalf("moe offload %d", got)
	}
	if got := planHostWeightsMB(nil, model); got != 0 {
		t.Fatalf("no plan %d", got)
	}
}

// The containment check's re-reads of MemAvailable add the hold's credit as
// it is at each reading: more as it locks, none once it is released.
func TestCacheHoldAvailableMBFollowsTheHold(t *testing.T) {
	dir := t.TempDir()
	model := filepath.Join(dir, "m.gguf")
	if err := os.WriteFile(model, make([]byte, 4096), 0o644); err != nil {
		t.Fatal(err)
	}
	startTime := func(pid int) string {
		if pid == 4242 {
			return "777"
		}
		return ""
	}
	st := cacheHoldState{PID: 4242, Start: "777", Model: model, Locked: 100 << 20, Phase: "locking", Files: []string{model}, Sizes: []int64{4096}}
	if err := writeCacheHoldState(cacheHoldStatePath(dir), &st, false); err != nil {
		t.Fatal(err)
	}
	ref := &cacheHoldRef{cacheDir: dir, modelPath: model, startTime: startTime, creditedMB: 250}
	read := cacheHoldAvailableMB(func() int { return 900 }, ref, 0)
	if got := read(); got != 1000 {
		t.Fatalf("credited reading %d", got)
	}
	st.Locked = 300 << 20
	if err := writeCacheHoldState(cacheHoldStatePath(dir), &st, false); err != nil {
		t.Fatal(err)
	}
	if got := read(); got != 1150 {
		t.Fatalf("reading while locking must stop at the settled credit: %d", got)
	}
	if err := os.Remove(cacheHoldStatePath(dir)); err != nil {
		t.Fatal(err)
	}
	if got := read(); got != 900 {
		t.Fatalf("reading after release %d", got)
	}
	if got := cacheHoldAvailableMB(func() int { return 0 }, ref, 0)(); got != 0 {
		t.Fatalf("a failed reading must stay 0, got %d", got)
	}
	if got := cacheHoldAvailableMB(func() int { return 900 }, nil, 0)(); got != 900 {
		t.Fatalf("no hold: %d", got)
	}
}

func TestCacheHoldLoadModeCheck(t *testing.T) {
	dir := t.TempDir()
	model := filepath.Join(dir, "m.gguf")
	if err := os.WriteFile(model, make([]byte, 4096), 0o644); err != nil {
		t.Fatal(err)
	}
	startTime := func(pid int) string { return map[int]string{4242: "777"}[pid] }
	// Nothing locked yet: the check still applies.
	st := cacheHoldState{PID: 4242, Start: "777", Model: model, Phase: "locking", Files: []string{model}, Sizes: []int64{4096}}
	if err := writeCacheHoldState(cacheHoldStatePath(dir), &st, false); err != nil {
		t.Fatal(err)
	}
	ref := &cacheHoldRef{cacheDir: dir, modelPath: model, startTime: startTime}
	base := []string{"llama-server", "-m", "m.gguf"}
	with := func(extra ...string) []string { return append(append([]string(nil), base...), extra...) }
	var warned []string
	warn := func(s string) { warned = append(warned, s) }
	for _, args := range [][]string{base, with("--mmap"), with("--load-mode", "mmap"), with("--load-mode=mmap+mlock"), with("--no-mmap", "--mmap")} {
		if err := cacheHoldLoadModeCheck(ref, args, warn); err != nil {
			t.Fatalf("%q: %v", args, err)
		}
	}
	if len(warned) != 0 {
		t.Fatalf("mapped starts warned: %q", warned)
	}
	copying := [][]string{with("--no-mmap"), with("--load-mode", "none"), with("--load-mode", "dio"), with("-lm", "mlock"), with("--no-mmap", "--mlock")}
	for _, args := range copying {
		err := cacheHoldLoadModeCheck(ref, args, warn)
		if err == nil || !strings.Contains(err.Error(), "ggrun cache release") {
			t.Fatalf("%q: want a refusal, got %v", args, err)
		}
		if err := cacheHoldLoadModeCheck(nil, args, warn); err != nil {
			t.Fatalf("%q without a hold: %v", args, err)
		}
	}
	if err := cacheHoldLoadModeCheck(ref, with("--load-mode", "auto"), warn); err != nil || len(warned) != 1 {
		t.Fatalf("auto: %v, warnings %q", err, warned)
	}
	// Released during the launch: nothing left to protect.
	if err := os.Remove(cacheHoldStatePath(dir)); err != nil {
		t.Fatal(err)
	}
	if err := cacheHoldLoadModeCheck(ref, copying[0], warn); err != nil {
		t.Fatalf("released hold still refuses: %v", err)
	}
}

// A helper that claimed the state file after it was judged stale keeps it.
func TestRemoveCacheHoldStateIfKeepsANewClaim(t *testing.T) {
	path := cacheHoldStatePath(t.TempDir())
	if err := os.WriteFile(path, []byte(`{"pid":2}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := removeCacheHoldStateIf(path, []byte(`{"pid":1}`)); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(path); err != nil {
		t.Fatal("a newer state file was removed")
	}
	if err := removeCacheHoldStateIf(path, []byte(`{"pid":2}`)); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(path); !os.IsNotExist(err) {
		t.Fatal("the judged state file was kept")
	}
}
