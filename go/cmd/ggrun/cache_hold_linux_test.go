//go:build linux

package main

import (
	"bytes"
	"encoding/binary"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// writeEngramGGUF writes a small deepseek41 GGUF with two lookup tables:
// blk.0.engram_embd, a sparse lookup range the parser reports, and
// per_layer_token_embd, which the parser counts as a token embedding (the
// layout of real DeepSeek-V4.1 exports). F32 tensors; offsets are relative to
// the data start. It returns the tables' absolute [offset, bytes] pairs.
func writeEngramGGUF(t *testing.T, path string) (tables [][2]int64, fileSize int64) {
	t.Helper()
	type tensor struct {
		name   string
		elems  uint64
		offset uint64
	}
	tensors := []tensor{
		{"token_embd.weight", 4096, 0},
		{"blk.0.attn_q.weight", 2048, 16384},
		{"blk.0.engram_embd.weight", 8192, 24576}, // 32768 bytes
		{"blk.0.ffn_gate_exps.weight", 4096, 57344},
		{"output.weight", 2048, 73728},
		{"per_layer_token_embd.weight", 4096, 81920}, // 16384 bytes, to the end
	}
	dataSize := 81920 + 4096*4
	const align = 32
	buf := new(bytes.Buffer)
	w := func(v any) { _ = binary.Write(buf, binary.LittleEndian, v) }
	str := func(s string) { w(uint64(len(s))); buf.WriteString(s) }
	buf.WriteString("GGUF")
	w(uint32(3))
	w(uint64(len(tensors)))
	w(uint64(3))
	str("general.architecture")
	w(uint32(8))
	str("deepseek41")
	str("general.alignment")
	w(uint32(4))
	w(uint32(align))
	str("deepseek41.engram.layer_ids")
	w(uint32(9)) // array
	w(uint32(5)) // of int32
	w(uint64(1))
	w(int32(0))
	for _, tn := range tensors {
		str(tn.name)
		w(uint32(1))
		w(tn.elems)
		w(uint32(0)) // F32
		w(tn.offset)
	}
	dataStart := (buf.Len() + align - 1) / align * align
	buf.Write(make([]byte, dataStart-buf.Len()+dataSize))
	if err := os.WriteFile(path, buf.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	return [][2]int64{{int64(dataStart) + 24576, 32768}, {int64(dataStart) + 81920, 16384}}, int64(buf.Len())
}

func testCacheHoldEnv(t *testing.T, cacheDir string, memlock int64) cacheHoldEnv {
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	return cacheHoldEnv{
		out: new(bytes.Buffer), cacheDir: cacheDir, exe: exe,
		memlock: func() int64 { return memlock }, memTotal: func() int64 { return 256 << 30 },
		startTime: procStartTime, poll: 20 * time.Millisecond, stopWait: 5 * time.Second,
	}
}

// The real parser's sparse ranges and the tensor table's lookup tensors reach
// the plan: every byte of the file is planned except the tables' pages.
func TestCacheHoldPlanFromSyntheticGGUFSkipsLookupTables(t *testing.T) {
	model := filepath.Join(t.TempDir(), "engram.gguf")
	tables, size := writeEngramGGUF(t, model)
	env := testCacheHoldEnv(t, t.TempDir(), math.MaxInt64)
	plan, _, err := env.planCacheHold(model, 0)
	if err != nil {
		t.Fatal(err)
	}
	tBytes := tables[0][1] + tables[1][1]
	if plan.Sparse != tBytes {
		t.Fatalf("excluded bytes %d, want %d", plan.Sparse, tBytes)
	}
	page := int64(os.Getpagesize())
	var planned int64
	for _, r := range plan.Ranges {
		for _, tb := range tables {
			if r.Offset < tb[0]+tb[1] && r.Offset+r.Bytes > tb[0] {
				t.Fatalf("range %+v overlaps the table [%d,%d)", r, tb[0], tb[0]+tb[1])
			}
		}
		planned += r.Bytes
	}
	if planned != plan.Planned || planned < size-tBytes-3*page || planned > size-tBytes {
		t.Fatalf("planned %d (sum %d) of %d-byte file with %d table bytes", plan.Planned, planned, size, tBytes)
	}

	// The memlock refusal happens before any helper starts.
	small := testCacheHoldEnv(t, t.TempDir(), 8<<20)
	if err := small.hold([]string{model}); err == nil || !strings.Contains(err.Error(), "Raise the memlock limit") {
		t.Fatalf("small memlock hold: %v", err)
	}
	if _, err := os.Stat(cacheHoldStatePath(small.cacheDir)); !os.IsNotExist(err) {
		t.Fatal("a refused hold must not leave a state file")
	}
}

// End to end with the real helper (this test binary re-executed) and real but
// tiny mlock calls: hold, a repeated hold is a no-op, another model is
// refused, status, then release by PID and start time.
func TestCacheHoldHelperHoldsAndReleases(t *testing.T) {
	if memlockLimit() < 1<<20 {
		t.Skip("memlock limit below 1 MiB")
	}
	dir := t.TempDir()
	model := filepath.Join(dir, "engram.gguf")
	writeEngramGGUF(t, model)
	other := filepath.Join(dir, "other.gguf")
	writeEngramGGUF(t, other)
	cacheDir := filepath.Join(dir, "cache")
	env := testCacheHoldEnv(t, cacheDir, math.MaxInt64)
	out := env.out.(*bytes.Buffer)

	if err := env.hold([]string{model, "--budget-gib", "1"}); err != nil {
		t.Fatalf("hold: %v\n%s\nlog: %s", err, out, cacheHoldLogTail(filepath.Join(cacheDir, cacheHoldLogName)))
	}
	if !strings.Contains(out.String(), "warning: the hold shares its pages only with a server that maps the model") {
		t.Fatalf("hold printed no load-mode warning:\n%s", out)
	}
	st, err := readCacheHoldState(cacheHoldStatePath(cacheDir))
	if err != nil || st == nil || st.Phase != "held" || st.Locked != st.Planned || st.Model != model {
		t.Fatalf("state %+v %v\n%s", st, err, out)
	}
	t.Cleanup(func() { _ = stopCacheHold(st, procStartTime, time.Second) })
	if !cacheHoldAlive(st, procStartTime) {
		t.Fatalf("helper pid %d not alive", st.PID)
	}
	if h := heldCacheHold(cacheDir, model, "", procStartTime); h == nil || h.PID != st.PID {
		t.Fatalf("launch does not see the hold of its model: %+v", h)
	}
	if h := heldCacheHold(cacheDir, other, "", procStartTime); h != nil {
		t.Fatalf("launch of another model sees the hold: %+v", h)
	}
	if err := env.hold([]string{model}); err != nil || !strings.Contains(out.String(), "nothing to do") {
		t.Fatalf("second hold: %v\n%s", err, out)
	}
	if err := env.hold([]string{other}); err == nil || !strings.Contains(err.Error(), "release first") {
		t.Fatalf("hold of another model: %v", err)
	}
	if err := env.status(); err != nil || !strings.Contains(out.String(), "held:") {
		t.Fatalf("status: %v\n%s", err, out)
	}
	if err := env.release([]string{other}); err == nil {
		t.Fatal("release naming another model must refuse")
	}
	if err := env.release([]string{model}); err != nil {
		t.Fatalf("release: %v", err)
	}
	if cacheHoldAlive(st, procStartTime) {
		t.Fatalf("helper pid %d still alive after release", st.PID)
	}
	if _, err := os.Stat(cacheHoldStatePath(cacheDir)); !os.IsNotExist(err) {
		t.Fatal("state file kept after release")
	}
}

// Release signals only the process with the recorded start time: a reused
// PID survives and only the state file goes.
func TestCacheHoldReleaseChecksStartTime(t *testing.T) {
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	idle := exec.Command(exe, testIdleServerArg)
	if err := idle.Start(); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = idle.Process.Kill(); _ = idle.Wait() })
	pid := idle.Process.Pid
	start := procStartTime(pid)
	cacheDir := t.TempDir()
	env := testCacheHoldEnv(t, cacheDir, math.MaxInt64)
	path := cacheHoldStatePath(cacheDir)

	if err := writeCacheHoldState(path, &cacheHoldState{PID: pid, Start: start + "1", Model: "/m/a.gguf"}, false); err != nil {
		t.Fatal(err)
	}
	if err := env.release(nil); err != nil {
		t.Fatal(err)
	}
	if procStartTime(pid) != start {
		t.Fatal("release signalled a process whose start time differs")
	}
	if _, err := os.Stat(path); !os.IsNotExist(err) {
		t.Fatal("stale state file kept")
	}

	if err := writeCacheHoldState(path, &cacheHoldState{PID: pid, Start: start, Model: "/m/a.gguf"}, false); err != nil {
		t.Fatal(err)
	}
	done := make(chan struct{})
	go func() { _ = idle.Wait(); close(done) }()
	if err := env.release(nil); err != nil {
		t.Fatal(err)
	}
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("matching process not stopped")
	}
	if _, err := os.Stat(path); !os.IsNotExist(err) {
		t.Fatal("state file kept after release")
	}
}

func TestParseCacheHoldArgs(t *testing.T) {
	if m, b, err := parseCacheHoldArgs([]string{"--budget-gib=2.5", "m.gguf"}); err != nil || m != "m.gguf" || b != 5<<29 {
		t.Fatalf("%q %d %v", m, b, err)
	}
	for _, bad := range [][]string{nil, {"--budget-gib"}, {"m", "--budget-gib", "0"}, {"m", "--x"}, {"a", "b"}} {
		if _, _, err := parseCacheHoldArgs(bad); err == nil {
			t.Errorf("%q: want an error", bad)
		}
	}
}
