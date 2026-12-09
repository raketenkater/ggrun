package server

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

// fakeProc is a minimal /proc: status (PPid, RssFile), io (read_bytes,
// rchar), cgroup, fd links and fdinfo positions per pid.
type fakeProc struct {
	t    *testing.T
	root string
}

func newFakeProc(t *testing.T) *fakeProc {
	t.Helper()
	return &fakeProc{t: t, root: t.TempDir()}
}

func (f *fakeProc) write(pid int, name, body string) {
	f.t.Helper()
	dir := filepath.Join(f.root, fmt.Sprint(pid))
	if err := os.MkdirAll(filepath.Dir(filepath.Join(dir, name)), 0o755); err != nil {
		f.t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0o644); err != nil {
		f.t.Fatal(err)
	}
}

func (f *fakeProc) status(pid, ppid int, rssFileKB int64) {
	body := fmt.Sprintf("Name:\tx\nPPid:\t%d\n", ppid)
	if rssFileKB >= 0 {
		body += fmt.Sprintf("RssFile:\t%d kB\n", rssFileKB)
	}
	f.write(pid, "status", body)
}

func (f *fakeProc) io(pid int, readBytes, rchar int64) {
	f.write(pid, "io", fmt.Sprintf("rchar: %d\nwchar: 0\nread_bytes: %d\nwrite_bytes: 0\n", rchar, readBytes))
}

func (f *fakeProc) fd(pid int, fd, target string, pos int64) {
	f.t.Helper()
	dir := filepath.Join(f.root, fmt.Sprint(pid), "fd")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		f.t.Fatal(err)
	}
	_ = os.Remove(filepath.Join(dir, fd))
	if err := os.Symlink(target, filepath.Join(dir, fd)); err != nil {
		f.t.Fatal(err)
	}
	f.write(pid, filepath.Join("fdinfo", fd), fmt.Sprintf("pos:\t%d\nflags:\t0100000\n", pos))
}

// fakeCachestat serves per-path page-cache states that tests move.
type fakeCachestat struct {
	mu      sync.Mutex
	pages   map[string][2]int64 // path -> cache, evicted
	opened  []string
	failAll bool
}

func (c *fakeCachestat) set(path string, cache, evicted int64) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.pages[path] = [2]int64{cache, evicted}
}

func (c *fakeCachestat) open(path string) (cachestatReader, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.failAll {
		return nil, errors.ErrUnsupported
	}
	c.opened = append(c.opened, path)
	return fakeShard{c: c, path: path}, nil
}

type fakeShard struct {
	c    *fakeCachestat
	path string
}

func (s fakeShard) Pages() (int64, int64, error) {
	s.c.mu.Lock()
	defer s.c.mu.Unlock()
	v := s.c.pages[s.path]
	return v[0], v[1], nil
}

func (fakeShard) Close() error { return nil }

func writeSizedModel(t *testing.T, dir, name string, size int64) string {
	t.Helper()
	path := filepath.Join(dir, name)
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := f.Truncate(size); err != nil {
		t.Fatal(err)
	}
	_ = f.Close()
	real, err := filepath.EvalSymlinks(path)
	if err != nil {
		t.Fatal(err)
	}
	return real
}

const mib = int64(1 << 20)

// D6: a MAP_POPULATE load moves the model file's page cache, not the task's
// fd offsets. The bytes figure is max(cachestat growth, family read_bytes),
// clamped to the model size and never moving backwards.
func TestLoadProgressCountsCachestatAndReadBytes(t *testing.T) {
	proc := newFakeProc(t)
	proc.status(100, 1, 0)
	proc.status(101, 100, 0) // llama-server under the scope wrapper
	proc.io(100, 0, 0)
	proc.io(101, 0, 12*mib)
	model := writeSizedModel(t, t.TempDir(), "m.gguf", 10*mib)
	cs := &fakeCachestat{pages: map[string][2]int64{}}
	readers := loadSignalReaders{procRoot: proc.root, cgroupRoot: t.TempDir(), openCachestat: cs.open}
	tr := newLoadProgressTrackerWith(100, []string{"llama-server", "-m", model}, readers, "", nil)
	defer tr.Close()
	now := time.Unix(1000, 0)

	if p, _, _ := tr.Sample(now); p.Done != 0 || p.Total != 10*mib {
		t.Fatalf("start = %+v, want 0 of 10 MiB (rchar of the header read is not progress)", p)
	}
	cs.set(model, 4*mib, 0)
	if p, grew, _ := tr.Sample(now.Add(time.Second)); p.Done != 4*mib || !grew {
		t.Fatalf("cachestat growth = %+v grew=%v, want 4 MiB", p, grew)
	}
	proc.io(101, 6*mib, 12*mib) // ext4: read_bytes ahead of the sampled cache
	if p, _, _ := tr.Sample(now.Add(2 * time.Second)); p.Done != 6*mib {
		t.Fatalf("read_bytes = %+v, want 6 MiB", p)
	}
	// Under reclaim nr_cache falls while nr_evicted rises: the sum still counts.
	cs.set(model, 1*mib, 7*mib)
	if p, _, _ := tr.Sample(now.Add(3 * time.Second)); p.Done != 8*mib {
		t.Fatalf("cache+evicted under reclaim = %+v, want 8 MiB", p)
	}
	// Shadow entries dropped: never move backwards.
	cs.set(model, 1*mib, 0)
	if p, _, _ := tr.Sample(now.Add(4 * time.Second)); p.Done != 8*mib {
		t.Fatalf("progress regressed: %+v", p)
	}
	cs.set(model, 30*mib, 0)
	if p, _, _ := tr.Sample(now.Add(5 * time.Second)); p.Done != 10*mib {
		t.Fatalf("progress not clamped to the model: %+v", p)
	}
}

// Pages evicted before the launch are not counted (delta from launch), and
// pages already cached are reported apart, so a warm load is not a bar that
// never reaches its total.
func TestLoadProgressSeparatesPagesCachedBeforeStart(t *testing.T) {
	proc := newFakeProc(t)
	proc.status(100, 1, 0)
	model := writeSizedModel(t, t.TempDir(), "m.gguf", 10*mib)
	cs := &fakeCachestat{pages: map[string][2]int64{model: {4 * mib, 3 * mib}}}
	tr := newLoadProgressTrackerWith(100, []string{"x", "-m", model}, loadSignalReaders{procRoot: proc.root, openCachestat: cs.open}, "", nil)
	defer tr.Close()
	p, _, _ := tr.Sample(time.Unix(0, 0))
	if p.Done != 0 || p.Total != 6*mib || p.Cached != 4*mib {
		t.Fatalf("partly warm start = %+v, want 0 of 6 MiB with 4 MiB cached", p)
	}
	// Re-reading a page that left a shadow entry turns evicted into cache.
	cs.set(model, 10*mib, 0)
	p, _, _ = tr.Sample(time.Unix(1, 0))
	if p.Done != p.Total {
		t.Fatalf("all pages in cache = %+v, want done == total", p)
	}
	status := startupStatus("load_tensors: loading model", time.Minute, 0, p)
	if !strings.Contains(status, "read 6MiB/6MiB (+4MiB cached before start)") {
		t.Fatalf("status = %q", status)
	}

	warm := &fakeCachestat{pages: map[string][2]int64{model: {10 * mib, 0}}}
	tr2 := newLoadProgressTrackerWith(100, []string{"x", "-m", model}, loadSignalReaders{procRoot: proc.root, openCachestat: warm.open}, "", nil)
	defer tr2.Close()
	p, _, _ = tr2.Sample(time.Unix(0, 0))
	status = startupStatus("load_tensors: loading model", time.Second, 0, p)
	if !strings.Contains(status, "weights already in page cache") || strings.Contains(status, "%") {
		t.Fatalf("fully warm status = %q", status)
	}
}

// Today's tracker keyed shards by the argv path, so a model reached through a
// symlinked directory never matched /proc/<pid>/fd and read "0.0GiB".
func TestLoadProgressMatchesSymlinkedModelPath(t *testing.T) {
	realDir := t.TempDir()
	model := writeSizedModel(t, realDir, "m.gguf", 10*mib)
	linkDir := filepath.Join(t.TempDir(), "models")
	if err := os.Symlink(realDir, linkDir); err != nil {
		t.Fatal(err)
	}
	argvPath := filepath.Join(linkDir, "m.gguf")

	// cachestat is opened on the resolved path.
	cs := &fakeCachestat{pages: map[string][2]int64{}}
	tr := newLoadProgressTrackerWith(0, []string{"x", "-m", argvPath}, loadSignalReaders{procRoot: t.TempDir(), openCachestat: cs.open}, "", nil)
	tr.Close()
	if len(cs.opened) != 1 || cs.opened[0] != model {
		t.Fatalf("cachestat opened %v, want the resolved %s", cs.opened, model)
	}

	// Without cachestat and RssFile, fd offsets match through the link.
	proc := newFakeProc(t)
	proc.status(100, 1, -1)
	proc.fd(100, "7", model, 5*mib)
	none := &fakeCachestat{failAll: true}
	tr = newLoadProgressTrackerWith(100, []string{"x", "-m", argvPath}, loadSignalReaders{procRoot: proc.root, openCachestat: none.open}, "", nil)
	defer tr.Close()
	if p, _, _ := tr.Sample(time.Unix(0, 0)); p.Done != 5*mib {
		t.Fatalf("symlinked fd progress = %+v, want 5 MiB", p)
	}
}

// Kernels without cachestat (before 6.5) use the family's RssFile.
func TestLoadProgressFallsBackToRssFileWithoutCachestat(t *testing.T) {
	proc := newFakeProc(t)
	proc.status(100, 1, 1024)
	proc.status(101, 100, 3072)
	model := writeSizedModel(t, t.TempDir(), "m.gguf", 10*mib)
	none := &fakeCachestat{failAll: true}
	tr := newLoadProgressTrackerWith(100, []string{"x", "-m", model}, loadSignalReaders{procRoot: proc.root, openCachestat: none.open}, "", nil)
	defer tr.Close()
	if p, _, _ := tr.Sample(time.Unix(0, 0)); p.Done != 4*mib || p.Cached != 0 {
		t.Fatalf("RssFile fallback = %+v, want 4 MiB", p)
	}
}

// Every listed signal alone keeps the window open; nothing else does.
func TestAnyGrowingLoadSignalIsProgress(t *testing.T) {
	const unit = "ggrun-backend-1-1.scope"
	type env struct {
		proc   *fakeProc
		cgroup string
		cs     *fakeCachestat
		model  string
		log    *threadSafeBuffer
	}
	setMemcg := func(e env, pgfault, pgsteal int) {
		dir := filepath.Join(e.cgroup, "app.slice", unit)
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		body := fmt.Sprintf("anon 1\nfile 2\npgfault %d\npgmajfault 1\npgsteal %d\n", pgfault, pgsteal)
		if err := os.WriteFile(filepath.Join(dir, "memory.stat"), []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	grow := map[string]func(env){
		"cachestat":  func(e env) { e.cs.set(e.model, 1*mib, 0) },
		"read_bytes": func(e env) { e.proc.io(101, 1*mib, 0) },
		"RssFile":    func(e env) { e.proc.status(101, 100, 2048) },
		"scope pgfault": func(e env) {
			setMemcg(e, 200, 0)
		},
		"scope pgsteal": func(e env) {
			setMemcg(e, 100, 5)
		},
		"backend output": func(e env) { _, _ = e.log.Write([]byte("load_tensors: ....\n")) },
	}
	for name, fn := range grow {
		t.Run(name, func(t *testing.T) {
			e := env{proc: newFakeProc(t), cgroup: t.TempDir(), cs: &fakeCachestat{pages: map[string][2]int64{}}, log: &threadSafeBuffer{}}
			e.model = writeSizedModel(t, t.TempDir(), "m.gguf", 10*mib)
			e.proc.status(100, 1, 0)
			e.proc.status(101, 100, 1024)
			e.proc.io(101, 0, 0)
			e.proc.write(101, "cgroup", "0::/app.slice/"+unit+"\n")
			setMemcg(e, 100, 0)
			tr := newLoadProgressTrackerWith(100, []string{"x", "-m", e.model},
				loadSignalReaders{procRoot: e.proc.root, cgroupRoot: e.cgroup, openCachestat: e.cs.open}, unit, e.log)
			defer tr.Close()
			now := time.Unix(0, 0)
			tr.Sample(now)
			if _, grew, _ := tr.Sample(now.Add(time.Second)); grew {
				t.Fatal("no signal changed but the sample reported progress")
			}
			fn(e)
			if _, grew, _ := tr.Sample(now.Add(2 * time.Second)); !grew {
				t.Fatalf("%s grew but the sample reported no progress", name)
			}
		})
	}
}

// A family sum that dips when a child exits and comes back is not progress.
func TestLoadSignalDipAndRecoveryIsNotProgress(t *testing.T) {
	hi := unknownLoadSignals()
	s := unknownLoadSignals()
	s.RssFile = 100
	s.grewFrom(&hi)
	s.RssFile = 50
	if s.grewFrom(&hi) {
		t.Fatal("a dip reported progress")
	}
	s.RssFile = 100
	if s.grewFrom(&hi) {
		t.Fatal("recovering to the earlier maximum reported progress")
	}
	s.RssFile = 101
	if !s.grewFrom(&hi) {
		t.Fatal("a new maximum was not progress")
	}
}

// The first pid can still be systemd-run in ggrun's own cgroup, whose
// counters move with unrelated work: only the backend scope's cgroup counts,
// and an uncontained backend has no scope counters at all.
func TestScopeCountersComeOnlyFromTheBackendScope(t *testing.T) {
	proc := newFakeProc(t)
	proc.status(100, 1, 0)
	proc.write(100, "cgroup", "0::/user.slice/session-1.scope\n")
	if got := scopeCgroupPath(proc.root, []int{100}, "ggrun-backend-1-1.scope"); got != "" {
		t.Fatalf("matched a foreign cgroup %q", got)
	}
	if got := scopeCgroupPath(proc.root, []int{100}, ""); got != "" {
		t.Fatalf("uncontained backend got scope counters from %q", got)
	}
	proc.write(100, "cgroup", "0::/app.slice/ggrun-backend-1-1.scope\n")
	if got := scopeCgroupPath(proc.root, []int{100}, "ggrun-backend-1-1.scope"); got != "/app.slice/ggrun-backend-1-1.scope" {
		t.Fatalf("scope cgroup = %q", got)
	}
}

func TestStartWatchWindowMovesWithProgressAndExpiresWithout(t *testing.T) {
	if !loadSignalsSupported {
		t.Skip("no load signals on this platform")
	}
	t0 := time.Unix(1000, 0)
	w := newStartWatch(newStartLimit(0, 10*time.Second), t0)
	if got := w.deadline(); !got.Equal(t0.Add(10 * time.Second)) {
		t.Fatalf("initial deadline = %s", got)
	}
	w.progressed(t0.Add(8*time.Second), true)
	if w.stalled(t0.Add(17*time.Second)) != "" {
		t.Fatal("expired 9 s after the last progress with a 10 s window")
	}
	if w.stalled(t0.Add(18*time.Second)) == "" {
		t.Fatal("did not expire after 10 s without progress")
	}
	// A slow load that keeps progressing is never cut off by the window...
	w = newStartWatch(newStartLimit(0, 10*time.Second), t0)
	for i := 1; i <= 100; i++ {
		w.progressed(t0.Add(time.Duration(i*5)*time.Second), true)
	}
	if !w.deadline().Equal(t0.Add(510 * time.Second)) {
		t.Fatalf("deadline after a long progressing load = %s", w.deadline())
	}
	// ...unless the user set a hard total limit.
	w = newStartWatch(newStartLimit(30*time.Second, 10*time.Second), t0)
	for i := 1; i <= 100; i++ {
		w.progressed(t0.Add(time.Duration(i*5)*time.Second), true)
	}
	if !w.deadline().Equal(t0.Add(30 * time.Second)) {
		t.Fatalf("hard total limit did not hold: %s", w.deadline())
	}
}

// Activity without loaded bytes (a chatty retry loop, reclaim thrash) keeps a
// start alive only for activityWindowsWithoutBytes windows after the bytes
// figure last grew.
func TestActivityWithoutBytesIsBounded(t *testing.T) {
	if !loadSignalsSupported {
		t.Skip("no load signals on this platform")
	}
	t0 := time.Unix(1000, 0)
	w := newStartWatch(newStartLimit(0, 10*time.Second), t0)
	for i := 1; i <= 100; i++ {
		w.progressed(t0.Add(time.Duration(i)*time.Second), false)
	}
	if got := w.deadline(); !got.Equal(t0.Add(30 * time.Second)) {
		t.Fatalf("chatty start deadline = %s, want 3 windows after the start", got.Sub(t0))
	}
	if why := w.stalled(t0.Add(30 * time.Second)); !strings.Contains(why, "no model bytes loaded for 30s") {
		t.Fatalf("stall reason = %q", why)
	}
	// Bytes growing moves the bound; activity alone then carries the
	// post-read phase (upload, warm-up) for three more windows.
	w = newStartWatch(newStartLimit(0, 10*time.Second), t0)
	w.progressed(t0.Add(25*time.Second), true)
	for i := 26; i <= 60; i++ {
		w.progressed(t0.Add(time.Duration(i)*time.Second), false)
	}
	if got := w.deadline(); !got.Equal(t0.Add(55 * time.Second)) {
		t.Fatalf("post-read deadline = %s, want 30s after the last byte growth", got.Sub(t0))
	}
}

func TestStartLimitWithoutWindowIsTodaysTimeout(t *testing.T) {
	l := newStartLimit(30*time.Minute, 0)
	if l.total != 30*time.Minute || l.window != 0 || l.String() != "timeout 30m0s" {
		t.Fatalf("plain timeout = %+v %q", l, l)
	}
	l = newStartLimit(0, 32*time.Minute)
	if loadSignalsSupported {
		if l.total != 0 || l.window != 32*time.Minute {
			t.Fatalf("window = %+v", l)
		}
	} else if l.total != 32*time.Minute || l.window != 0 {
		t.Fatalf("off Linux the window must stay a hard total: %+v", l)
	}
}

func TestStartupStatusNamesNoProgressWindowAndRecentRate(t *testing.T) {
	got := startupStatusLimit("load_tensors: loading model", 2*time.Minute, statusLimit{window: 32 * time.Minute, idle: time.Second},
		loadProgress{Done: 1 << 30, Total: 5 << 30, Rate: float64(512 << 20), RateKnown: true})
	for _, want := range []string{"stops after 32m0s without progress", "eta ~8s", "read 1.0GiB/5.0GiB"} {
		if !strings.Contains(got, want) {
			t.Fatalf("status %q missing %q", got, want)
		}
	}
	got = startupStatusLimit("load_tensors: loading model", 5*time.Minute, statusLimit{window: 32 * time.Minute, idle: 40 * time.Second},
		loadProgress{Done: 2 << 30, Total: 5 << 30, Rate: 0, RateKnown: true})
	if !strings.Contains(got, "no load progress for 40s of 32m0s") || strings.Contains(got, "eta") {
		t.Fatalf("stalled status = %q (no ETA from a zero recent rate)", got)
	}
	// Pages arriving are never shown as 0.0GiB.
	got = startupStatus("load_tensors: loading model", 3*time.Second, 30*time.Minute, loadProgress{Done: 40 * mib, Total: 5 << 30})
	if strings.Contains(got, "0.0GiB/") || !strings.Contains(got, "read 40MiB/5.0GiB") {
		t.Fatalf("small progress = %q", got)
	}
	got = startupStatus("load_tensors: loading model", time.Second, 30*time.Minute, loadProgress{Done: 300 << 10, Total: 5 << 30})
	if !strings.Contains(got, "read 1MiB/5.0GiB") {
		t.Fatalf("sub-MiB progress = %q", got)
	}
}

func TestRecentRateUsesTheLastSamples(t *testing.T) {
	tr := &loadProgressTracker{}
	t0 := time.Unix(0, 0)
	if _, ok := tr.recentRate(t0, 0); ok {
		t.Fatal("rate known from one sample")
	}
	// Fast at first, then stalled for longer than the rate span.
	tr.recentRate(t0.Add(5*time.Second), 5<<30)
	for i := 6; i <= 40; i++ {
		tr.recentRate(t0.Add(time.Duration(i)*time.Second), 5<<30)
	}
	rate, ok := tr.recentRate(t0.Add(41*time.Second), 5<<30)
	if !ok || rate != 0 {
		t.Fatalf("recent rate after a 35 s stall = %v %v, want 0", rate, ok)
	}
}
