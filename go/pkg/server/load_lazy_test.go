package server

import (
	"fmt"
	"strings"
	"sync"
	"testing"
	"time"
)

// rangedCachestat is a fake page cache per path, in 1 MiB units, that also
// answers byte-range queries the way cachestat(2) does.
type rangedCachestat struct {
	mu     sync.Mutex
	cached map[string][]bool
	ranged int // range queries served
}

func (c *rangedCachestat) fill(path string, size, from, to int64) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.cached[path] == nil {
		c.cached[path] = make([]bool, size/mib)
	}
	for i := from / mib; i < to/mib; i++ {
		c.cached[path][i] = true
	}
}

func (c *rangedCachestat) open(path string) (cachestatReader, error) {
	return rangedShard{c: c, path: path}, nil
}

type rangedShard struct {
	c    *rangedCachestat
	path string
}

func (s rangedShard) Pages() (int64, int64, error) { return s.PagesIn(0, 0) }

func (s rangedShard) PagesIn(off, length int64) (int64, int64, error) {
	s.c.mu.Lock()
	defer s.c.mu.Unlock()
	pages := s.c.cached[s.path]
	end := int64(len(pages)) * mib
	if length > 0 {
		end = off + length
		s.c.ranged++
	}
	var n int64
	for i, in := range pages {
		lo := int64(i) * mib
		if in && lo < end && lo+mib > off {
			n += mib
		}
	}
	return n, 0, nil
}

func (rangedShard) Close() error { return nil }

// Under a lazy lookup policy the table's bytes are neither expected nor
// counted as cached before start; under the layer policy (no ranges passed)
// they stay part of the load.
func TestLazyLookupRangesLeaveExpectedBytes(t *testing.T) {
	dir := t.TempDir()
	plain := writeSizedModel(t, dir, "m-00001-of-00002.gguf", 8*mib)
	table := writeSizedModel(t, dir, "m-00002-of-00002.gguf", 40*mib)
	cs := &rangedCachestat{cached: map[string][]bool{}}
	cs.fill(plain, 8*mib, 0, 8*mib)        // the first shard was warm
	cs.fill(table, 40*mib, 0, 2*mib)       // the second shard's header tensors
	cs.fill(table, 40*mib, 10*mib, 12*mib) // and a few table rows
	proc := newFakeProc(t)
	proc.status(100, 1, 0)
	readers := loadSignalReaders{procRoot: proc.root, openCachestat: cs.open}
	args := []string{"x", "-m", plain}
	lazy := []ShardRange{{Shard: "m-00002-of-00002.gguf", Offset: 4 * mib, Bytes: 32 * mib}}

	tr := newLoadProgressTrackerWith(100, args, readers, "", nil, lazy...)
	defer tr.Close()
	p, _, _ := tr.Sample(time.Unix(0, 0))
	// 48 MiB on disk, 32 MiB lazy: 16 expected, 8+2 of them cached.
	if p.Total != 6*mib || p.Cached != 10*mib || p.Done != 0 {
		t.Fatalf("lazy start = %+v, want 6 MiB to read and 10 MiB cached, table rows not counted", p)
	}
	if cs.ranged == 0 {
		t.Fatal("the shard holding the table was not counted by range")
	}
	// Lazy row reads never move the figure; the shard's other tensors do.
	cs.fill(table, 40*mib, 12*mib, 30*mib)
	if p, _, bytes := tr.Sample(time.Unix(1, 0)); p.Done != 0 || bytes {
		t.Fatalf("table rows counted as load progress: %+v", p)
	}
	cs.fill(table, 40*mib, 36*mib, 40*mib)
	if p, _, bytes := tr.Sample(time.Unix(2, 0)); p.Done != 4*mib || !bytes {
		t.Fatalf("tail tensors after the table = %+v, want 4 MiB read", p)
	}

	layer := newLoadProgressTrackerWith(100, args, readers, "", nil)
	defer layer.Close()
	if p, _, _ := layer.Sample(time.Unix(0, 0)); p.Total+p.Cached != 48*mib {
		t.Fatalf("layer policy = %+v, want all 48 MiB expected", p)
	}

	// A range naming no shard of this model changes nothing.
	other := newLoadProgressTrackerWith(100, args, readers, "", nil, ShardRange{Shard: "other.gguf", Offset: 0, Bytes: 8 * mib})
	defer other.Close()
	if p, _, _ := other.Sample(time.Unix(0, 0)); p.Total+p.Cached != 48*mib {
		t.Fatalf("unmatched range = %+v, want all 48 MiB expected", p)
	}
}

func TestKeptSpansAroundLazyRanges(t *testing.T) {
	spans, kept := keptSpans(100, []ShardRange{{Offset: 60, Bytes: 10}, {Offset: 10, Bytes: 20}, {Offset: 25, Bytes: 10}, {Offset: 90, Bytes: 50}})
	if got := fmt.Sprint(spans); got != "[[0 10] [35 25] [70 20]]" || kept != 55 {
		t.Fatalf("spans = %s kept %d", got, kept)
	}
	if spans, kept := keptSpans(10, []ShardRange{{Offset: 0, Bytes: 10}}); len(spans) != 0 || kept != 0 {
		t.Fatalf("fully lazy shard = %v %d", spans, kept)
	}
}

// A shard that has lazy ranges but no ranged cachestat turns cachestat off
// rather than counting the table's pages.
func TestLazyShardWithoutRangedCachestatFallsBack(t *testing.T) {
	model := writeSizedModel(t, t.TempDir(), "m.gguf", 10*mib)
	cs := &fakeCachestat{pages: map[string][2]int64{model: {10 * mib, 0}}}
	tr := newLoadProgressTrackerWith(0, []string{"x", "-m", model}, loadSignalReaders{procRoot: t.TempDir(), openCachestat: cs.open}, "", nil,
		ShardRange{Shard: "m.gguf", Offset: 0, Bytes: 6 * mib})
	defer tr.Close()
	if tr.shards != nil || tr.total != 4*mib {
		t.Fatalf("shards=%v total=%d, want no cachestat and 4 MiB expected", tr.shards, tr.total)
	}
}

// Pages cached before the start that were evicted and are read again leave
// the page-cache counts flat; the backend's resident growth is shown and is
// activity, never model bytes, up to the expected bytes.
func TestEvictedCachedPagesReReadCountAsProgress(t *testing.T) {
	proc := newFakeProc(t)
	vmrss := func(kb int64) {
		proc.write(100, "status", fmt.Sprintf("Name:\tx\nPPid:\t1\nVmRSS:\t%d kB\n", kb))
	}
	vmrss(100 << 10)
	model := writeSizedModel(t, t.TempDir(), "m.gguf", 4096*mib)
	// Warm at the start; while reading, a re-read page displaces another, so
	// nr_cache and nr_evicted stay where they were.
	cs := &fakeCachestat{pages: map[string][2]int64{model: {3072 * mib, 0}}}
	tr := newLoadProgressTrackerWith(100, []string{"x", "-m", model}, loadSignalReaders{procRoot: proc.root, openCachestat: cs.open}, "", nil)
	defer tr.Close()
	now := time.Unix(0, 0)
	tr.Sample(now)
	vmrss((100 << 10) + 80<<10)
	p, grew, bytes := tr.Sample(now.Add(time.Second))
	if !grew || bytes || p.Taken != 80*mib || p.Done != 0 {
		t.Fatalf("re-read with resident growth = %+v grew=%v bytes=%v, want 80 MiB taken as activity", p, grew, bytes)
	}
	status := startupStatus("load_tensors: loading model", time.Minute, 0, p)
	if !strings.Contains(status, "backend memory +80MiB/4.0GiB") || !strings.Contains(status, "  1%") {
		t.Fatalf("status = %q", status)
	}
	// Clamped to the expected bytes.
	vmrss(8 << 20)
	if p, _, bytes := tr.Sample(now.Add(2 * time.Second)); bytes || p.Taken != 4096*mib {
		t.Fatalf("taken = %+v bytes=%v, want clamped to 4 GiB and no model bytes", p, bytes)
	}
	// A shrinking family never moves the figure back.
	vmrss(1 << 10)
	if p, _, _ := tr.Sample(now.Add(3 * time.Second)); p.Taken != 4096*mib {
		t.Fatalf("taken regressed: %+v", p)
	}
}

// feedWatch samples the tracker every second from start to end, as
// spinUntilReady does, and returns when the watch ends the start.
func feedWatch(tr *loadProgressTracker, w *startWatch, start time.Time, end time.Duration, step func(time.Duration)) (time.Duration, string) {
	for at := time.Duration(0); at <= end; at += time.Second {
		now := start.Add(at)
		if step != nil {
			step(at)
		}
		if _, grew, bytes := tr.Sample(now); grew {
			w.progressed(now, bytes)
		}
		if !now.Before(w.deadline()) {
			return at, w.stalled(now)
		}
	}
	return -1, ""
}

// A stuck load still ends: resident jitter and backend chatter keep it alive
// for at most the activity bound, and resident growth past the expected bytes
// buys nothing.
func TestStuckLoadStillEnds(t *testing.T) {
	if !loadSignalsSupported {
		t.Skip("off Linux the window is a hard total")
	}
	const window = time.Minute
	start := time.Unix(10_000, 0)
	setup := func(t *testing.T) (*fakeProc, *loadProgressTracker, *threadSafeBuffer) {
		proc := newFakeProc(t)
		proc.write(100, "status", "Name:\tx\nPPid:\t1\nVmRSS:\t102400 kB\n")
		model := writeSizedModel(t, t.TempDir(), "m.gguf", 512*mib)
		cs := &fakeCachestat{pages: map[string][2]int64{model: {256 * mib, 0}}}
		log := &threadSafeBuffer{}
		tr := newLoadProgressTrackerWith(100, []string{"x", "-m", model}, loadSignalReaders{procRoot: proc.root, openCachestat: cs.open}, "", log)
		t.Cleanup(tr.Close)
		return proc, tr, log
	}

	t.Run("silent with jitter", func(t *testing.T) {
		proc, tr, _ := setup(t)
		w := newStartWatch(newStartLimit(0, window), start)
		ended, why := feedWatch(tr, w, start, 10*window, func(at time.Duration) {
			proc.write(100, "status", fmt.Sprintf("Name:\tx\nPPid:\t1\nVmRSS:\t%d kB\n", 102400+int64(at/time.Second%7)*1024))
		})
		if ended < 0 || ended > window+10*time.Second || !strings.Contains(why, "no load progress") {
			t.Fatalf("jittering stuck load ended at %s (%q), want about one window", ended, why)
		}
	})

	// Resident growth with flat model bytes: it keeps a re-reading load alive
	// past one window, and a backend that only keeps allocating still ends at
	// the activity bound.
	t.Run("resident creep, flat bytes", func(t *testing.T) {
		proc, tr, _ := setup(t)
		w := newStartWatch(newStartLimit(0, window), start)
		ended, why := feedWatch(tr, w, start, 20*window, func(at time.Duration) {
			// 1 MiB/s: under the expected bytes for the whole run.
			proc.write(100, "status", fmt.Sprintf("Name:\tx\nPPid:\t1\nVmRSS:\t%d kB\n", 102400+int64(at/time.Second)*1024))
		})
		if ended < 2*window {
			t.Fatalf("resident growth did not keep the load past one window: ended at %s (%q)", ended, why)
		}
		limit := activityWindowsWithoutBytes*window + 10*time.Second
		if ended > limit || !strings.Contains(why, "only other backend activity") {
			t.Fatalf("resident creep ended at %s (%q), want the activity bound within %s", ended, why, limit)
		}
	})

	t.Run("chatty, memory past the expected bytes", func(t *testing.T) {
		proc, tr, log := setup(t)
		w := newStartWatch(newStartLimit(0, window), start)
		ended, why := feedWatch(tr, w, start, 20*window, func(at time.Duration) {
			_, _ = log.Write([]byte("retrying\n"))
			// 100 MiB/s of resident growth without end: a leak, or a thrash.
			proc.write(100, "status", fmt.Sprintf("Name:\tx\nPPid:\t1\nVmRSS:\t%d kB\n", 102400+int64(at/time.Second)*100*1024))
		})
		limit := activityWindowsWithoutBytes*window + 10*time.Second
		if ended < 0 || ended > limit || !strings.Contains(why, "only other backend activity") {
			t.Fatalf("chatty stuck load ended at %s (%q), want within %s", ended, why, limit)
		}
	})
}

// HEALTH_TIMEOUT is a hard total: a load that keeps making progress still
// ends there.
func TestHealthTimeoutWinsOverProgress(t *testing.T) {
	proc := newFakeProc(t)
	model := writeSizedModel(t, t.TempDir(), "m.gguf", 1<<36)
	cs := &fakeCachestat{pages: map[string][2]int64{}}
	tr := newLoadProgressTrackerWith(100, []string{"x", "-m", model}, loadSignalReaders{procRoot: proc.root, openCachestat: cs.open}, "", nil)
	defer tr.Close()
	start := time.Unix(10_000, 0)
	w := newStartWatch(newStartLimit(90*time.Second, time.Hour), start)
	ended, why := feedWatch(tr, w, start, 10*time.Minute, func(at time.Duration) {
		proc.write(100, "status", fmt.Sprintf("Name:\tx\nPPid:\t1\nVmRSS:\t%d kB\n", int64(at/time.Second)*100*1024))
		cs.set(model, int64(at/time.Second)*100*mib, 0)
	})
	if ended != 90*time.Second || why != "" {
		t.Fatalf("progressing load ended at %s (%q), want the 90s total", ended, why)
	}
}
