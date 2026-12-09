package server

import (
	"bufio"
	"cmp"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
)

// Load signals are the cumulative counters a loading backend moves. A model
// mapped with MAP_POPULATE (llama.cpp's mmap prefetch) is faulted in by the
// kernel's populate path: the task's majflt stays flat, its fd offsets and
// rchar stop at the GGUF header, and on a FUSE file system its read_bytes do
// not move either, because the daemon does the reads. What does move is the
// page cache of the model file itself, which cachestat(2) reports on a
// descriptor ggrun opens on its own, plus the backend scope's page-fault and
// reclaim counters, the process family's RssFile and the backend's output.

// loadSignalReaders are the sources one tracker samples. Tests replace them
// with a fake /proc, a fake cgroup tree and a fake cachestat.
type loadSignalReaders struct {
	procRoot   string
	cgroupRoot string
	// openCachestat opens one model shard for page-cache accounting. Any
	// error means cachestat is unavailable for that shard (kernel older than
	// 6.5, a file system without page cache, a non-Linux host).
	openCachestat func(path string) (cachestatReader, error)
}

// cachestatReader reads the page-cache state of one open model shard.
type cachestatReader interface {
	// Pages returns nr_cache and nr_evicted for the whole file, in bytes.
	Pages() (cache, evicted int64, err error)
	Close() error
}

// rangeCachestat is a reader that can also count one byte range of its file.
// A shard with lazy ranges is counted only through it.
type rangeCachestat interface {
	PagesIn(off, length int64) (cache, evicted int64, err error)
}

// ShardRange is a byte range inside one model shard, named by the shard's
// file name as it appears beside the model path ggrun starts.
type ShardRange struct {
	Shard  string
	Offset int64
	Bytes  int64
}

// spanCachestat counts one span of a shard; the owner closes the file.
type spanCachestat struct {
	r         cachestatReader
	ranged    rangeCachestat
	off, size int64
	owner     bool
}

func (s spanCachestat) Pages() (int64, int64, error) { return s.ranged.PagesIn(s.off, s.size) }

func (s spanCachestat) Close() error {
	if s.owner {
		return s.r.Close()
	}
	return nil
}

// shardFile is one shard to open: its path, size and the ranges a lazy
// loader does not read at load.
type shardFile struct {
	path string
	size int64
	lazy []ShardRange
}

// keptSpans returns the parts of a size-byte file outside the lazy ranges,
// as [offset, length) pairs, and the bytes they hold.
func keptSpans(size int64, lazy []ShardRange) ([][2]int64, int64) {
	cuts := make([][2]int64, 0, len(lazy))
	for _, r := range lazy {
		lo, hi := max(r.Offset, 0), min(r.Offset+r.Bytes, size)
		if hi > lo {
			cuts = append(cuts, [2]int64{lo, hi})
		}
	}
	slices.SortFunc(cuts, func(a, b [2]int64) int { return cmp.Compare(a[0], b[0]) })
	var spans [][2]int64
	var kept, at int64
	for _, c := range cuts {
		if c[0] > at {
			spans = append(spans, [2]int64{at, c[0] - at})
			kept += c[0] - at
		}
		at = max(at, c[1])
	}
	if size > at {
		spans = append(spans, [2]int64{at, size - at})
		kept += size - at
	}
	return spans, kept
}

func defaultLoadSignalReaders() loadSignalReaders {
	return loadSignalReaders{procRoot: "/proc", cgroupRoot: "/sys/fs/cgroup", openCachestat: openShardCachestat}
}

// loadSignals is one sample. A negative value is a signal this host or
// process does not provide; it never counts as growth.
type loadSignals struct {
	// Cached is the cachestat sum nr_cache + nr_evicted over all shards as a
	// delta from the start; CacheGrowth is the nr_cache delta alone.
	Cached      int64
	CacheGrowth int64
	ReadBytes   int64 // read_bytes summed over the process family
	RssFile     int64 // RssFile summed over the process family, bytes
	// Rss is VmRSS summed over the process family, bytes: what the backend
	// has taken into its memory, file pages and copies alike.
	Rss         int64
	ScopeEvents int64 // pgfault + pgsteal of the backend scope's memory.stat
	LogBytes    int64 // backend output written so far
	Legacy      int64 // today's fd-offset/rchar figure
}

func unknownLoadSignals() loadSignals {
	return loadSignals{Cached: -1, CacheGrowth: -1, ReadBytes: -1, RssFile: -1, Rss: -1, ScopeEvents: -1, LogBytes: -1, Legacy: -1}
}

// grewFrom reports whether any signal rose above its high-water mark in hi,
// and raises hi. Family sums dip when a child exits; only a new maximum is
// progress.
func (s loadSignals) grewFrom(hi *loadSignals) bool {
	grew := false
	raise := func(v int64, h *int64) {
		if v >= 0 && v > *h {
			// The first reading of a signal sets its mark; growth needs a
			// known earlier value.
			if *h >= 0 {
				grew = true
			}
			*h = v
		}
	}
	raise(s.Cached, &hi.Cached)
	raise(s.CacheGrowth, &hi.CacheGrowth)
	raise(s.ReadBytes, &hi.ReadBytes)
	raise(s.RssFile, &hi.RssFile)
	raise(s.Rss, &hi.Rss)
	raise(s.ScopeEvents, &hi.ScopeEvents)
	raise(s.LogBytes, &hi.LogBytes)
	raise(s.Legacy, &hi.Legacy)
	return grew
}

// shardCache is the cachestat state of every model shard ggrun opened.
type shardCache struct {
	readers []cachestatReader
	// base is nr_cache + nr_evicted at open; baseCache is nr_cache alone, the
	// part of the model that was already in page cache when the start began.
	base, baseCache int64
}

// openShardCaches opens every shard. Cachestat counts only when it works for
// all of them; a partial sum would read as a stall on the missing shards. A
// shard with lazy ranges is counted over the spans outside them, so pages of
// a lazily mapped table never count as loaded or as cached before start.
func openShardCaches(shards []shardFile, open func(string) (cachestatReader, error)) *shardCache {
	if open == nil || len(shards) == 0 {
		return nil
	}
	sc := &shardCache{}
	add := func(r cachestatReader) bool {
		cache, evicted, err := r.Pages()
		if err != nil {
			return false
		}
		sc.readers = append(sc.readers, r)
		sc.base += cache + evicted
		sc.baseCache += cache
		return true
	}
	for _, shard := range shards {
		r, err := open(shard.path)
		if err != nil {
			sc.Close()
			return nil
		}
		if len(shard.lazy) == 0 {
			if !add(r) {
				_ = r.Close()
				sc.Close()
				return nil
			}
			continue
		}
		ranged, ok := r.(rangeCachestat)
		if !ok {
			_ = r.Close()
			sc.Close()
			return nil
		}
		spans, _ := keptSpans(shard.size, shard.lazy)
		if len(spans) == 0 {
			_ = r.Close() // the whole shard is lazy
			continue
		}
		for i, span := range spans {
			if !add(spanCachestat{r: r, ranged: ranged, off: span[0], size: span[1], owner: i == 0}) {
				if i == 0 {
					_ = r.Close()
				}
				sc.Close()
				return nil
			}
		}
	}
	return sc
}

// delta returns (nr_cache + nr_evicted) - base and nr_cache - baseCache, or
// -1 when a shard can no longer be read.
func (sc *shardCache) delta() (sum, cacheGrowth int64) {
	if sc == nil || len(sc.readers) == 0 {
		return -1, -1
	}
	var total, cached int64
	for _, r := range sc.readers {
		cache, evicted, err := r.Pages()
		if err != nil {
			return -1, -1
		}
		total += cache + evicted
		cached += cache
	}
	return max(0, total-sc.base), max(0, cached-sc.baseCache)
}

func (sc *shardCache) Close() {
	if sc == nil {
		return
	}
	for _, r := range sc.readers {
		_ = r.Close()
	}
	sc.readers = nil
}

// procFieldKB reads one "Key: value" field of a /proc file (status: kB,
// io: bytes). It returns -1 when the file or field is missing.
func procField(procRoot string, pid int, file, key string) int64 {
	f, err := os.Open(filepath.Join(procRoot, strconv.Itoa(pid), file))
	if err != nil {
		return -1
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := sc.Text()
		if !strings.HasPrefix(line, key+":") {
			continue
		}
		fields := strings.Fields(strings.TrimPrefix(line, key+":"))
		if len(fields) == 0 {
			return -1
		}
		n, err := strconv.ParseInt(fields[0], 10, 64)
		if err != nil {
			return -1
		}
		return n
	}
	return -1
}

// familySum sums one /proc field over pids; -1 when no pid provided it.
func familySum(procRoot string, pids []int, file, key string, scale int64) int64 {
	sum, seen := int64(0), false
	for _, pid := range pids {
		if v := procField(procRoot, pid, file, key); v >= 0 {
			sum += v * scale
			seen = true
		}
	}
	if !seen {
		return -1
	}
	return sum
}

// scopeCgroupPath finds the backend scope's cgroup from the cgroup v2 line of
// a family member. Only a path whose last element is the scope unit counts:
// the first pid can still be systemd-run in ggrun's own cgroup, whose
// counters move with unrelated work.
func scopeCgroupPath(procRoot string, pids []int, unit string) string {
	if unit == "" {
		return ""
	}
	for _, pid := range pids {
		data, err := os.ReadFile(filepath.Join(procRoot, strconv.Itoa(pid), "cgroup"))
		if err != nil {
			continue
		}
		for _, line := range strings.Split(string(data), "\n") {
			path, ok := strings.CutPrefix(line, "0::")
			if ok && filepath.Base(path) == unit {
				return path
			}
		}
	}
	return ""
}

// scopeMemoryEvents returns pgfault + pgsteal from the scope's memory.stat,
// or -1 when it cannot be read.
func scopeMemoryEvents(cgroupRoot, cgroup string) int64 {
	if cgroup == "" {
		return -1
	}
	data, err := os.ReadFile(filepath.Join(cgroupRoot, cgroup, "memory.stat"))
	if err != nil {
		return -1
	}
	sum, seen := int64(0), false
	for _, line := range strings.Split(string(data), "\n") {
		fields := strings.Fields(line)
		if len(fields) != 2 || (fields[0] != "pgfault" && fields[0] != "pgsteal") {
			continue
		}
		n, err := strconv.ParseInt(fields[1], 10, 64)
		if err != nil {
			continue
		}
		sum += n
		seen = true
	}
	if !seen {
		return -1
	}
	return sum
}

// resolveShardPaths keys shards by the path the kernel reports in
// /proc/<pid>/fd: a model reached through a symlinked directory is opened by
// its target, so the argv path would never match.
//
// A lazy range names its shard by file name beside the model path; it is
// matched against that name first and the resolved name second.
func resolveShardPaths(paths map[string]int64, lazy []ShardRange) (map[string]int64, []shardFile) {
	resolved := make(map[string]int64, len(paths))
	open := make([]shardFile, 0, len(paths))
	for path, size := range paths {
		key := path
		if real, err := filepath.EvalSymlinks(path); err == nil {
			if abs, err := filepath.Abs(real); err == nil {
				key = abs
			}
		}
		resolved[key] = size
		shard := shardFile{path: key, size: size}
		for _, r := range lazy {
			if r.Shard == filepath.Base(path) || r.Shard == filepath.Base(key) {
				shard.lazy = append(shard.lazy, r)
			}
		}
		open = append(open, shard)
	}
	return resolved, open
}

func formatLoadBytes(n int64) string {
	if n < 0 {
		n = 0
	}
	if n < 1<<30 {
		// Round up: bytes that have arrived never read as 0MiB.
		return fmt.Sprintf("%dMiB", (n+(1<<20)-1)>>20)
	}
	return formatGiB(n)
}
