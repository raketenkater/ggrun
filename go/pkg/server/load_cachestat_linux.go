//go:build linux

package server

import (
	"os"

	"golang.org/x/sys/unix"
)

// loadSignalsSupported reports whether this platform has the load counters
// the no-progress window watches.
const loadSignalsSupported = true

// fileCachestat holds a read-only descriptor of one model shard. cachestat(2)
// (Linux 6.5+) reads the file's page-cache state without touching its pages.
type fileCachestat struct{ f *os.File }

func openShardCachestat(path string) (cachestatReader, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	r := &fileCachestat{f: f}
	if _, _, err := r.Pages(); err != nil {
		// ENOSYS on older kernels, EOPNOTSUPP on file systems without page
		// cache: cachestat is unavailable, not zero.
		_ = f.Close()
		return nil, err
	}
	return r, nil
}

func (r *fileCachestat) Pages() (cache, evicted int64, err error) {
	return r.PagesIn(0, 0) // Off 0, Len 0: the whole file
}

// PagesIn counts the pages of [off, off+length); a page the range only
// touches counts whole.
func (r *fileCachestat) PagesIn(off, length int64) (cache, evicted int64, err error) {
	crange := unix.CachestatRange{Off: uint64(off), Len: uint64(length)}
	var cs unix.Cachestat_t
	if err := unix.Cachestat(uint(r.f.Fd()), &crange, &cs, 0); err != nil {
		return 0, 0, err
	}
	page := int64(os.Getpagesize())
	return int64(cs.Cache) * page, int64(cs.Evicted) * page, nil
}

func (r *fileCachestat) Close() error { return r.f.Close() }
