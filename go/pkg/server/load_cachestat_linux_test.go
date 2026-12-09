//go:build linux

package server

import (
	"errors"
	"os"
	"path/filepath"
	"testing"

	"golang.org/x/sys/unix"
)

// The real cachestat(2) counts only the pages of the queried byte range.
func TestFileCachestatCountsARange(t *testing.T) {
	path := filepath.Join(t.TempDir(), "m.gguf")
	if err := os.WriteFile(path, make([]byte, 8*mib), 0o644); err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	_ = f.Sync()
	_ = unix.Fadvise(int(f.Fd()), 0, 0, unix.FADV_DONTNEED)
	r, err := openShardCachestat(path)
	if errors.Is(err, unix.ENOSYS) || errors.Is(err, unix.EOPNOTSUPP) {
		t.Skipf("cachestat unavailable: %v", err)
	}
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	if cache, _, _ := r.Pages(); cache != 0 {
		t.Skipf("this file system keeps %d bytes cached after DONTNEED", cache)
	}
	if _, err := f.ReadAt(make([]byte, 2*mib), 0); err != nil {
		t.Fatal(err)
	}
	ranged := r.(rangeCachestat)
	head, _, err := ranged.PagesIn(0, 2*mib)
	if err != nil {
		t.Fatal(err)
	}
	tail, _, _ := ranged.PagesIn(4*mib, 4*mib)
	whole, _, _ := r.Pages()
	if head != 2*mib || tail != 0 || whole < head {
		t.Fatalf("head %d tail %d whole %d, want 2 MiB, 0 and at least the head", head, tail, whole)
	}
}
