package main

import (
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/raketenkater/ggrun/pkg/config"
	"github.com/raketenkater/ggrun/pkg/detect"
	"github.com/raketenkater/ggrun/pkg/placement"
)

// digestProcess starts over as a new process would, a minute after the files
// were written, and counts the files it reads.
func digestProcess(t *testing.T, dir string, write bool) *int {
	t.Helper()
	reads := new(int)
	fileDigests = map[string]fileDigest{}
	useFileDigestStore(dir, write)
	digestClock = func() time.Time { return time.Now().Add(time.Minute) }
	hashFile = func(path string) (string, error) { *reads++; return hashFileContent(path) }
	t.Cleanup(func() {
		hashFile, digestClock = hashFileContent, time.Now
		fileDigests = map[string]fileDigest{}
		useFileDigestStore("", false)
	})
	return reads
}

func TestFileDigestsAreKeptBetweenStarts(t *testing.T) {
	store, file := t.TempDir(), filepath.Join(t.TempDir(), "lib.so")
	if err := os.WriteFile(file, []byte("first"), 0o600); err != nil {
		t.Fatal(err)
	}
	sum := func(write bool, wantReads int) string {
		t.Helper()
		reads := digestProcess(t, store, write)
		got, err := fileSHA256Cached(file)
		if err != nil || *reads != wantReads {
			t.Fatalf("read the file %d times, want %d (%v)", *reads, wantReads, err)
		}
		return got
	}
	// A dry run stores nothing.
	sum(false, 1)
	if entries, _ := os.ReadDir(store); len(entries) != 0 {
		t.Fatalf("a dry run wrote %d files", len(entries))
	}
	// A file just written is hashed, not stored.
	digestProcess(t, store, true)
	digestClock = time.Now
	if _, err := fileSHA256Cached(file); err != nil {
		t.Fatal(err)
	}
	// Nor one that only looks settled because hashing it took long.
	digestProcess(t, store, true)
	clock := time.Now()
	digestClock = func() time.Time { return clock }
	hashFile = func(path string) (string, error) {
		clock = clock.Add(5 * time.Second)
		return hashFileContent(path)
	}
	if _, err := fileSHA256Cached(file); err != nil {
		t.Fatal(err)
	}
	first := sum(true, 1)
	if sum(true, 0) != first || sum(false, 0) != first {
		t.Fatal("another digest from the store")
	}
	// Other content with the same size and modification time.
	if runtime.GOOS == "linux" || runtime.GOOS == "darwin" {
		fi, err := os.Stat(file)
		if err != nil {
			t.Fatal(err)
		}
		time.Sleep(50 * time.Millisecond) // past the file system's time step
		if err := os.WriteFile(file, []byte("other"), 0o600); err != nil {
			t.Fatal(err)
		}
		if err := os.Chtimes(file, fi.ModTime(), fi.ModTime()); err != nil {
			t.Fatal(err)
		}
		if sum(true, 1) == first {
			t.Fatal("the replaced file kept its digest")
		}
	}
	// A damaged store is read as empty and written anew.
	if err := os.WriteFile(filepath.Join(store, fileDigestsName), []byte("{broken"), 0o600); err != nil {
		t.Fatal(err)
	}
	sum(true, 1)
	sum(true, 0)
	// So is an entry whose digest is not one.
	stored := readFileDigests(store)
	for path, d := range stored {
		d.Sum = strings.Repeat("z", 64)
		saveFileDigest(store, path, d)
	}
	sum(true, 1)
}

// A file written while it was read has no digest worth keeping.
func TestFileDigestOfAFileChangedWhileReadIsNotKept(t *testing.T) {
	store, file := t.TempDir(), filepath.Join(t.TempDir(), "lib.so")
	if err := os.WriteFile(file, []byte("first"), 0o600); err != nil {
		t.Fatal(err)
	}
	digestProcess(t, store, true)
	hashFile = func(path string) (string, error) {
		sum, err := hashFileContent(path)
		if err == nil {
			err = os.WriteFile(path, []byte("longer than before"), 0o600)
		}
		return sum, err
	}
	if _, err := fileSHA256Cached(file); err != nil {
		t.Fatal(err)
	}
	if len(fileDigests) != 0 || len(readFileDigests(store)) != 0 {
		t.Fatalf("the digest was kept: %v", fileDigests)
	}
}

// Planning names the store: a launch writes it, a dry run does not.
func TestPlanLaunchSetsTheFileDigestStore(t *testing.T) {
	digestProcess(t, "", false)
	for _, launch := range []bool{true, false} {
		dir := t.TempDir()
		req, err := parseLaunchArgs([]string{"m.gguf"})
		if err != nil {
			t.Fatal(err)
		}
		_, perr := planLaunch(req, planInputs{
			Policy: planPolicy{Launch: launch},
			Detect: func() (*detect.Capabilities, error) { return &detect.Capabilities{}, nil },
			Config: func() (*config.Config, error) { return &config.Config{CacheDir: dir}, nil },
			Model:  func(string) (*placement.ModelProfile, error) { return nil, os.ErrNotExist },
		})
		if perr == nil || fileDigestDir != dir || fileDigestWrite != launch {
			t.Fatalf("launch %v: store %q, write %v (%v)", launch, fileDigestDir, fileDigestWrite, perr)
		}
	}
}
