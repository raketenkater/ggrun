package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"sync"
	"time"
)

// Hashing a backend's folder reads gigabytes, so the digests are kept between
// starts in the cache directory.
const (
	fileDigestsName    = "file-digests.json"
	fileDigestsVersion = 1
	fileDigestsMax     = 1024
	// A file written this shortly ago is not stored: a later write in the same
	// time step (1 s or 2 s on some file systems) would leave its times as they are.
	fileDigestsSettle = 2 * time.Second
)

// fileIdentity is what must be unchanged for a digest to be reused. CTime and
// Inode are zero where the platform does not give them (Windows): there a file
// replaced with the same size and modification time goes unnoticed.
type fileIdentity struct {
	Size    int64  `json:"size"`
	ModTime int64  `json:"mtime_ns"`
	CTime   int64  `json:"ctime_ns,omitempty"`
	Inode   uint64 `json:"inode,omitempty"`
}

type fileDigest struct {
	fileIdentity
	Sum string `json:"sha256"`
}

type fileDigestFile struct {
	Version int                   `json:"version"`
	Files   map[string]fileDigest `json:"files"`
}

var (
	fileDigestMu    sync.Mutex
	fileDigests     = map[string]fileDigest{}
	fileDigestDir   string // empty: digests are kept in this process only
	fileDigestWrite bool
	// hashFile is hashFileContent; tests replace it to count reads.
	hashFile = hashFileContent
	// digestClock is time.Now; tests replace it.
	digestClock = time.Now
)

// useFileDigestStore keeps digests in cacheDir. A dry run reads them and writes
// nothing.
func useFileDigestStore(cacheDir string, write bool) {
	fileDigestMu.Lock()
	defer fileDigestMu.Unlock()
	fileDigestDir, fileDigestWrite = cacheDir, write
}

func identifyFile(path string) (fileIdentity, error) {
	fi, err := os.Stat(path)
	if err != nil {
		return fileIdentity{}, err
	}
	id := fileIdentity{Size: fi.Size(), ModTime: fi.ModTime().UnixNano()}
	id.CTime, id.Inode = changeTimeAndInode(fi)
	return id, nil
}

// readFileDigests is empty for a missing, unreadable or damaged store: the
// files are then hashed again.
func readFileDigests(dir string) map[string]fileDigest {
	var f fileDigestFile
	data, err := os.ReadFile(filepath.Join(dir, fileDigestsName))
	if err != nil || json.Unmarshal(data, &f) != nil || f.Version != fileDigestsVersion || f.Files == nil {
		return map[string]fileDigest{}
	}
	return f.Files
}

// saveFileDigest adds one entry to what is stored. A failed write costs only
// the next start's time.
func saveFileDigest(dir, path string, d fileDigest) {
	files := readFileDigests(dir)
	files[path] = d
	for other := range files {
		if len(files) <= fileDigestsMax {
			break
		}
		if other != path {
			delete(files, other)
		}
	}
	data, err := json.Marshal(fileDigestFile{Version: fileDigestsVersion, Files: files})
	if err != nil || os.MkdirAll(dir, 0o755) != nil {
		return
	}
	tmp, err := os.CreateTemp(dir, ".file-digests-*.tmp")
	if err != nil {
		return
	}
	defer os.Remove(tmp.Name())
	_, err = tmp.Write(data)
	if closeErr := tmp.Close(); err != nil || closeErr != nil {
		return
	}
	_ = os.Rename(tmp.Name(), filepath.Join(dir, fileDigestsName))
}

// fileSHA256Cached hashes a file once: placement asks on every replan and every
// start. A file with another size, time or inode is hashed again.
func fileSHA256Cached(path string) (string, error) {
	if abs, err := filepath.Abs(path); err == nil {
		path = abs
	}
	id, err := identifyFile(path)
	if err != nil {
		return "", err
	}
	// Read before hashing: a long hash must not make a file look settled that a
	// copy was still writing when it started.
	started := digestClock()
	fileDigestMu.Lock()
	defer fileDigestMu.Unlock()
	d, ok := fileDigests[path]
	if (!ok || d.fileIdentity != id) && fileDigestDir != "" {
		d, ok = readFileDigests(fileDigestDir)[path]
	}
	if ok && d.fileIdentity == id && validDigest(d.Sum) {
		fileDigests[path] = d
		return d.Sum, nil
	}
	sum, err := hashFile(path)
	if err != nil {
		return "", err
	}
	// A file that changed while it was read has no digest worth keeping.
	if after, err := identifyFile(path); err == nil && after == id {
		d = fileDigest{id, sum}
		fileDigests[path] = d
		settled := started.UnixNano()-max(id.ModTime, id.CTime) >= int64(fileDigestsSettle)
		if fileDigestDir != "" && fileDigestWrite && settled {
			saveFileDigest(fileDigestDir, path, d)
		}
	}
	return sum, nil
}

func validDigest(sum string) bool {
	b, err := hex.DecodeString(sum)
	return err == nil && len(b) == sha256.Size
}

func hashFileContent(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}
