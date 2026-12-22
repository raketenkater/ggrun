package main

import (
	"bytes"
	"crypto/sha256"
	"debug/elf"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"time"

	"github.com/raketenkater/ggrun/pkg/backends"
	"github.com/raketenkater/ggrun/pkg/config"
	"github.com/raketenkater/ggrun/pkg/placement"
)

// A local reviewed-loader contract covers a private backend build that must
// not enter the public list (reviewedSparseLookupLoaders). It lives in the
// user's config directory and is keyed by file content, not by a source
// commit: a commit would also cover every other diff built from it, and the
// launcher binary alone would not do either, since modern builds are thin
// launchers over sibling libraries that hold the loader. An entry therefore
// names the sha256 of the server binary and of each library in its directory
// (and of the fit tool when it states an oracle accounting). A match
// makes the capability file-backed exactly as a public entry would; no file,
// or no match, leaves today's behaviour.
const localSparseLookupLoadersFile = "sparse-loaders.json"

type localSparseLookupLoaders struct {
	Version   int                       `json:"version"`
	Contracts []localSparseLookupLoader `json:"contracts"`
}

type localSparseLookupLoader struct {
	ID string `json:"id"`
	// Server maps file names in the directory of the symlink-resolved server
	// binary (the binary itself plus the libraries it loads) to sha256.
	Server map[string]string `json:"server"`
	// Fit does the same for the fit tool beside the server; required when
	// Oracle states an accounting, since that accounting is the fit tool's.
	Fit       map[string]string            `json:"fit,omitempty"`
	Kinds     []string                     `json:"kinds"`
	Platforms []string                     `json:"platforms"`
	Flag      string                       `json:"flag"`
	Oracle    sparseLookupOracleAccounting `json:"oracle"`
	// Prefer "paged" keeps the tables on storage even where they would fit in
	// host RAM; absent, a resident tier is tried first.
	Prefer placement.SparseLookupPolicy `json:"prefer,omitempty"`
	Review string                       `json:"review"`
}

func localSparseLookupLoadersPath() string {
	return filepath.Join(filepath.Dir(config.Path()), localSparseLookupLoadersFile)
}

// parseLocalSparseLookupLoaders reads and validates the file. Anything it
// cannot fully understand is an error naming the file, never a silent skip.
func parseLocalSparseLookupLoaders(path string, data []byte) ([]localSparseLookupLoader, error) {
	fail := func(format string, args ...any) error {
		return fmt.Errorf("local sparse-loader contracts %s: %s", path, fmt.Sprintf(format, args...))
	}
	var file localSparseLookupLoaders
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&file); err != nil {
		return nil, fail("%v", err)
	}
	if _, err := dec.Token(); err != io.EOF {
		return nil, fail("trailing data after the JSON object")
	}
	if file.Version != 1 {
		return nil, fail("version %d is not supported (want 1)", file.Version)
	}
	public := map[string]bool{}
	for _, c := range reviewedSparseLookupLoaders {
		public[c.ID] = true
	}
	seen := map[string]bool{}
	for i, c := range file.Contracts {
		at := fmt.Sprintf("contract %d", i+1)
		if strings.TrimSpace(c.ID) == "" {
			return nil, fail("%s: id is empty", at)
		}
		at = fmt.Sprintf("contract %q", c.ID)
		if public[c.ID] || seen[c.ID] {
			return nil, fail("%s: id is already used", at)
		}
		seen[c.ID] = true
		if len(c.Server) == 0 {
			return nil, fail("%s: server lists no files", at)
		}
		if err := validateLocalLoaderFiles(c.Server); err != nil {
			return nil, fail("%s: server: %v", at, err)
		}
		if c.Fit != nil {
			if err := validateLocalLoaderFiles(c.Fit); err != nil {
				return nil, fail("%s: fit: %v", at, err)
			}
			if _, ok := c.Fit[backends.FitParamsTool]; !ok {
				return nil, fail("%s: fit must list %s", at, backends.FitParamsTool)
			}
		}
		if len(c.Kinds) == 0 || containsFold(c.Kinds, "") {
			return nil, fail("%s: kinds must name at least one table kind", at)
		}
		if len(c.Platforms) == 0 || containsFold(c.Platforms, "") {
			return nil, fail("%s: platforms must name at least one platform", at)
		}
		if c.Flag != placement.SparseLookupLazyFlag {
			return nil, fail("%s: flag %q is not %s", at, c.Flag, placement.SparseLookupLazyFlag)
		}
		switch c.Oracle {
		case sparseLookupOracleUnknown:
		case sparseLookupOracleInclusiveV1, sparseLookupOracleResidentOnlyV1:
			if len(c.Fit) == 0 {
				return nil, fail("%s: oracle %q needs the fit tool's hashes", at, c.Oracle)
			}
		default:
			return nil, fail("%s: unknown oracle accounting %q", at, c.Oracle)
		}
		if c.Prefer != "" && c.Prefer != placement.SparseLookupPaged {
			return nil, fail("%s: prefer %q is not %q", at, c.Prefer, placement.SparseLookupPaged)
		}
		if strings.TrimSpace(c.Review) == "" {
			return nil, fail("%s: review is empty", at)
		}
	}
	return file.Contracts, nil
}

func validateLocalLoaderFiles(files map[string]string) error {
	for name, sum := range files {
		if name == "" || name == "." || name == ".." || strings.ContainsAny(name, `/\`) {
			return fmt.Errorf("%q is not a plain file name", name)
		}
		if b, err := hex.DecodeString(sum); err != nil || len(b) != sha256.Size {
			return fmt.Errorf("%s: %q is not a sha256 hex digest", name, sum)
		}
	}
	return nil
}

// localLoaderFilesMatch reports whether every listed file in dir has the
// listed digest. A missing or unreadable file is a mismatch.
func localLoaderFilesMatch(dir string, files map[string]string) bool {
	for name, want := range files {
		got, err := fileSHA256Cached(filepath.Join(dir, name))
		if err != nil || !strings.EqualFold(got, want) {
			return false
		}
	}
	return true
}

// isBackendLibrary is a shared library a backend build may load from its own
// directory (the library hub's rule, plus Windows DLLs).
func isBackendLibrary(name string) bool {
	lower := strings.ToLower(name)
	return strings.HasSuffix(lower, ".so") || strings.Contains(lower, ".so.") ||
		strings.HasSuffix(lower, ".dylib") || strings.HasSuffix(lower, ".dll")
}

// localLoaderCoversLibraries reports whether the listed files account for
// every distinct library file in dir (a symlinked name covers its target). An
// unlisted library means a different build, so the entry does not match. A
// directory without libraries is accepted only for a binary that does not
// load llama/ggml libraries from elsewhere.
func localLoaderCoversLibraries(dir, binary string, listed ...map[string]string) bool {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return false
	}
	covered := map[string]bool{}
	for _, files := range listed {
		for name := range files {
			if real, err := filepath.EvalSymlinks(filepath.Join(dir, name)); err == nil {
				covered[real] = true
			}
		}
	}
	libraries := 0
	for _, e := range entries {
		if e.IsDir() || !isBackendLibrary(e.Name()) {
			continue
		}
		real, err := filepath.EvalSymlinks(filepath.Join(dir, e.Name()))
		if err != nil {
			return false
		}
		if fi, err := os.Stat(real); err != nil || fi.IsDir() {
			continue
		}
		libraries++
		if !covered[real] {
			return false
		}
	}
	return libraries > 0 || !binaryNeedsBackendLibraries(binary)
}

// binaryNeedsBackendLibraries reports whether an ELF binary names a llama or
// ggml library it would load from outside its directory. Non-ELF files are
// treated as self-contained.
func binaryNeedsBackendLibraries(path string) bool {
	f, err := elf.Open(path)
	if err != nil {
		return false
	}
	defer f.Close()
	libs, err := f.ImportedLibraries()
	if err != nil {
		return true
	}
	for _, lib := range libs {
		if strings.HasPrefix(lib, "libllama") || strings.HasPrefix(lib, "libggml") || strings.HasPrefix(lib, "libmtmd") {
			return true
		}
	}
	return false
}

type fileDigest struct {
	size    int64
	modTime time.Time
	sum     string
}

var (
	localSparseLookupMu      sync.Mutex
	localSparseLookupDigests = map[string]fileDigest{}
	localSparseLookupParsed  = map[string]localSparseLookupParse{}
	localSparseLookupPrinted = map[string]bool{}
)

// fileSHA256Cached hashes a file once per (path, size, mtime): placement asks
// on every replan, and a file replaced in place is hashed again.
func fileSHA256Cached(path string) (string, error) {
	fi, err := os.Stat(path)
	if err != nil {
		return "", err
	}
	localSparseLookupMu.Lock()
	d, ok := localSparseLookupDigests[path]
	localSparseLookupMu.Unlock()
	if ok && d.size == fi.Size() && d.modTime.Equal(fi.ModTime()) {
		return d.sum, nil
	}
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	sum := hex.EncodeToString(h.Sum(nil))
	localSparseLookupMu.Lock()
	localSparseLookupDigests[path] = fileDigest{size: fi.Size(), modTime: fi.ModTime(), sum: sum}
	localSparseLookupMu.Unlock()
	return sum, nil
}

// resolvedBackendBinary is the file the backend path runs, with PATH lookup
// and symlinks resolved, as findFitParamsBin and the library hub resolve it.
func resolvedBackendBinary(path string) (string, error) {
	if path == "" {
		return "", errors.New("no backend path")
	}
	if filepath.Base(path) == path {
		found, err := exec.LookPath(path)
		if err != nil {
			return "", err
		}
		path = found
	}
	return filepath.EvalSymlinks(path)
}

// matchLocalSparseLookupLoaders turns matching entries into contracts. The
// server files must include the resolved binary itself and, with the fit
// files, every library in its directory; the oracle stays unknown unless the
// fit tool beside it matches too.
func matchLocalSparseLookupLoaders(path string, entries []localSparseLookupLoader, serverPath string) []sparseLookupLoaderContract {
	resolved, err := resolvedBackendBinary(serverPath)
	if err != nil {
		return nil
	}
	dir := filepath.Dir(resolved)
	var out []sparseLookupLoaderContract
	for _, e := range entries {
		if _, ok := e.Server[filepath.Base(resolved)]; !ok || !localLoaderFilesMatch(dir, e.Server) ||
			!localLoaderCoversLibraries(dir, resolved, e.Server, e.Fit) {
			continue
		}
		oracle := sparseLookupOracleUnknown
		if len(e.Fit) > 0 {
			if fit := findFitParamsBin(serverPath, ""); fit != "" && filepath.Dir(fit) == dir && localLoaderFilesMatch(dir, e.Fit) {
				oracle = e.Oracle
			}
		}
		out = append(out, sparseLookupLoaderContract{
			ID: e.ID, Kinds: e.Kinds, Platforms: e.Platforms, Flag: e.Flag,
			Oracle: oracle, Prefer: e.Prefer, Review: e.Review, Local: path,
		})
	}
	return out
}

type localSparseLookupParse struct {
	entries []localSparseLookupLoader
	err     error
}

// loadLocalSparseLookupLoaders reads the contract file, if any. The parse is
// cached per file state; it never hashes anything.
func loadLocalSparseLookupLoaders() (string, []localSparseLookupLoader, error) {
	path := localSparseLookupLoadersPath()
	fi, err := os.Stat(path)
	if errors.Is(err, os.ErrNotExist) {
		return path, nil, nil
	}
	if err != nil {
		return path, nil, fmt.Errorf("local sparse-loader contracts %s: %v", path, err)
	}
	key := strings.Join([]string{path, fi.ModTime().String(), fmt.Sprint(fi.Size())}, "\x00")
	localSparseLookupMu.Lock()
	r, ok := localSparseLookupParsed[key]
	localSparseLookupMu.Unlock()
	if ok {
		return path, r.entries, r.err
	}
	if data, err := os.ReadFile(path); err != nil {
		r.err = fmt.Errorf("local sparse-loader contracts %s: %v", path, err)
	} else {
		r.entries, r.err = parseLocalSparseLookupLoaders(path, data)
	}
	localSparseLookupMu.Lock()
	localSparseLookupParsed[key] = r
	localSparseLookupMu.Unlock()
	return path, r.entries, r.err
}

// localSparseLookupLoadersFor returns the local contracts matching this
// backend build. Without a contract file it hashes nothing; file digests are
// re-checked against each file's size and mtime on every call.
func localSparseLookupLoadersFor(be *backendInfo) ([]sparseLookupLoaderContract, error) {
	if be == nil {
		return nil, nil
	}
	path, entries, err := loadLocalSparseLookupLoaders()
	if err != nil || len(entries) == 0 {
		return nil, err
	}
	return matchLocalSparseLookupLoaders(path, entries, be.Path), nil
}

// checkLocalSparseLookupLoaders runs at launch before placement: a malformed
// contract file refuses every launch, and a local contract that covers this
// model's lookup tables on this backend is named once. So is a contract for
// these tables that is not in use, since the plan is then a different one.
func checkLocalSparseLookupLoaders(be *backendInfo, model *placement.ModelProfile) error {
	path, entries, err := loadLocalSparseLookupLoaders()
	if err != nil {
		return err
	}
	if be == nil || model == nil || model.SparseLookupBytes <= 0 {
		return nil
	}
	capability, evidence, _ := sparseLookupCapabilityFor(be, model)
	if capability != placement.SparseLookupFileBacked {
		for _, e := range entries {
			if containsFold(e.Kinds, model.SparseLookupKind) && containsFold(e.Platforms, runtime.GOOS) {
				printLocalSparseLookupOnce(path+"\x00"+model.SparseLookupKind+"\x00"+be.Path, fmt.Sprintf(
					"[sparse] warning: %s has a loader contract for %s tables, but it is not in use for %s; the %d MiB of tables are planned without it (%s)",
					path, model.SparseLookupKind, be.Path, model.SparseLookupBytes>>20, evidence))
				break
			}
		}
		return nil
	}
	if c, _ := sparseLookupLoaderFor(be, model.SparseLookupKind, runtime.GOOS); c != nil && c.Local != "" {
		printLocalSparseLookupOnce(c.Local+"\x00"+c.ID+"\x00"+be.Path, fmt.Sprintf(
			"[sparse] local reviewed loader contract %s from %s covers %s (lookup accounting %s)", c.ID, c.Local, be.Path, c.Oracle))
	}
	return nil
}

func printLocalSparseLookupOnce(key, line string) {
	localSparseLookupMu.Lock()
	printed := localSparseLookupPrinted[key]
	localSparseLookupPrinted[key] = true
	localSparseLookupMu.Unlock()
	if !printed {
		fmt.Fprintln(os.Stderr, line)
	}
}
