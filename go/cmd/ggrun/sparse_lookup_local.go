package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"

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
// names the sha256 of the server binary and of each library it loads from its
// directory (and of the fit tool when it states an oracle accounting). A match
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
	Review    string                       `json:"review"`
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
		got, err := fileSHA256(filepath.Join(dir, name))
		if err != nil || !strings.EqualFold(got, want) {
			return false
		}
	}
	return true
}

func fileSHA256(path string) (string, error) {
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
// server files must include the resolved binary itself; the oracle stays
// unknown unless the fit tool beside it matches too.
func matchLocalSparseLookupLoaders(path string, entries []localSparseLookupLoader, serverPath string) []sparseLookupLoaderContract {
	resolved, err := resolvedBackendBinary(serverPath)
	if err != nil {
		return nil
	}
	dir := filepath.Dir(resolved)
	var out []sparseLookupLoaderContract
	for _, e := range entries {
		if _, ok := e.Server[filepath.Base(resolved)]; !ok || !localLoaderFilesMatch(dir, e.Server) {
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
			Oracle: oracle, Review: e.Review, Local: path,
		})
	}
	return out
}

type localSparseLookupResult struct {
	contracts []sparseLookupLoaderContract
	err       error
}

var (
	localSparseLookupMu      sync.Mutex
	localSparseLookupMemo    = map[string]localSparseLookupResult{}
	localSparseLookupPrinted = map[string]bool{}
)

// localSparseLookupLoadersFor returns the local contracts matching this
// backend build. Without a contract file it reads nothing else and hashes
// nothing. Results are memoised per backend build and file state, since
// placement asks on every replan.
func localSparseLookupLoadersFor(be *backendInfo) ([]sparseLookupLoaderContract, error) {
	if be == nil {
		return nil, nil
	}
	path := localSparseLookupLoadersPath()
	fi, err := os.Stat(path)
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, fmt.Errorf("local sparse-loader contracts %s: %v", path, err)
	}
	key := strings.Join([]string{path, fi.ModTime().String(), fmt.Sprint(fi.Size()), be.Path, be.Identity}, "\x00")
	localSparseLookupMu.Lock()
	defer localSparseLookupMu.Unlock()
	if r, ok := localSparseLookupMemo[key]; ok {
		return r.contracts, r.err
	}
	var r localSparseLookupResult
	data, err := os.ReadFile(path)
	if err != nil {
		r.err = fmt.Errorf("local sparse-loader contracts %s: %v", path, err)
	} else if entries, perr := parseLocalSparseLookupLoaders(path, data); perr != nil {
		r.err = perr
	} else {
		r.contracts = matchLocalSparseLookupLoaders(path, entries, be.Path)
	}
	localSparseLookupMemo[key] = r
	return r.contracts, r.err
}

// checkLocalSparseLookupLoaders runs at launch before placement for a model
// with a lookup tier: a malformed contract file refuses the launch, and a
// matching contract is named once.
func checkLocalSparseLookupLoaders(be *backendInfo, model *placement.ModelProfile) error {
	if be == nil || model == nil || model.SparseLookupBytes <= 0 {
		return nil
	}
	contracts, err := localSparseLookupLoadersFor(be)
	if err != nil {
		return err
	}
	for _, c := range contracts {
		key := c.Local + "\x00" + c.ID + "\x00" + be.Path
		localSparseLookupMu.Lock()
		printed := localSparseLookupPrinted[key]
		localSparseLookupPrinted[key] = true
		localSparseLookupMu.Unlock()
		if !printed {
			fmt.Fprintf(os.Stderr, "[sparse] local reviewed loader contract %s from %s matches %s (lookup accounting %s)\n",
				c.ID, c.Local, be.Path, c.Oracle)
		}
	}
	return nil
}
