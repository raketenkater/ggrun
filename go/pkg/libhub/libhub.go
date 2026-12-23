package libhub

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// isLib reports whether name is a shared library ggrun should hub
// (.so/.so.N on Linux, .dylib on macOS).
func isLib(name string) bool {
	return strings.HasSuffix(name, ".so") ||
		strings.Contains(name, ".so.") ||
		strings.HasSuffix(name, ".dylib")
}

// dirHasLibs reports whether dir directly contains any shared library.
func dirHasLibs(dir string) bool {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return false
	}
	for _, e := range entries {
		if !e.IsDir() && isLib(e.Name()) {
			return true
		}
	}
	return false
}

// Setup builds a temporary directory of symlinks to the backend's shared
// libraries and returns its path (for LD_LIBRARY_PATH). Modern llama.cpp/
// ik_llama.cpp builds ship a thin server binary plus libggml*/libllama/libmtmd
// shared objects, and the binary's baked RUNPATH points at the *build machine's*
// path — absent on a user's box. Without this, an installed release fails to
// load its own libraries ("cannot open shared object file").
//
// It resolves symlinks first (ggrun's backend is usually .bin/llama-server-cuda
// pointing into a build tree), then looks for libraries in, in order: the
// binary's own directory (flat release bundle, or a co-located build/bin), then
// the enclosing build/ tree (dev checkouts where libraries are scattered across
// build subdirectories). Returns "", false when the binary sits in a system path
// or no libraries are found (a static binary needs no hub).
func Setup(binaryPath string) (string, bool, error) {
	// Resolve symlinks so a .bin/ symlink resolves to the real build tree.
	resolved := binaryPath
	if r, err := filepath.EvalSymlinks(binaryPath); err == nil {
		resolved = r
	}
	binDir := filepath.Dir(resolved)

	// Skip system paths — the dynamic loader already finds system libraries.
	for _, sp := range []string{"/usr/bin", "/usr/local/bin", "/bin", "/sbin", "/usr/sbin", "/usr/lib", "/usr/lib64"} {
		if binDir == sp || strings.HasPrefix(binDir, sp+"/") {
			return "", false, nil
		}
	}

	// Pick the directory tree to harvest libraries from.
	var searchRoot string
	switch {
	case dirHasLibs(binDir):
		// Flat release bundle, or a build whose libs sit beside the binary
		// (e.g. build/bin). This is the common installed-user case.
		searchRoot = binDir
	default:
		// Dev checkout: libraries scattered across the build/ tree. Walk up to
		// the build directory and search the whole tree. ggrun names these
		// directories build-cuda/build-vulkan, while some upstream checkouts use
		// plain build.
		buildDir := filepath.Dir(binDir) // e.g. build-cuda/ for build-cuda/bin/x
		if filepath.Base(binDir) != "bin" || !strings.HasPrefix(filepath.Base(buildDir), "build") {
			if parent := filepath.Dir(buildDir); filepath.Base(parent) == "build" {
				buildDir = parent
			} else {
				return "", false, nil
			}
		}
		searchRoot = buildDir
	}

	hubDir, err := os.MkdirTemp("", "ggrun-lib-hub-*")
	if err != nil {
		return "", false, fmt.Errorf("create lib hub: %w", err)
	}

	// Symlink every library found under searchRoot into the hub. Symlinking (not
	// copying) keeps it cheap; the hub is a throwaway temp dir so Cleanup can
	// safely remove it without touching real build artifacts. First name wins so
	// a shallow copy beside the binary shadows a duplicate deeper in the tree.
	var symlinked int
	seen := make(map[string]bool)
	filepath.Walk(searchRoot, func(path string, info os.FileInfo, err error) error {
		if err != nil || info.IsDir() || !isLib(info.Name()) {
			return nil
		}
		base := info.Name()
		if seen[base] {
			return nil
		}
		if err := os.Symlink(path, filepath.Join(hubDir, base)); err == nil {
			seen[base] = true
			symlinked++
			// rocBLAS and hipBLASLt look for their GPU kernels beside the
			// path they were loaded from, which here is the hub.
			for _, name := range []string{"rocblas", "hipblaslt"} {
				data := filepath.Join(filepath.Dir(path), name)
				if fi, err := os.Stat(data); err == nil && fi.IsDir() {
					_ = os.Symlink(data, filepath.Join(hubDir, name))
				}
			}
		}
		return nil
	})

	if symlinked == 0 {
		os.RemoveAll(hubDir)
		return "", false, nil
	}
	// Release tarballs often ship libfoo.so.0.0.1 without the SONAME
	// libfoo.so.0 that the binary actually loads.
	for name := range seen {
		alias := sonameAlias(name)
		if alias == "" || seen[alias] {
			continue
		}
		if err := os.Symlink(name, filepath.Join(hubDir, alias)); err == nil {
			seen[alias] = true
		}
	}
	return hubDir, true, nil
}

// sonameAlias maps libfoo.so.0.14.0 to libfoo.so.0, the name the dynamic
// linker asks for. Already-short names such as libfoo.so.0 return "".
func sonameAlias(name string) string {
	i := strings.Index(name, ".so.")
	if i < 0 {
		return ""
	}
	rest := name[i+4:]
	major, _, _ := strings.Cut(rest, ".")
	if major == "" || major == rest {
		return ""
	}
	return name[:i] + ".so." + major
}

// StableLibraryPath returns persistent directories containing the backend's
// shared libraries. Unlike Setup's temporary symlink hub, this value is safe
// to serialize in a dry-run launch plan and consume after ggrun exits.
func StableLibraryPath(binaryPath string) (string, bool) {
	resolved := binaryPath
	if r, err := filepath.EvalSymlinks(binaryPath); err == nil {
		resolved = r
	}
	binDir := filepath.Dir(resolved)
	for _, sp := range []string{"/usr/bin", "/usr/local/bin", "/bin", "/sbin", "/usr/sbin", "/usr/lib", "/usr/lib64"} {
		if binDir == sp || strings.HasPrefix(binDir, sp+"/") {
			return "", false
		}
	}
	if dirHasLibs(binDir) {
		return binDir, true
	}

	buildDir := filepath.Dir(binDir)
	if filepath.Base(binDir) != "bin" || !strings.HasPrefix(filepath.Base(buildDir), "build") {
		if parent := filepath.Dir(buildDir); filepath.Base(parent) == "build" {
			buildDir = parent
		} else {
			return "", false
		}
	}

	dirs := map[string]bool{}
	_ = filepath.Walk(buildDir, func(path string, info os.FileInfo, err error) error {
		if err == nil && !info.IsDir() && isLib(info.Name()) {
			dirs[filepath.Dir(path)] = true
		}
		return nil
	})
	if len(dirs) == 0 {
		return "", false
	}
	ordered := make([]string, 0, len(dirs))
	for dir := range dirs {
		ordered = append(ordered, dir)
	}
	sort.Strings(ordered)
	return strings.Join(ordered, ":"), true
}

// Cleanup removes the lib hub directory. Safe because Setup only ever returns a
// temp directory of symlinks, never a real library directory, and RemoveAll
// removes a link without following it.
func Cleanup(hubDir string) {
	if hubDir != "" {
		os.RemoveAll(hubDir)
	}
}

// ApplyToChildEnv prepends the configured lib hub (from the LLM_SERVER_LIB_HUB
// env var that Setup's caller exports) to LD_LIBRARY_PATH within a child-process
// environment slice. Both backend launch paths (server and recovery) call this so
// a shared-library backend build finds its co-located libraries regardless of the
// binary's baked RUNPATH. No-op when no hub is configured.
func ApplyToChildEnv(env []string) []string {
	hub := os.Getenv("LLM_SERVER_LIB_HUB")
	return ApplyHubToChildEnv(env, hub)
}

// ApplyHubToChildEnv prepends an explicit library hub without changing global
// process state. Backend capability probes use this before the launch path has
// exported LLM_SERVER_LIB_HUB.
func ApplyHubToChildEnv(env []string, hub string) []string {
	if hub == "" {
		return env
	}
	for i, e := range env {
		if strings.HasPrefix(e, "LD_LIBRARY_PATH=") {
			old := strings.TrimPrefix(e, "LD_LIBRARY_PATH=")
			if old == "" {
				env[i] = "LD_LIBRARY_PATH=" + hub
			} else {
				env[i] = "LD_LIBRARY_PATH=" + hub + ":" + old
			}
			return env
		}
	}
	return append(env, "LD_LIBRARY_PATH="+hub)
}
