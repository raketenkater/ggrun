package main

import (
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"
)

const helpWithPromptCacheDir = "--slot-save-path PATH   path to save slot kv cache\n--prompt-cache-dir DIR  keep the prompt cache in a folder\n--prompt-cache-dir-mib N  size cap\n"

func TestPromptCacheDirArgs(t *testing.T) {
	t.Setenv("GGRUN_PROMPT_CACHE_DIR", "")
	cache := t.TempDir()
	base := []string{"/bin/llama-server", "-m", "/models/a.gguf", "-cram", "4096"}
	got := promptCacheDirArgs(append([]string(nil), base...), helpWithPromptCacheDir, cache, "/models/a.gguf", "/bin/llama-server")
	want := append(append([]string(nil), base...), "--prompt-cache-dir", promptCacheDirFor(cache, "/models/a.gguf", "/bin/llama-server"))
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got %v, want %v", got, want)
	}
	dir := want[len(want)-1]
	if filepath.Dir(dir) != filepath.Join(cache, "prompt-cache") || !strings.HasPrefix(filepath.Base(dir), "a-") {
		t.Errorf("folder %q not under the ggrun cache or not named after the model", dir)
	}

	unchanged := map[string]struct {
		args  []string
		help  string
		cache string
		env   string
	}{
		"backend without the flag": {base, "--slot-save-path PATH\n--prompt-cache-dir-mib N\n", cache, ""},
		"no cache dir":             {base, helpWithPromptCacheDir, "", ""},
		"user folder":              {append(append([]string(nil), base...), "--prompt-cache-dir", "/x"), helpWithPromptCacheDir, cache, ""},
		"user folder, = form":      {append(append([]string(nil), base...), "--prompt-cache-dir=/x"), helpWithPromptCacheDir, cache, ""},
		"prompt cache off":         {[]string{"/bin/llama-server", "--cache-ram", "0"}, helpWithPromptCacheDir, cache, ""},
		"no cache prompt":          {[]string{"/bin/llama-server", "--no-cache-prompt"}, helpWithPromptCacheDir, cache, ""},
		"prompt cache off, = form": {[]string{"/bin/llama-server", "--cache-ram=0"}, helpWithPromptCacheDir, cache, ""},
		"opted out":                {base, helpWithPromptCacheDir, cache, "off"},
	}
	for name, tc := range unchanged {
		t.Run(name, func(t *testing.T) {
			t.Setenv("GGRUN_PROMPT_CACHE_DIR", tc.env)
			in := append([]string(nil), tc.args...)
			if got := promptCacheDirArgs(in, tc.help, tc.cache, "/models/a.gguf", "/bin/llama-server"); !reflect.DeepEqual(got, tc.args) {
				t.Errorf("argv changed: %v", got)
			}
		})
	}
}

func TestPromptCacheDirForSeparatesModelsAndBackends(t *testing.T) {
	a := promptCacheDirFor("/c", "/m/model one.gguf", "/b/server")
	if a != promptCacheDirFor("/c", "/m/model one.gguf", "/b/server") {
		t.Fatal("folder not stable")
	}
	if a == promptCacheDirFor("/c", "/m/other.gguf", "/b/server") || a == promptCacheDirFor("/c", "/m/model one.gguf", "/b2/server") {
		t.Fatal("another model or backend shares the folder")
	}
	if strings.ContainsAny(filepath.Base(a), " /") {
		t.Errorf("unsafe folder name %q", filepath.Base(a))
	}
}

func TestPrunePromptCacheDirs(t *testing.T) {
	cache := t.TempDir()
	root := filepath.Join(cache, "prompt-cache")
	now := time.Now()
	mk := func(name string, size int64, age time.Duration, extra string) string {
		dir := filepath.Join(root, name)
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		files := []string{filepath.Join(dir, "0123.pcache")}
		if err := os.WriteFile(files[0], nil, 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.Truncate(files[0], size); err != nil { // sparse: no real disk use
			t.Fatal(err)
		}
		if extra != "" {
			files = append(files, filepath.Join(dir, extra))
			if err := os.WriteFile(files[1], []byte("x"), 0o644); err != nil {
				t.Fatal(err)
			}
		}
		at := now.Add(-age)
		for _, p := range files {
			if err := os.Chtimes(p, at, at); err != nil {
				t.Fatal(err)
			}
		}
		return dir
	}
	own := mk("own", 6<<30, 40*24*time.Hour, "")
	stale := mk("stale", 1<<20, 31*24*time.Hour, "")
	oldBig := mk("old-big", 5<<30, 3*24*time.Hour, "")
	newBig := mk("new-big", 5<<30, time.Hour, "")
	foreign := mk("foreign", 9<<30, 60*24*time.Hour, "notes.txt")

	prunePromptCacheDirs([]string{"/bin/llama-server", "--prompt-cache-dir", own}, cache, now)

	exists := func(p string) bool { _, err := os.Stat(p); return err == nil }
	for p, want := range map[string]bool{own: true, stale: false, oldBig: false, newBig: true, foreign: true} {
		if exists(p) != want {
			t.Errorf("%s exists = %v, want %v", filepath.Base(p), !want, want)
		}
	}

	// a folder outside the ggrun cache is never a reason to prune
	prunePromptCacheDirs([]string{"/bin/llama-server", "--prompt-cache-dir", "/elsewhere/x"}, cache, now.Add(365*24*time.Hour))
	if !exists(newBig) {
		t.Error("pruned for a folder outside the ggrun cache")
	}
}
