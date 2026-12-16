package main

import (
	"crypto/sha256"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"
)

// promptCacheDirFlag is offered by backend builds that keep their prompt cache
// in a folder, so cached prompts survive a server restart.
const promptCacheDirFlag = "--prompt-cache-dir"

// promptCacheDirArgs passes a prompt-cache folder to a backend that advertises
// the flag. Each model file and backend binary gets its own folder under the
// ggrun cache, because the backend only reuses entries written by the same
// model and build, and it evicts foreign entries first when the folder is full.
// A user flag, a disabled prompt cache, or GGRUN_PROMPT_CACHE_DIR=off leaves
// the argv unchanged.
func promptCacheDirArgs(args []string, backendHelp, cacheDir, modelPath, backendPath string) []string {
	if cacheDir == "" || modelPath == "" || !helpHasExactFlag(backendHelp, promptCacheDirFlag) {
		return args
	}
	if v := strings.ToLower(strings.TrimSpace(os.Getenv("GGRUN_PROMPT_CACHE_DIR"))); v == "off" || v == "0" || v == "false" {
		return args
	}
	for _, a := range args {
		if a == promptCacheDirFlag || strings.HasPrefix(a, promptCacheDirFlag+"=") || a == "--no-cache-prompt" ||
			a == "--cache-ram=0" || a == "-cram=0" {
			return args
		}
	}
	if argIntValue(args, "-cram", "--cache-ram") == 0 {
		return args
	}
	return append(args, promptCacheDirFlag, promptCacheDirFor(cacheDir, modelPath, backendPath))
}

// promptCacheDirFor names the folder for one model file and backend binary.
func promptCacheDirFor(cacheDir, modelPath, backendPath string) string {
	if abs, err := filepath.Abs(modelPath); err == nil {
		modelPath = abs
	}
	if abs, err := filepath.Abs(backendPath); err == nil {
		backendPath = abs
	}
	sum := sha256.Sum256([]byte(modelPath + "\x00" + backendPath))
	name := strings.TrimSuffix(filepath.Base(modelPath), filepath.Ext(modelPath))
	name = strings.Map(func(r rune) rune {
		if r == '-' || r == '_' || r == '.' || (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') {
			return r
		}
		return '_'
	}, name)
	if len(name) > 64 {
		name = name[:64]
	}
	return filepath.Join(cacheDir, "prompt-cache", fmt.Sprintf("%s-%x", name, sum[:6]))
}

// The folders of other models and backends may hold this much in total; the
// backend caps its own folder (8 GiB by default). A folder untouched for
// promptCacheMaxAge is removed whatever its size.
const (
	promptCacheOthersBudget = int64(8) << 30
	promptCacheMaxAge       = 30 * 24 * time.Hour
)

// prunePromptCacheDirs runs before a real backend start (never in a dry run):
// it removes the prompt-cache folders of other models and backends that were
// not used for promptCacheMaxAge, then the least recently used ones until the
// others fit promptCacheOthersBudget. Only folders that hold nothing but
// prompt-cache files are touched.
func prunePromptCacheDirs(serverArgs []string, cacheDir string, now time.Time) {
	if cacheDir == "" {
		return
	}
	keep := ""
	for i, a := range serverArgs {
		if a == promptCacheDirFlag && i+1 < len(serverArgs) {
			keep = serverArgs[i+1]
		}
	}
	root := filepath.Join(cacheDir, "prompt-cache")
	if keep == "" || filepath.Dir(keep) != root {
		return
	}
	type folder struct {
		path string
		size int64
		used time.Time
	}
	var others []folder
	entries, err := os.ReadDir(root)
	if err != nil {
		return
	}
	for _, e := range entries {
		path := filepath.Join(root, e.Name())
		if !e.IsDir() || path == keep {
			continue
		}
		f, ok := folder{path: path}, true
		files, err := os.ReadDir(path)
		if err != nil {
			continue
		}
		for _, file := range files {
			info, err := file.Info()
			name := file.Name()
			if err != nil || !info.Mode().IsRegular() || !(strings.HasSuffix(name, ".pcache") || strings.HasSuffix(name, ".pcache.tmp")) {
				ok = false
				break
			}
			f.size += info.Size()
			if info.ModTime().After(f.used) {
				f.used = info.ModTime()
			}
		}
		if ok {
			others = append(others, f)
		}
	}
	sort.Slice(others, func(i, j int) bool { return others[i].used.Before(others[j].used) })
	var total int64
	for _, f := range others {
		total += f.size
	}
	for _, f := range others {
		if now.Sub(f.used) < promptCacheMaxAge && total <= promptCacheOthersBudget {
			continue
		}
		if err := os.RemoveAll(f.path); err == nil {
			total -= f.size
			fmt.Printf("[launch] removed the prompt cache of another model or backend: %s\n", f.path)
		}
	}
}
