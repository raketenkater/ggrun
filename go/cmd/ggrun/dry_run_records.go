package main

import (
	"io/fs"
	"os"
	"path/filepath"
	"strings"

	"github.com/raketenkater/ggrun/pkg/config"
)

// A launch learns while it plans: it files the previous run's OOM, a rejected
// backend flag and the memory oracle's rows, and re-plans from what it filed. The
// dry run takes the same steps on a private copy of the saved evidence, so it
// reaches the launch's plan and leaves nothing behind.

// scratchRecordsMaxBytes keeps staged tables, helper models and other bulk data
// out of the copy; every evidence file is far smaller.
const scratchRecordsMaxBytes = 8 << 20

// scratchRecords returns the plan's config with CacheDir and LogDir pointing at
// the private copy, made on the first call. Without a copy the dry run goes on:
// it skips the steps that need one, says so, and the estimate judges the fit
// (dryRunPreflight).
func (p *launchPlan) scratchRecords() (records *config.Config, err error) {
	if p.scratch != nil || p.scratchErr != nil {
		return p.scratch, p.scratchErr
	}
	defer func() { p.scratchErr = err }()
	dir, err := os.MkdirTemp("", "ggrun-dry-run-")
	if err != nil {
		return nil, err
	}
	scratch := *p.Config
	scratch.CacheDir, scratch.LogDir = filepath.Join(dir, "cache"), filepath.Join(dir, "logs")
	if scratch.NgramStageDir == "" { // staged copies stay where they are
		scratch.NgramStageDir = filepath.Join(p.Config.CacheDir, "ngram-stage")
	}
	if p.Req.argvCacheDir == "" {
		p.Req.argvCacheDir = p.Config.CacheDir
	}
	p.scratch, p.scratchDir = &scratch, dir
	if err := copyRecords(p.Config.CacheDir, scratch.CacheDir); err != nil {
		p.discardScratch()
		return nil, err
	}
	// The one log a Claude launch looks for: its own scope's, and the marker
	// that says its OOM was already filed.
	from := claudeOOMMarkerPath(p.Config, p.Req, p.Model, p.Backend, p.ServerArgv)
	to := claudeOOMMarkerPath(&scratch, p.Req, p.Model, p.Backend, p.ServerArgv)
	err = os.MkdirAll(scratch.LogDir, 0o700)
	for _, suffix := range []string{"", ".oom-recorded"} {
		if err == nil {
			err = copyRecord(strings.TrimSuffix(from, ".oom-recorded")+suffix, strings.TrimSuffix(to, ".oom-recorded")+suffix)
		}
	}
	if err != nil {
		p.discardScratch()
		return nil, err
	}
	return p.scratch, nil
}

func (p *launchPlan) discardScratch() {
	if p == nil || p.scratchDir == "" {
		return
	}
	_ = os.RemoveAll(p.scratchDir)
	p.scratch, p.scratchDir = nil, ""
}

// copyRecords copies the evidence files below from. What cannot be read is left
// out: a launch could not read it either.
func copyRecords(from, to string) error {
	if err := os.MkdirAll(to, 0o700); err != nil || from == "" {
		return err
	}
	return filepath.WalkDir(from, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			if d != nil && d.IsDir() {
				return fs.SkipDir
			}
			return nil
		}
		rel, err := filepath.Rel(from, path)
		if err != nil || rel == "." {
			return err
		}
		if d.IsDir() {
			return os.MkdirAll(filepath.Join(to, rel), 0o700)
		}
		info, err := d.Info()
		if err != nil || !info.Mode().IsRegular() || info.Size() > scratchRecordsMaxBytes || d.Name() == "remote-claude-token" {
			return nil
		}
		return copyRecord(path, filepath.Join(to, rel))
	})
}

// copyRecord copies one file; one that is missing or unreadable is skipped.
func copyRecord(from, to string) error {
	data, err := os.ReadFile(from)
	if err != nil {
		return nil
	}
	if err := os.WriteFile(to, data, 0o600); err != nil {
		return err
	}
	if info, err := os.Stat(from); err == nil {
		_ = os.Chtimes(to, info.ModTime(), info.ModTime()) // some evidence ages by its file time
	}
	return nil
}
