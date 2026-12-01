//go:build !unix

package amdprofile

import (
	"syscall"
	"time"
)

const oNoFollow = 0

func detachedAttr() *syscall.SysProcAttr { return nil }

// processRuns cannot tell here; an entry is never reclaimed.
func processRuns(pid int, start uint64) bool { return true }

func processStart(pid int) uint64 { return 0 }

func bootID() string { return "" }

func lockCard(dir, address string) (func(), error) { return func() {}, nil }

func lockCardWithin(dir, address string, wait time.Duration) (func(), error) {
	return func() {}, nil
}
