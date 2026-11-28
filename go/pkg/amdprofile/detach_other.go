//go:build !unix

package amdprofile

import "syscall"

const oNoFollow = 0

func detachedAttr() *syscall.SysProcAttr { return nil }

// processRuns cannot tell here; an entry is never reclaimed.
func processRuns(pid int, want string) bool { return true }
