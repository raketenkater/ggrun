//go:build unix

package amdprofile

import (
	"bytes"
	"errors"
	"os"
	"strconv"
	"syscall"
)

const oNoFollow = syscall.O_NOFOLLOW

func detachedAttr() *syscall.SysProcAttr { return &syscall.SysProcAttr{Setsid: true} }

// processRuns reports whether pid is alive and its command line contains
// want (a guard against a reused PID). Without /proc an alive PID counts.
func processRuns(pid int, want string) bool {
	if pid <= 0 {
		return false
	}
	if err := syscall.Kill(pid, 0); err != nil && !errors.Is(err, syscall.EPERM) {
		return false
	}
	b, err := os.ReadFile("/proc/" + strconv.Itoa(pid) + "/cmdline")
	if err != nil {
		return !procMounted()
	}
	return bytes.Contains(b, []byte(want))
}

func procMounted() bool {
	_, err := os.Stat("/proc/self")
	return err == nil
}
