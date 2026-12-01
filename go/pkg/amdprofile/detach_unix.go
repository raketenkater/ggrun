//go:build unix

package amdprofile

import (
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"
)

const oNoFollow = syscall.O_NOFOLLOW

func detachedAttr() *syscall.SysProcAttr { return &syscall.SysProcAttr{Setsid: true} }

// processRuns reports whether pid is alive and, when start is known, is the
// same process that was recorded (not a reused PID).
func processRuns(pid int, start uint64) bool {
	if pid <= 0 {
		return false
	}
	if err := syscall.Kill(pid, 0); err != nil && !errors.Is(err, syscall.EPERM) {
		return false
	}
	if dead := processState(pid); dead == 'Z' || dead == 'X' {
		return false // a zombie (killed, not yet reaped) or dead process
	}
	if start == 0 {
		return true
	}
	now := processStart(pid)
	return now == 0 || now == start
}

// statFields is /proc/<pid>/stat from field 3 (state) on, or nil.
func statFields(pid int) []string {
	b, err := os.ReadFile("/proc/" + strconv.Itoa(pid) + "/stat")
	if err != nil {
		return nil
	}
	s := string(b)
	i := strings.LastIndexByte(s, ')') // the command name may contain spaces
	if i < 0 {
		return nil
	}
	return strings.Fields(s[i+1:])
}

// processState is the state letter of /proc/<pid>/stat (field 3), or 0.
func processState(pid int) byte {
	if f := statFields(pid); len(f) > 0 && f[0] != "" {
		return f[0][0]
	}
	return 0
}

// processStart is the process's start time in clock ticks since boot
// (/proc/<pid>/stat field 22), or 0 when unknown.
func processStart(pid int) uint64 {
	fields := statFields(pid)
	if len(fields) < 20 { // field 3 is fields[0]; field 22 is fields[19]
		return 0
	}
	v, _ := strconv.ParseUint(fields[19], 10, 64)
	return v
}

// bootID identifies the current boot, or "" when unknown.
func bootID() string {
	b, err := os.ReadFile("/proc/sys/kernel/random/boot_id")
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(b))
}

// lockCard takes an exclusive lock on <dir>/<address>.lock, shared by every
// ggrun process of this user.
func lockCard(dir, address string) (func(), error) { return lockCardWithin(dir, address, lockWait) }

// lockCardWithin is lockCard with its own bound.
func lockCardWithin(dir, address string, wait time.Duration) (func(), error) {
	if !ValidAddress(address) {
		return nil, errors.New("not a PCI address")
	}
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return nil, err
	}
	f, err := os.OpenFile(filepath.Join(dir, address+".lock"), os.O_RDWR|os.O_CREATE|oNoFollow, 0o600)
	if err != nil {
		return nil, err
	}
	start := time.Now()
	deadline := start.Add(wait)
	told := false
	for {
		err = syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB)
		if err == nil {
			return func() { _ = f.Close() }, nil
		}
		if !errors.Is(err, syscall.EWOULDBLOCK) && !errors.Is(err, syscall.EINTR) {
			_ = f.Close()
			return nil, err
		}
		if time.Now().After(deadline) {
			_ = f.Close()
			return nil, fmt.Errorf("another ggrun process has held the card's lock for %s", wait)
		}
		if !told && time.Since(start) > lockNoticeAfter {
			told = true
			fmt.Fprintf(lockNoticeOut, "[launch] AMD power profile: waiting for another ggrun launch to finish changing the power profile of %s\n", address)
		}
		time.Sleep(50 * time.Millisecond)
	}
}

// lockNoticeAfter is how long a wait for a card's lock is silent; lockNoticeOut
// receives the one line printed after it.
var (
	lockNoticeAfter           = time.Second
	lockNoticeOut   io.Writer = os.Stderr
)
