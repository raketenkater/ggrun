//go:build linux

package main

import (
	"errors"
	"fmt"
	"os"
	"syscall"
)

const ngramStagingSupported = true

// fuseSuperMagic is FUSE_SUPER_MAGIC (statfs f_type of any FUSE mount,
// ntfs-3g included).
const fuseSuperMagic = 0x65735546

func fileDevice(path string) (uint64, error) {
	var st syscall.Stat_t
	if err := syscall.Stat(path, &st); err != nil {
		return 0, err
	}
	return uint64(st.Dev), nil
}

func isFUSEPath(path string) bool {
	var fs syscall.Statfs_t
	return syscall.Statfs(path, &fs) == nil && int64(fs.Type) == fuseSuperMagic
}

func diskFreeBytes(dir string) (int64, error) {
	var fs syscall.Statfs_t
	if err := syscall.Statfs(dir, &fs); err != nil {
		return 0, err
	}
	free := fs.Bavail * uint64(fs.Bsize)
	if free > 1<<62 {
		return 0, fmt.Errorf("implausible free space on %s", dir)
	}
	return int64(free), nil
}

// tryLockFile takes an exclusive flock on path without waiting; busy means
// another open file (another launch) holds it.
func tryLockFile(path string) (unlock func(), busy bool, err error) {
	f, err := os.OpenFile(path, os.O_CREATE|os.O_RDWR, 0o644)
	if err != nil {
		return nil, false, err
	}
	if err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		f.Close()
		if errors.Is(err, syscall.EWOULDBLOCK) {
			return nil, true, nil
		}
		return nil, false, err
	}
	return func() { f.Close() }, false, nil
}
