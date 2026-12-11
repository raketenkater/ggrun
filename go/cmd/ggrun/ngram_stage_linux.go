//go:build linux

package main

import (
	"fmt"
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
