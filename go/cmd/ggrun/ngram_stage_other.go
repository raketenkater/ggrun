//go:build !linux

package main

import "errors"

// Lookup-table staging tells devices and FUSE mounts apart through Linux
// stat and statfs data: Linux only.
const ngramStagingSupported = false

var errNgramStagingUnsupported = errors.New("lookup-table staging is supported on Linux only")

func fileDevice(string) (uint64, error) { return 0, errNgramStagingUnsupported }

func isFUSEPath(string) bool { return false }

func diskFreeBytes(string) (int64, error) { return 0, errNgramStagingUnsupported }

func tryLockFile(string) (func(), bool, error) { return nil, false, errNgramStagingUnsupported }
