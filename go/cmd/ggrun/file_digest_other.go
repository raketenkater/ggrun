//go:build !linux && !darwin

package main

import "os"

func changeTimeAndInode(os.FileInfo) (int64, uint64) { return 0, 0 }
