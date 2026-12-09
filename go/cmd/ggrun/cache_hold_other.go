//go:build !linux

package main

import (
	"fmt"
	"os"
	"runtime"
)

// ggrun cache hold locks page cache with mmap and mlock and identifies its
// helper through /proc: Linux only.

func cmdCache([]string) {
	fmt.Fprintf(os.Stderr, "ggrun cache: not supported on %s (Linux only)\n", runtime.GOOS)
	os.Exit(1)
}

func runCacheHoldHelper([]string) {}
