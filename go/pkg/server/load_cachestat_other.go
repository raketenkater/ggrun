//go:build !linux

package server

import "errors"

// loadSignalsSupported is false off Linux: no /proc, cachestat or cgroup
// counters, so a no-progress window would watch backend output alone. Such a
// window is applied as the hard total limit it was before.
const loadSignalsSupported = false

func openShardCachestat(string) (cachestatReader, error) {
	return nil, errors.ErrUnsupported
}
