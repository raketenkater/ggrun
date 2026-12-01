package main

import (
	"os"
	"testing"
)

// TestMain lets the test binary act as the restore guardian, through the
// same entry as the ggrun binary (runAMDProfileGuard).
func TestMain(m *testing.M) {
	runAMDProfileGuard(os.Args[1:])
	os.Exit(m.Run())
}
