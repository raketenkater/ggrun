//go:build !unix

package amdprofile

const testHolderEnv = "AMDPROFILE_TEST_HOLDER"

func holderMain() int { return 0 }
