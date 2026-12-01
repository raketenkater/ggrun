//go:build !unix

package amdprofile

const testHolderEnv = "AMDPROFILE_TEST_HOLDER"

func holderMain() int { return 0 }

const testJoinerEnv = "AMDPROFILE_TEST_JOINER"

func joinerMain() int { return 0 }
