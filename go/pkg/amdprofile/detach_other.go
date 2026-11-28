//go:build !unix

package amdprofile

import "syscall"

func detachedAttr() *syscall.SysProcAttr { return nil }
