package amdprofile

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"os/signal"
	"syscall"
)

// GuardCommand is the hidden subcommand that runs the restore guardian.
const GuardCommand = "__amd-profile-restore"

type guardSpec struct {
	Root  string `json:"root"`
	Cards []Card `json:"cards"`
}

// heldPipes keeps the write end of every guardian's pipe open for the life of
// this process: an unreferenced os.File would be closed by its finalizer.
var heldPipes []*os.File

// Hold hands the restore of cards to a guardian process: exe run with
// GuardCommand in a session of its own (so a terminal's Ctrl+C or hangup does
// not reach it), reading a pipe whose write end only this process holds. When
// this process ends for any reason (return, os.Exit, a signal, a kill) the
// pipe reaches EOF and the guardian restores. The pipe is close-on-exec, so no
// other child inherits it. If the guardian cannot start, the cards are
// restored at once and the error says so.
func (s Sysfs) Hold(exe string, cards []Card) (*exec.Cmd, error) {
	if len(cards) == 0 {
		return nil, nil
	}
	spec, err := json.Marshal(guardSpec{Root: s.Root, Cards: cards})
	if err == nil {
		var r, w *os.File
		if r, w, err = os.Pipe(); err == nil {
			cmd := exec.Command(exe, GuardCommand, string(spec))
			cmd.Stdin, cmd.Stdout, cmd.Stderr = r, nil, os.Stderr
			cmd.SysProcAttr = detachedAttr()
			err = cmd.Start()
			_ = r.Close()
			if err == nil {
				heldPipes = append(heldPipes, w)
				return cmd, nil
			}
			_ = w.Close()
		}
	}
	if rerr := errors.Join(s.Restore(cards)...); rerr != nil {
		return nil, fmt.Errorf("the restore guardian did not start (%v), and restoring at once failed: %v", err, rerr)
	}
	return nil, fmt.Errorf("the restore guardian did not start (%v); the previous state was put back", err)
}

// GuardMain is the guardian: it waits for EOF on stdin, then restores the
// cards in args[0]. It stays silent on success, so nothing lands after the
// shell prompt; a failure goes to stderr, written after the restore.
func GuardMain(args []string, stdin io.Reader, stderr io.Writer) int {
	signal.Ignore(syscall.SIGINT, syscall.SIGHUP, syscall.SIGTERM, syscall.SIGPIPE)
	if len(args) != 1 {
		fmt.Fprintln(stderr, "ggrun "+GuardCommand+": internal command; takes one argument")
		return 2
	}
	var spec guardSpec
	if err := json.Unmarshal([]byte(args[0]), &spec); err != nil || spec.Root == "" {
		fmt.Fprintf(stderr, "ggrun %s: bad argument: %v\n", GuardCommand, err)
		return 2
	}
	_, _ = io.Copy(io.Discard, stdin)
	errs := Sysfs{Root: spec.Root}.Restore(spec.Cards)
	if len(errs) > 0 {
		fmt.Fprintf(stderr, "[launch] AMD power profile restore failed: %v\n", errors.Join(errs...))
		return 1
	}
	return 0
}
