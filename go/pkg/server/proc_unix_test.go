//go:build !windows

package server

import (
	"bufio"
	"io"
	"os"
	"os/exec"
	"testing"
	"time"
)

// A stopped server costs only the time it needs to end. What ignores SIGTERM
// is killed after 2 seconds, also when the process that started it has ended.
func TestKillProcessTreeWaitsOnlyForWhatRuns(t *testing.T) {
	for _, c := range []struct {
		name, script string
		least, most  time.Duration
	}{
		{"ends on SIGTERM", "echo up; exec sleep 60", 0, 1500 * time.Millisecond},
		{"ignores SIGTERM", "trap '' TERM; echo up; sleep 60 & wait; sleep 60", 2 * time.Second, 10 * time.Second},
		{"only its child ignores SIGTERM", "(trap '' TERM; echo up; exec sleep 60) & exec sleep 60", 2 * time.Second, 10 * time.Second},
	} {
		t.Run(c.name, func(t *testing.T) {
			out, in, err := os.Pipe()
			if err != nil {
				t.Fatal(err)
			}
			defer out.Close()
			cmd := exec.Command("sh", "-c", c.script)
			cmd.Stdout = in
			setSysProcAttr(cmd)
			err = cmd.Start()
			in.Close()
			if err != nil {
				t.Fatal(err)
			}
			lines := bufio.NewReader(out)
			if _, err := lines.ReadString('\n'); err != nil {
				t.Fatal(err)
			}
			go func() { _ = cmd.Wait() }()
			begun := time.Now()
			killProcessTree(cmd.Process.Pid)
			if took := time.Since(begun); took < c.least || took > c.most {
				t.Errorf("took %s, want %s to %s", took, c.least, c.most)
			}
			// The pipe ends once no process of the group holds it.
			_ = out.SetReadDeadline(time.Now().Add(10 * time.Second))
			if _, err := lines.ReadString('\n'); err != io.EOF {
				t.Errorf("a process of the group still runs (%v)", err)
			}
		})
	}
}
