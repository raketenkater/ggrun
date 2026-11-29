package amdprofile

import (
	"bufio"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"strings"
	"sync"
	"syscall"
	"time"
)

// GuardCommand is the hidden subcommand that runs the restore guardian.
const GuardCommand = "__amd-profile-restore"

// The guardian is a second ggrun process that restores the cards when the
// launch process ends, however that process alone ends (return, os.Exit, a
// signal, a kill). It runs in a session of its own (a terminal's Ctrl+C or
// hangup does not reach it), in "/", with no environment and no stderr, and
// reads a pipe whose write end only the launch process holds (the pipe is
// close-on-exec, so no backend inherits it). Each change is sent to it and
// acknowledged before the first write to the card. EOF on the pipe is the
// signal to restore.
//
// A journal file per card in the cache directory survives a kill of both
// processes (a kill by name, a cgroup or OOM kill); the next launch repairs
// such a card (Reconcile). The guardian appends what it could not restore, or
// left because someone else changed it, to a report the next launch prints.

const (
	reportFile   = "restore-report.log"
	readyByte    = 'R'
	ackByte      = 'A'
	guardTimeout = 5 * time.Second
)

type guardMessage struct {
	Op   string `json:"op"` // intent, held, drop
	Card Card   `json:"card"`
}

// journalEntry is one card's record. The start times (clock ticks since
// boot) tell a live process from a reused PID; the boot id tells a record of
// an earlier boot, whose card the reboot already reset.
type journalEntry struct {
	Card          Card   `json:"card"`
	Holder        int    `json:"holder_pid"`
	HolderStart   uint64 `json:"holder_start,omitempty"`
	Guardian      int    `json:"guardian_pid"`
	GuardianStart uint64 `json:"guardian_start,omitempty"`
	BootID        string `json:"boot_id,omitempty"`
}

// GuardOptions start a guardian.
type GuardOptions struct {
	Exe        string   // the ggrun binary; on Linux /proc/self/exe
	Argv0      string   // the guardian's argv[0] as ps shows it; "" keeps Exe
	JournalDir string   // absolute; created if missing
	Env        []string // the guardian's environment (tests); nil: none
	// OnLost is called once if the guardian exits while the launch still runs;
	// the cards are then restored at once and msg says how that went.
	OnLost func(msg string)
}

// Guard is a running guardian; it implements Holder.
type Guard struct {
	sys     Sysfs
	opts    GuardOptions
	cmd     *exec.Cmd
	w       *os.File
	acks    chan byte
	exited  chan struct{}
	mu      sync.Mutex
	cards   map[string]Card
	release bool
	broken  bool // a reply timed out: later replies cannot be matched
	lost    sync.Once
}

// live keeps every guardian's pipe referenced for the life of the process:
// an unreferenced os.File would be closed by its finalizer.
var (
	liveMu sync.Mutex
	live   []*Guard
)

// StartGuard starts a guardian and waits until it is ready.
func StartGuard(s Sysfs, o GuardOptions) (*Guard, error) {
	if !filepath.IsAbs(o.JournalDir) {
		return nil, fmt.Errorf("journal directory %q is not absolute", o.JournalDir)
	}
	if err := os.MkdirAll(o.JournalDir, 0o700); err != nil {
		return nil, err
	}
	r, w, err := os.Pipe()
	if err != nil {
		return nil, err
	}
	ar, aw, err := os.Pipe()
	if err != nil {
		_ = r.Close()
		_ = w.Close()
		return nil, err
	}
	cmd := exec.Command(o.Exe, GuardCommand, o.JournalDir)
	if o.Argv0 != "" {
		cmd.Args[0] = o.Argv0
	}
	cmd.Dir = "/"
	cmd.Env = o.Env
	if cmd.Env == nil {
		cmd.Env = []string{}
	}
	cmd.Stdin, cmd.Stdout, cmd.Stderr = r, aw, nil
	cmd.SysProcAttr = detachedAttr()
	err = cmd.Start()
	_ = r.Close()
	_ = aw.Close()
	if err != nil {
		_ = w.Close()
		_ = ar.Close()
		return nil, err
	}
	g := &Guard{sys: s, opts: o, cmd: cmd, w: w, acks: make(chan byte, 1), exited: make(chan struct{}), cards: map[string]Card{}}
	go func() {
		br := bufio.NewReader(ar)
		for {
			b, err := br.ReadByte()
			if err != nil {
				close(g.acks)
				_ = ar.Close()
				return
			}
			g.acks <- b
		}
	}()
	go func() {
		_ = cmd.Wait()
		close(g.exited)
		g.mu.Lock()
		released := g.release
		g.mu.Unlock()
		if !released {
			g.lostGuardian()
		}
	}()
	if err := g.await(readyByte); err != nil {
		g.mu.Lock()
		g.release = true
		g.mu.Unlock()
		_ = cmd.Process.Kill()
		<-g.exited
		_ = w.Close()
		return nil, fmt.Errorf("the restore guardian did not get ready: %w", err)
	}
	liveMu.Lock()
	live = append(live, g)
	liveMu.Unlock()
	return g, nil
}

func (g *Guard) await(want byte) error {
	select {
	case b, ok := <-g.acks:
		if !ok {
			return errors.New("it exited")
		}
		if b != want {
			g.markBroken()
			return fmt.Errorf("unexpected reply %q", b)
		}
		return nil
	case <-time.After(guardTimeout):
		g.markBroken()
		return errors.New("no reply")
	}
}

func (g *Guard) markBroken() {
	g.mu.Lock()
	g.broken = true
	g.mu.Unlock()
}

// gone reports whether the guardian exited, waiting up to wait for it: a
// failed write to its pipe can come just before its exit is seen.
func (g *Guard) gone(wait time.Duration) bool {
	select {
	case <-g.exited:
		return true
	case <-time.After(wait):
		return false
	}
}

// Lock takes the card's lock file in the journal directory.
func (g *Guard) Lock(address string) (func(), error) {
	return lockCard(g.opts.JournalDir, address)
}

func (g *Guard) send(op string, c Card) error {
	g.mu.Lock()
	broken := g.broken
	g.mu.Unlock()
	if broken {
		return errors.New("an earlier reply of the restore guardian timed out")
	}
	b, err := json.Marshal(guardMessage{Op: op, Card: c})
	if err != nil {
		return err
	}
	if _, err := g.w.Write(append(b, '\n')); err != nil {
		return err
	}
	return g.await(ackByte)
}

func (g *Guard) journalPath(address string) string {
	return filepath.Join(g.opts.JournalDir, address+".json")
}

func (g *Guard) journal(c Card) error {
	gpid := g.cmd.Process.Pid
	b, err := json.Marshal(journalEntry{Card: c, Holder: os.Getpid(), HolderStart: processStart(os.Getpid()),
		Guardian: gpid, GuardianStart: processStart(gpid), BootID: bootID()})
	if err != nil {
		return err
	}
	tmp := g.journalPath(c.Address) + ".tmp"
	if err := os.WriteFile(tmp, b, 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, g.journalPath(c.Address))
}

// Intent journals the change and hands it to the guardian before any write.
func (g *Guard) Intent(c Card) error {
	if !ValidAddress(c.Address) {
		return fmt.Errorf("%q is not a PCI address", c.Address)
	}
	if err := g.journal(c); err != nil {
		return fmt.Errorf("journal: %w", err)
	}
	if err := g.send("intent", c); err != nil {
		_ = os.Remove(g.journalPath(c.Address))
		return err
	}
	g.mu.Lock()
	g.cards[c.Address] = c
	g.mu.Unlock()
	return nil
}

// Held records the observed result.
func (g *Guard) Held(c Card) error {
	g.mu.Lock()
	g.cards[c.Address] = c
	g.mu.Unlock()
	jerr := g.journal(c)
	if err := g.send("held", c); err != nil {
		if g.gone(time.Second) {
			return ErrGuardianGone
		}
		return err
	}
	return jerr
}

// Drop forgets a card that was put back at once.
func (g *Guard) Drop(c Card) error {
	if err := g.send("drop", c); err != nil && !g.gone(time.Second) {
		return err // the guardian still holds it and checks the card at its end
	}
	g.mu.Lock()
	delete(g.cards, c.Address)
	g.mu.Unlock()
	return os.Remove(g.journalPath(c.Address))
}

// lockWait bounds the wait for a card's lock: a holder hung in a sysfs write
// or on a stalled home directory must not stop every later launch.
var lockWait = 10 * time.Second

// ReleaseWait is the time to give ReleaseAll: above the lock bound, so a
// guardian waiting for a card's lock is not reported as late at the very
// moment its own wait ends.
func ReleaseWait() time.Duration { return lockWait + 2*time.Second }

// Release ends the guardian now: it restores and exits, and Release waits
// for that (bounded). Used before this process replaces itself with exec.
func (g *Guard) Release(timeout time.Duration) error {
	g.mu.Lock()
	g.release = true
	g.mu.Unlock()
	_ = g.w.Close()
	select {
	case <-g.exited:
		if code := g.cmd.ProcessState.ExitCode(); code != 0 {
			return fmt.Errorf("the restore guardian exited with status %d", code)
		}
		return nil
	case <-time.After(timeout):
		return errors.New("the restore guardian did not finish in time")
	}
}

// lostGuardian restores the cards itself when the guardian died early.
func (g *Guard) lostGuardian() {
	g.lost.Do(func() {
		g.mu.Lock()
		cards := make([]Card, 0, len(g.cards))
		for _, c := range g.cards {
			cards = append(cards, c)
		}
		g.mu.Unlock()
		if len(cards) == 0 {
			return
		}
		var lines []string
		for _, c := range cards {
			unlock, err := lockCard(g.opts.JournalDir, c.Address)
			if err != nil {
				unlock = func() {} // restore anyway: the state check keeps it safe
			}
			g.mu.Lock()
			_, still := g.cards[c.Address] // a launch that put it back dropped it
			g.mu.Unlock()
			if still {
				lines = append(lines, restoreLocked(g.sys, g.opts.JournalDir, c)...)
			}
			unlock()
		}
		msg := "the restore guardian exited early; the previous state was put back"
		if len(lines) > 0 {
			msg = "the restore guardian exited early: " + strings.Join(lines, "; ")
		}
		if g.opts.OnLost != nil {
			g.opts.OnLost(msg)
		}
	})
}

// ReleaseAll releases every guardian of this process (bounded per guardian).
func ReleaseAll(timeout time.Duration) []error {
	liveMu.Lock()
	gs := live
	live = nil
	liveMu.Unlock()
	var errs []error
	for _, g := range gs {
		if err := g.Release(timeout); err != nil {
			errs = append(errs, err)
		}
	}
	return errs
}

// restoreAndClear restores cards, removes the journal of each card it is done
// with, and returns a line for each card it left or failed on.
func restoreAndClear(s Sysfs, dir string, cards []Card) []string {
	var lines []string
	for _, c := range cards {
		if !ValidAddress(c.Address) {
			continue
		}
		unlock, lerr := lockCard(dir, c.Address)
		if lerr != nil {
			// Restore anyway: leaving the card changed is worse, and the
			// state check leaves a card someone else set alone.
			unlock = func() {}
		}
		lines = append(lines, restoreLocked(s, dir, c)...)
		unlock()
	}
	return lines
}

// restoreLocked restores one card under its lock and drops its journal when
// done with it, or when the card itself is gone.
func restoreLocked(s Sysfs, dir string, c Card) []string {
	var lines []string
	r := s.Restore([]Card{c})[0]
	switch {
	case r.Err != nil && errors.Is(r.Err, fs.ErrNotExist):
		lines = append(lines, fmt.Sprintf("%s: the card is gone; its record was dropped", r.Address))
	case r.Err != nil:
		return append(lines, fmt.Sprintf("%s: restore failed: %v", r.Address, r.Err))
	case r.Note != "":
		lines = append(lines, fmt.Sprintf("%s: %s", r.Address, r.Note))
	}
	_ = os.Remove(filepath.Join(dir, c.Address+".json"))
	return lines
}

// GuardMain is the guardian. root is the sysfs root (a constant of the
// caller, never taken from the command line); args is the journal
// directory. It waits for EOF on stdin, then restores. It prints nothing;
// what it could not restore goes to the report in the journal directory.
func GuardMain(root string, args []string, stdin io.Reader, ack io.Writer) int {
	signal.Ignore(syscall.SIGINT, syscall.SIGHUP, syscall.SIGTERM, syscall.SIGPIPE)
	if f, ok := stdin.(*os.File); ok {
		if fi, err := f.Stat(); err != nil || fi.Mode()&os.ModeCharDevice != 0 {
			fmt.Fprintln(os.Stderr, "ggrun "+GuardCommand+": internal command of ggrun launch")
			return 2
		}
	}
	if len(args) != 1 || !filepath.IsAbs(args[0]) {
		return 2
	}
	dir := args[0]
	if fi, err := os.Stat(dir); err != nil || !fi.IsDir() {
		return 2
	}
	if _, err := ack.Write([]byte{readyByte}); err != nil {
		return 2
	}
	cards := map[string]Card{}
	var order []string
	br := bufio.NewReader(stdin)
	for {
		line, err := br.ReadBytes('\n')
		if len(line) > 0 {
			var m guardMessage
			if json.Unmarshal(line, &m) == nil && ValidAddress(m.Card.Address) {
				switch m.Op {
				case "intent", "held":
					if _, seen := cards[m.Card.Address]; !seen {
						order = append(order, m.Card.Address)
					}
					cards[m.Card.Address] = m.Card
				case "drop":
					delete(cards, m.Card.Address)
				}
			}
			_, _ = ack.Write([]byte{ackByte})
		}
		if err != nil {
			break
		}
	}
	var list []Card
	seen := map[string]bool{}
	for _, a := range order {
		if c, ok := cards[a]; ok && !seen[a] {
			seen[a] = true
			list = append(list, c)
		}
	}
	lines := restoreAndClear(Sysfs{Root: root}, dir, list)
	if len(lines) == 0 {
		return 0
	}
	appendReport(dir, lines)
	return 1
}

func appendReport(dir string, lines []string) {
	f, err := os.OpenFile(filepath.Join(dir, reportFile), os.O_WRONLY|os.O_CREATE|os.O_APPEND|oNoFollow, 0o600)
	if err != nil {
		return
	}
	stamp := time.Now().Format(time.RFC3339)
	for _, l := range lines {
		_, _ = fmt.Fprintf(f, "%s %s\n", stamp, l)
	}
	_ = f.Close()
}

// ReadReport returns what earlier guardians could not restore, and clears it.
func ReadReport(dir string) []string {
	path := filepath.Join(dir, reportFile)
	b, err := os.ReadFile(path)
	if err != nil {
		return nil
	}
	_ = os.Remove(path)
	var out []string
	for _, l := range strings.Split(strings.TrimSpace(string(b)), "\n") {
		if l != "" {
			out = append(out, l)
		}
	}
	if n := len(out); n > 20 {
		out = append(out[n-20:], fmt.Sprintf("(%d earlier lines dropped)", n-20))
	}
	return out
}

// Reconcile repairs cards whose journal outlived both its launch process and
// its guardian (a kill of both): each is restored when it still shows what
// was set, and its journal removed. A journal whose guardian or launch still
// runs is left alone. It returns one line per card it handled.
func Reconcile(s Sysfs, dir string) []string {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil
	}
	var lines []string
	for _, e := range entries {
		name := e.Name()
		address := strings.TrimSuffix(name, ".json")
		if !strings.HasSuffix(name, ".json") || !ValidAddress(address) || !e.Type().IsRegular() {
			continue
		}
		if line := reconcileCard(s, dir, address); line != "" {
			lines = append(lines, line)
		}
	}
	return lines
}

func reconcileCard(s Sysfs, dir, address string) string {
	unlock, err := lockCard(dir, address)
	if err != nil {
		return fmt.Sprintf("%s: a record of an earlier launch is not checked now: %v", address, err)
	}
	defer unlock()
	path := filepath.Join(dir, address+".json")
	b, err := os.ReadFile(path) // again under the lock: another launch may have handled it
	if err != nil {
		return ""
	}
	var j journalEntry
	if json.Unmarshal(b, &j) != nil || j.Card.Address != address {
		return ""
	}
	if boot := bootID(); j.BootID != "" && boot != "" && j.BootID != boot {
		_ = os.Remove(path) // the reboot reset the card
		return ""
	}
	if processRuns(j.Guardian, j.GuardianStart) || processRuns(j.Holder, j.HolderStart) {
		return ""
	}
	if res := restoreLocked(s, dir, j.Card); len(res) > 0 {
		return "a previous launch ended without restoring its power profile: " + strings.Join(res, "; ")
	}
	return fmt.Sprintf("%s: a previous launch ended without restoring its power profile; put back %s at level %s", address, j.Card.PrevName, j.Card.PrevLevel)
}
