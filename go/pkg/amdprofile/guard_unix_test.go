//go:build unix

package amdprofile

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// Hold starts a real guardian (this test binary, see TestMain); closing the
// pipe, as the end of the launch process does, makes it restore.
func TestHoldGuardianRestoresWhenHolderEnds(t *testing.T) {
	h := newFakeHost(t)
	h.add(t, addrA, 5, "manual")
	card := Card{Address: addrA, PrevLevel: "auto", PrevProfile: 0, PrevName: "BOOTUP_DEFAULT", Compute: 5, WroteManual: true}
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	cmd, err := Sysfs{Root: h.root}.Hold(exe, []Card{card})
	if err != nil || cmd == nil {
		t.Fatalf("hold: %v", err)
	}
	if cmd.SysProcAttr == nil || !cmd.SysProcAttr.Setsid {
		t.Fatal("guardian not in its own session")
	}
	time.Sleep(100 * time.Millisecond)
	if b, _ := os.ReadFile(filepath.Join(h.root, addrA, LevelFile)); strings.TrimSpace(string(b)) != "manual" {
		t.Fatalf("restored while held: %q", b)
	}
	w := heldPipes[len(heldPipes)-1]
	heldPipes = heldPipes[:len(heldPipes)-1]
	_ = w.Close()
	if err := cmd.Wait(); err != nil {
		t.Fatalf("guardian: %v", err)
	}
	if b, _ := os.ReadFile(filepath.Join(h.root, addrA, LevelFile)); string(b) != "auto" {
		t.Fatalf("level %q after the holder ended", b)
	}
}
