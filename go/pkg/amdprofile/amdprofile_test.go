package amdprofile

import (
	"errors"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"
)

// Layouts printed by the kernel's get_power_profile_mode functions.
const (
	// vega20_hwmgr.c / navi10_ppt.c / smu_v13_0_0_ppt.c: "%2d %14s%s:\n", then
	// per-clock lines "%19s %d(%13s) ...".
	vega20Layout = `NUM        MODE_NAME BUSY_SET_POINT FPS USE_RLC_BUSY MIN_ACTIVE_LEVEL
 0 BOOTUP_DEFAULT*:
                    0(       GFXCLK)       0       5       1       0       4     800       1       0
                    1(       SOCCLK)       0       5       1       0       4     800       1       0
 1 3D_FULL_SCREEN :
                    0(       GFXCLK)      70      60       0       0       3    1000       1       0
 2   POWER_SAVING :
 3          VIDEO :
 4             VR :
 5        COMPUTE :
                    0(       GFXCLK)       0       5       0       0       3    1000       0       0
 6         CUSTOM :
`
	// vega10_hwmgr.c: "%3d %14s%s: %14d %3d %10d %14d\n".
	vega10Layout = `NUM        MODE_NAME BUSY_SET_POINT FPS USE_RLC_BUSY MIN_ACTIVE_LEVEL
  0 BOOTUP_DEFAULT : 70  60          0              0
  1 3D_FULL_SCREEN*: 70  60          1              3
  2   POWER_SAVING : 90  60          0              0
  3          VIDEO : 70  60          0              0
  4             VR : 70  90          0              0
  5        COMPUTE : 30  60          0              6
  6         CUSTOM :  0   0          0              0
`
	// smu7_hwmgr.c: active "%3d %14s %s: ..." (the star after a space),
	// others "%3d %16s: ...".
	smu7Layout = `NUM        MODE_NAME     SCLK_UP_HYST   SCLK_DOWN_HYST SCLK_ACTIVE_LEVEL     MCLK_UP_HYST   MCLK_DOWN_HYST MCLK_ACTIVE_LEVEL
  0   BOOTUP_DEFAULT:        -                -                -                -                -                -
  1   3D_FULL_SCREEN *:        0              100               30                0              100               10
  2     POWER_SAVING:       10                0               30                -                -                -
  3            VIDEO:        -                -                -               10               16               31
  4               VR:        0               11               50                0              100               10
  5          COMPUTE:        0                5               30                -                -                -
  6           CUSTOM:        -                -                -                -                -                -
`
	// renoir_ppt.c / vangogh_ppt.c / arcturus_ppt.c: "%2d %14s%s\n", no colon.
	renoirLayout = ` 0 BOOTUP_DEFAULT 
 1 3D_FULL_SCREEN 
 2   POWER_SAVING 
 3          VIDEO 
 4             VR 
 5        COMPUTE*
 6         CUSTOM 
`
	// smu_v13_0_7_ppt.c: one header row of "%d %-14s%s" cells, then one row
	// per coefficient.
	smu1307Layout = "                              0 BOOTUP_DEFAULT* 1 3D_FULL_SCREEN  2 POWER_SAVING    3 VIDEO           4 VR              5 COMPUTE         6 CUSTOM          7 WINDOW_3D       \n" +
		"ActiveHystLimit               0                 1                 0                 0                 0                 0                 0                 0                 \n" +
		"IdleHystLimit                 5                 5                 5                 5                 5                 5                 5                 5                 \n"
)

func TestParseProfilesLayouts(t *testing.T) {
	for name, tc := range map[string]struct {
		text   string
		active string
		n      int
	}{
		"vega20":      {vega20Layout, "BOOTUP_DEFAULT", 7},
		"vega10":      {vega10Layout, "3D_FULL_SCREEN", 7},
		"smu7":        {smu7Layout, "3D_FULL_SCREEN", 7},
		"renoir":      {renoirLayout, "COMPUTE", 7},
		"smu_v13_0_7": {smu1307Layout, "BOOTUP_DEFAULT", 8},
	} {
		ps := ParseProfiles(tc.text)
		if len(ps) != tc.n {
			t.Fatalf("%s: %d profiles, want %d: %+v", name, len(ps), tc.n, ps)
		}
		st := state{profiles: ps}
		if a, ok := st.active(); !ok || a.Name != tc.active {
			t.Fatalf("%s: active %+v, want %s", name, a, tc.active)
		}
		if c, ok := st.find(compute); !ok || c.Index != 5 {
			t.Fatalf("%s: COMPUTE %+v", name, c)
		}
	}
	if ps := ParseProfiles("unknown layout\nfoo: bar\n"); len(ps) != 0 {
		t.Fatalf("unrecognised layout parsed: %+v", ps)
	}
}

// fakeCard emulates one card's two sysfs files.
type fakeCard struct {
	t           *testing.T
	dir         string
	level       string
	names       []string
	active      int
	powerplay   bool // profile writes need level manual (Vega and older)
	failProfile int  // fail this many profile writes from now (0: none)
	stuck       bool // accept profile writes without moving the marker
	writes      []string
}

func newFakeCard(t *testing.T, root, address string, names []string, active int, level string) *fakeCard {
	t.Helper()
	c := &fakeCard{t: t, dir: filepath.Join(root, address), level: level, names: names, active: active, powerplay: true}
	if err := os.MkdirAll(c.dir, 0o755); err != nil {
		t.Fatal(err)
	}
	c.render()
	return c
}

var defaultNames = []string{"BOOTUP_DEFAULT", "3D_FULL_SCREEN", "POWER_SAVING", "VIDEO", "VR", "COMPUTE", "CUSTOM"}

func (c *fakeCard) render() {
	var b strings.Builder
	b.WriteString("NUM        MODE_NAME BUSY_SET_POINT FPS USE_RLC_BUSY MIN_ACTIVE_LEVEL\n")
	for i, n := range c.names {
		star := " "
		if i == c.active {
			star = "*"
		}
		b.WriteString(strings.Repeat(" ", 1) + strconv.Itoa(i) + " " + strings.Repeat(" ", max(0, 14-len(n))) + n + star + ":\n")
		b.WriteString("                    0(       GFXCLK)       0       5       1       0       4     800       1       0\n")
	}
	for name, body := range map[string]string{LevelFile: c.level + "\n", ProfileFile: b.String()} {
		p := filepath.Join(c.dir, name)
		mode := os.FileMode(0o644)
		if fi, err := os.Stat(p); err == nil {
			mode = fi.Mode().Perm()
			_ = os.Chmod(p, 0o644)
		}
		if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
			c.t.Fatal(err)
		}
		_ = os.Chmod(p, mode)
	}
}

func (c *fakeCard) write(file, value string) error {
	c.writes = append(c.writes, file+"="+value)
	switch file {
	case LevelFile:
		switch value {
		case "auto", "manual", "high", "low":
			c.level = value
		default:
			return syscall.EINVAL
		}
	case ProfileFile:
		if c.failProfile > 0 {
			c.failProfile--
			return syscall.EINVAL
		}
		if c.powerplay && c.level != "manual" {
			return syscall.EINVAL
		}
		n, err := strconv.Atoi(value)
		if err != nil || n < 0 || n >= len(c.names) {
			return syscall.EINVAL
		}
		if !c.stuck {
			c.active = n
		}
	}
	c.render()
	return nil
}

type fakeHost struct {
	root  string
	cards map[string]*fakeCard
}

func newFakeHost(t *testing.T) *fakeHost {
	return &fakeHost{root: t.TempDir(), cards: map[string]*fakeCard{}}
}

func (h *fakeHost) add(t *testing.T, address string, active int, level string) *fakeCard {
	c := newFakeCard(t, h.root, address, defaultNames, active, level)
	h.cards[address] = c
	return c
}

func (h *fakeHost) sysfs() Sysfs {
	return Sysfs{Root: h.root, Write: func(path, value string) error {
		c := h.cards[filepath.Base(filepath.Dir(path))]
		if c == nil {
			return syscall.ENOENT
		}
		return c.write(filepath.Base(path), value)
	}}
}

const addrA, addrB = "0000:0c:00.0", "0000:0d:00.0"

func TestApplyPowerplaySetsManualThenComputeAndRestores(t *testing.T) {
	h := newFakeHost(t)
	c := h.add(t, addrA, 0, "auto")
	s := h.sysfs()
	out := s.Apply([]string{addrA})
	if len(out) != 1 || !out[0].Set {
		t.Fatalf("outcome %+v", out)
	}
	if c.level != "manual" || c.active != 5 {
		t.Fatalf("card at %s/%d, want manual/COMPUTE", c.level, c.active)
	}
	want := Card{Address: addrA, PrevLevel: "auto", PrevProfile: 0, PrevName: "BOOTUP_DEFAULT", Compute: 5, WroteManual: true}
	if out[0].Card != want {
		t.Fatalf("card %+v, want %+v", out[0].Card, want)
	}
	if errs := s.Restore([]Card{out[0].Card}); len(errs) > 0 {
		t.Fatal(errs)
	}
	if c.level != "auto" || c.active != 0 {
		t.Fatalf("restored to %s/%d, want auto/0", c.level, c.active)
	}
	// The profile goes back before the level: powerplay refuses it at auto.
	if got := strings.Join(c.writes[len(c.writes)-2:], " "); got != ProfileFile+"=0 "+LevelFile+"=auto" {
		t.Fatalf("restore order: %s", got)
	}
}

func TestApplySwsmuNeedsNoManual(t *testing.T) {
	h := newFakeHost(t)
	c := h.add(t, addrA, 0, "auto")
	c.powerplay = false
	s := h.sysfs()
	out := s.Apply([]string{addrA})
	if !out[0].Set || out[0].Card.WroteManual || c.level != "auto" || c.active != 5 {
		t.Fatalf("outcome %+v, card %s/%d", out[0], c.level, c.active)
	}
	if errs := s.Restore([]Card{out[0].Card}); len(errs) > 0 || c.active != 0 || c.level != "auto" {
		t.Fatalf("restore %v, card %s/%d", errs, c.level, c.active)
	}
	for _, w := range c.writes {
		if strings.HasPrefix(w, LevelFile) {
			t.Fatalf("level written on a card that accepts the profile at auto: %v", c.writes)
		}
	}
}

func TestApplyNotWritableChangesNothing(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("root ignores file modes")
	}
	h := newFakeHost(t)
	c := h.add(t, addrA, 0, "auto")
	for _, f := range []string{LevelFile, ProfileFile} {
		if err := os.Chmod(filepath.Join(c.dir, f), 0o444); err != nil {
			t.Fatal(err)
		}
	}
	// The real writer: a permission refusal must come before any write.
	s := Sysfs{Root: h.root}
	out := s.Apply([]string{addrA})
	if out[0].Set || !out[0].NotWritable {
		t.Fatalf("outcome %+v", out[0])
	}
	if b, _ := os.ReadFile(filepath.Join(c.dir, LevelFile)); strings.TrimSpace(string(b)) != "auto" {
		t.Fatalf("level changed: %q", b)
	}
}

func TestApplyLeavesCardsAlone(t *testing.T) {
	for name, tc := range map[string]struct {
		names  []string
		active int
		level  string
		note   string
	}{
		"compute missing":  {[]string{"BOOTUP_DEFAULT", "3D_FULL_SCREEN", "POWER_SAVING"}, 0, "auto", "no COMPUTE"},
		"already compute":  {defaultNames, 5, "manual", "already active"},
		"compute at auto":  {defaultNames, 5, "auto", "already active"}, // the kernel's own, under ROCm
		"custom active":    {defaultNames, 6, "manual", "CUSTOM"},
		"explicit level":   {defaultNames, 0, "high", "explicit"},
		"manual by user":   {defaultNames, 1, "manual", "explicit"},
		"no active marker": {defaultNames, -1, "auto", "not marked"},
	} {
		h := newFakeHost(t)
		c := newFakeCard(t, h.root, addrA, tc.names, tc.active, tc.level)
		h.cards[addrA] = c
		out := h.sysfs().Apply([]string{addrA})
		if out[0].Set || out[0].NotWritable || !strings.Contains(out[0].Note, tc.note) {
			t.Fatalf("%s: outcome %+v", name, out[0])
		}
		if len(c.writes) != 0 {
			t.Fatalf("%s: wrote %v", name, c.writes)
		}
	}
	h := newFakeHost(t)
	if out := h.sysfs().Apply([]string{addrA}); out[0].Set || !strings.Contains(out[0].Note, "no power profile files") {
		t.Fatalf("missing files: %+v", out[0])
	}
}

func TestApplyFailedSecondWritePutsLevelBack(t *testing.T) {
	h := newFakeHost(t)
	c := h.add(t, addrA, 0, "auto")
	c.failProfile = 2 // the write at auto and the one at manual
	out := h.sysfs().Apply([]string{addrA})
	if out[0].Set {
		t.Fatalf("outcome %+v", out[0])
	}
	if c.level != "auto" || c.active != 0 {
		t.Fatalf("card left at %s/%d; manual must never stay behind", c.level, c.active)
	}
	if !strings.Contains(out[0].Note, "level auto put back") {
		t.Fatalf("note %q", out[0].Note)
	}
}

// A card that accepts the writes but never reports COMPUTE: the level ggrun
// wrote goes back, whatever the card shows.
func TestApplyUnconfirmedWritePutsLevelBack(t *testing.T) {
	h := newFakeHost(t)
	c := h.add(t, addrA, 0, "auto")
	c.stuck = true
	out := h.sysfs().Apply([]string{addrA})
	if out[0].Set || !strings.Contains(out[0].Note, "previous state put back") {
		t.Fatalf("outcome %+v", out[0])
	}
	if c.level != "auto" {
		t.Fatalf("level %s; manual left behind (writes %v)", c.level, c.writes)
	}
}

func TestApplyFailedLevelPutBackIsReported(t *testing.T) {
	h := newFakeHost(t)
	c := h.add(t, addrA, 0, "auto")
	c.failProfile = 2
	s := h.sysfs()
	inner := s.Write
	levelWrites := 0
	s.Write = func(path, value string) error {
		if filepath.Base(path) == LevelFile {
			levelWrites++
			if levelWrites == 2 {
				return errors.New("io error")
			}
		}
		return inner(path, value)
	}
	out := s.Apply([]string{addrA})
	if out[0].Set || !strings.Contains(out[0].Note, "stays at level manual") {
		t.Fatalf("outcome %+v", out[0])
	}
}

func TestApplyTwoCardsIndependently(t *testing.T) {
	h := newFakeHost(t)
	a := h.add(t, addrA, 0, "auto")
	b := h.add(t, addrB, 5, "manual") // already COMPUTE
	s := h.sysfs()
	out := s.Apply([]string{addrA, addrB})
	if !out[0].Set || out[1].Set {
		t.Fatalf("outcomes %+v", out)
	}
	var held []Card
	for _, o := range out {
		if o.Set {
			held = append(held, o.Card)
		}
	}
	if errs := s.Restore(held); len(errs) > 0 {
		t.Fatal(errs)
	}
	if a.level != "auto" || a.active != 0 {
		t.Fatalf("card A %s/%d", a.level, a.active)
	}
	if b.level != "manual" || b.active != 5 {
		t.Fatalf("card B, set by someone else, was restored away: %s/%d", b.level, b.active)
	}
}

func TestRestoreLeavesACardChangedSince(t *testing.T) {
	h := newFakeHost(t)
	c := h.add(t, addrA, 0, "auto")
	s := h.sysfs()
	out := s.Apply([]string{addrA})
	if !out[0].Set {
		t.Fatal(out[0])
	}
	_ = c.write(ProfileFile, "1") // the user picks another profile meanwhile
	n := len(c.writes)
	if errs := s.Restore([]Card{out[0].Card}); len(errs) > 0 || len(c.writes) != n {
		t.Fatalf("restore %v wrote %v", errs, c.writes[n:])
	}
}

func TestRestoreLevelEvenWhenProfileRestoreFails(t *testing.T) {
	h := newFakeHost(t)
	c := h.add(t, addrA, 0, "auto")
	s := h.sysfs()
	out := s.Apply([]string{addrA})
	c.failProfile = 1
	if errs := s.Restore([]Card{out[0].Card}); len(errs) != 1 {
		t.Fatalf("errors %v", errs)
	}
	if c.level != "auto" {
		t.Fatalf("level %s; manual left behind", c.level)
	}
}

// The guardian restores when its stdin reaches EOF, with the real writer.
func TestGuardMainRestoresOnEOF(t *testing.T) {
	h := newFakeHost(t)
	h.add(t, addrA, 5, "manual") // as Apply left it
	spec := `{"root":` + strconv.Quote(h.root) + `,"cards":[{"address":"` + addrA + `","prev_level":"auto","prev_profile":0,"prev_name":"BOOTUP_DEFAULT","compute":5,"wrote_manual":true}]}`
	r, w := io.Pipe()
	done := make(chan int)
	go func() { done <- GuardMain([]string{spec}, r, io.Discard) }()
	select {
	case <-done:
		t.Fatal("guardian returned before EOF")
	case <-time.After(50 * time.Millisecond):
	}
	_ = w.Close()
	if code := <-done; code != 0 {
		t.Fatalf("exit %d", code)
	}
	dir := filepath.Join(h.root, addrA)
	if b, _ := os.ReadFile(filepath.Join(dir, LevelFile)); string(b) != "auto" {
		t.Fatalf("level %q", b)
	}
	if b, _ := os.ReadFile(filepath.Join(dir, ProfileFile)); string(b) != "0" {
		t.Fatalf("profile %q", b)
	}
}

func TestHoldFallsBackToImmediateRestore(t *testing.T) {
	h := newFakeHost(t)
	c := h.add(t, addrA, 0, "auto")
	s := h.sysfs()
	out := s.Apply([]string{addrA})
	if _, err := s.Hold(filepath.Join(h.root, "no-such-binary"), []Card{out[0].Card}); err == nil || !strings.Contains(err.Error(), "put back") {
		t.Fatalf("err %v", err)
	}
	if c.level != "auto" || c.active != 0 {
		t.Fatalf("card %s/%d", c.level, c.active)
	}
}

func TestMain(m *testing.M) {
	if len(os.Args) == 3 && os.Args[1] == GuardCommand {
		os.Exit(GuardMain(os.Args[2:], os.Stdin, os.Stderr))
	}
	os.Exit(m.Run())
}
