package amdprofile

import (
	"bytes"
	"encoding/json"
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
	out := s.Apply([]string{addrA}, &recHolder{})
	if len(out) != 1 || !out[0].Set {
		t.Fatalf("outcome %+v", out)
	}
	if c.level != "manual" || c.active != 5 {
		t.Fatalf("card at %s/%d, want manual/COMPUTE", c.level, c.active)
	}
	want := Card{Address: addrA, PrevLevel: "auto", PrevProfile: 0, PrevName: "BOOTUP_DEFAULT", Compute: 5, WroteManual: true, PostLevel: "manual", PostProfile: 5}
	if out[0].Card != want {
		t.Fatalf("card %+v, want %+v", out[0].Card, want)
	}
	if errs := restoreErrs(s.Restore([]Card{out[0].Card})); len(errs) > 0 {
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
	out := s.Apply([]string{addrA}, &recHolder{})
	if !out[0].Set || out[0].Card.WroteManual || c.level != "auto" || c.active != 5 {
		t.Fatalf("outcome %+v, card %s/%d", out[0], c.level, c.active)
	}
	if errs := restoreErrs(s.Restore([]Card{out[0].Card})); len(errs) > 0 || c.active != 0 || c.level != "auto" {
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
	out := s.Apply([]string{addrA}, &recHolder{})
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
		out := h.sysfs().Apply([]string{addrA}, &recHolder{})
		if out[0].Set || out[0].NotWritable || !strings.Contains(out[0].Note, tc.note) {
			t.Fatalf("%s: outcome %+v", name, out[0])
		}
		if len(c.writes) != 0 {
			t.Fatalf("%s: wrote %v", name, c.writes)
		}
	}
	h := newFakeHost(t)
	if out := h.sysfs().Apply([]string{addrA}, &recHolder{}); out[0].Set || !strings.Contains(out[0].Note, "no power profile files") {
		t.Fatalf("missing files: %+v", out[0])
	}
}

func TestApplyFailedSecondWritePutsLevelBack(t *testing.T) {
	h := newFakeHost(t)
	c := h.add(t, addrA, 0, "auto")
	c.failProfile = 2 // the write at auto and the one at manual
	out := h.sysfs().Apply([]string{addrA}, &recHolder{})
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
	out := h.sysfs().Apply([]string{addrA}, &recHolder{})
	if out[0].Set || !strings.Contains(out[0].Note, "previous state put back") {
		t.Fatalf("outcome %+v", out[0])
	}
	if c.level != "auto" {
		t.Fatalf("level %s; manual left behind (writes %v)", c.level, c.writes)
	}
}

// The plain write (swsmu) is accepted but the marker does not move: the
// profile goes back and the level was never touched.
func TestApplyUnconfirmedPlainWritePutsProfileBack(t *testing.T) {
	h := newFakeHost(t)
	c := h.add(t, addrA, 0, "auto")
	c.powerplay, c.stuck = false, true
	out := h.sysfs().Apply([]string{addrA}, &recHolder{})
	if out[0].Set || c.level != "auto" || c.active != 0 || !strings.Contains(out[0].Note, "previous state put back") {
		t.Fatalf("outcome %+v card %s/%d writes %v", out[0], c.level, c.active, c.writes)
	}
	for _, w := range c.writes {
		if strings.HasPrefix(w, LevelFile) {
			t.Fatalf("level written: %v", c.writes)
		}
	}
}

func TestUndoHintNamesEveryChangedFile(t *testing.T) {
	c := Card{Address: addrA, PrevLevel: "auto", PrevProfile: 0}
	if h := UndoHint("/r", c); strings.Contains(h, LevelFile) {
		t.Fatalf("plain write: %s", h)
	}
	c.PostLevel = "manual" // the kernel moved the level
	if h := UndoHint("/r", c); !strings.Contains(h, "echo auto > /r/"+addrA+"/"+LevelFile) {
		t.Fatalf("moved level: %s", h)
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
	out := s.Apply([]string{addrA}, &recHolder{})
	if out[0].Set || !strings.Contains(out[0].Note, "guardian retries") {
		t.Fatalf("outcome %+v", out[0])
	}
}

func TestApplyTwoCardsIndependently(t *testing.T) {
	h := newFakeHost(t)
	a := h.add(t, addrA, 0, "auto")
	b := h.add(t, addrB, 5, "manual") // already COMPUTE
	s := h.sysfs()
	out := s.Apply([]string{addrA, addrB}, &recHolder{})
	if !out[0].Set || out[1].Set {
		t.Fatalf("outcomes %+v", out)
	}
	var held []Card
	for _, o := range out {
		if o.Set {
			held = append(held, o.Card)
		}
	}
	if errs := restoreErrs(s.Restore(held)); len(errs) > 0 {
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
	out := s.Apply([]string{addrA}, &recHolder{})
	if !out[0].Set {
		t.Fatal(out[0])
	}
	_ = c.write(ProfileFile, "1") // the user picks another profile meanwhile
	n := len(c.writes)
	if errs := restoreErrs(s.Restore([]Card{out[0].Card})); len(errs) > 0 || len(c.writes) != n {
		t.Fatalf("restore %v wrote %v", errs, c.writes[n:])
	}
}

func TestRestoreLevelEvenWhenProfileRestoreFails(t *testing.T) {
	h := newFakeHost(t)
	c := h.add(t, addrA, 0, "auto")
	s := h.sysfs()
	out := s.Apply([]string{addrA}, &recHolder{})
	c.failProfile = 1
	if errs := restoreErrs(s.Restore([]Card{out[0].Card})); len(errs) != 1 {
		t.Fatalf("errors %v", errs)
	}
	if c.level != "auto" {
		t.Fatalf("level %s; manual left behind", c.level)
	}
}

func restoreErrs(rs []RestoreResult) []error {
	var errs []error
	for _, r := range rs {
		if r.Err != nil {
			errs = append(errs, r.Err)
		}
	}
	return errs
}

// recHolder records the holder calls, and the card writes made before each.
type recHolder struct {
	card      *fakeCard
	ops       []string
	failIntnt bool
}

func (r *recHolder) note(op string) {
	n := 0
	if r.card != nil {
		n = len(r.card.writes)
	}
	r.ops = append(r.ops, op+"@"+strconv.Itoa(n))
}

func (r *recHolder) Lock(string) (func(), error) { r.note("lock"); return func() {}, nil }

func (r *recHolder) Intent(Card) error {
	r.note("intent")
	if r.failIntnt {
		return errors.New("guardian gone")
	}
	return nil
}
func (r *recHolder) Held(Card) error                 { r.note("held"); return nil }
func (r *recHolder) Drop(Card) error                 { r.note("drop"); return nil }
func (r *recHolder) Join(string) (JoinResult, error) { r.note("join"); return JoinResult{}, nil }

// F6: the holder hears of a change before the first write and of its
// result after the last; a refused intent writes nothing.
func TestApplyAnnouncesBeforeWriting(t *testing.T) {
	h := newFakeHost(t)
	c := h.add(t, addrA, 0, "auto")
	rec := &recHolder{card: c}
	out := h.sysfs().Apply([]string{addrA}, rec)
	if !out[0].Set || strings.Join(rec.ops, " ") != "lock@0 intent@0 held@3" {
		t.Fatalf("outcome %+v ops %v writes %v", out[0], rec.ops, c.writes)
	}
	// F7: the observed post-state is recorded.
	if out[0].Card.PostLevel != "manual" || out[0].Card.PostProfile != 5 {
		t.Fatalf("post state %+v", out[0].Card)
	}

	h = newFakeHost(t)
	c = h.add(t, addrA, 0, "auto")
	rec = &recHolder{card: c, failIntnt: true}
	out = h.sysfs().Apply([]string{addrA}, rec)
	if out[0].Set || len(c.writes) != 0 || !strings.Contains(out[0].Note, "did not take") {
		t.Fatalf("outcome %+v writes %v", out[0], c.writes)
	}

	h = newFakeHost(t)
	c = h.add(t, addrA, 0, "auto")
	c.failProfile = 2
	rec = &recHolder{card: c}
	_ = h.sysfs().Apply([]string{addrA}, rec)
	if got := strings.Join(rec.ops, " "); !strings.HasPrefix(got, "lock@0 intent@0 drop@") {
		t.Fatalf("ops %v", got)
	}
}

// F7: a kernel that moves the level along with the profile write.
func TestRestorePutsBackALevelTheKernelChanged(t *testing.T) {
	h := newFakeHost(t)
	c := h.add(t, addrA, 0, "auto")
	c.powerplay = false
	s := h.sysfs()
	inner := s.Write
	s.Write = func(path, value string) error {
		err := inner(path, value)
		if err == nil && filepath.Base(path) == ProfileFile && value == "5" {
			c.level = "manual"
			c.render()
		}
		return err
	}
	out := s.Apply([]string{addrA}, &recHolder{})
	if !out[0].Set || out[0].Card.WroteManual || out[0].Card.PostLevel != "manual" {
		t.Fatalf("outcome %+v", out[0])
	}
	if errs := restoreErrs(s.Restore([]Card{out[0].Card})); len(errs) > 0 || c.level != "auto" || c.active != 0 {
		t.Fatalf("restore %v, card %s/%d", errs, c.level, c.active)
	}
}

// A change only announced (the holder died during the writes) is put back
// from every state those writes can leave, and nothing else.
func TestRestoreFromAnnouncedChange(t *testing.T) {
	intent := Card{Address: addrA, PrevLevel: "auto", PrevProfile: 0, PrevName: "BOOTUP_DEFAULT", Compute: 5}
	for name, tc := range map[string]struct {
		active       int
		level        string
		wantActive   int
		wantLevel    string
		wantNote     bool
		wantNoWrites bool
	}{
		"never reached the card": {0, "auto", 0, "auto", false, true},
		"plain write done":       {5, "auto", 0, "auto", false, false},
		"manual written only":    {0, "manual", 0, "auto", false, false},
		"manual and compute":     {5, "manual", 0, "auto", false, false},
		"someone else's state":   {1, "high", 1, "high", true, true},
	} {
		h := newFakeHost(t)
		c := h.add(t, addrA, tc.active, tc.level)
		c.powerplay = tc.level == "manual" // auto + COMPUTE is a swsmu state
		rs := h.sysfs().Restore([]Card{intent})
		if rs[0].Err != nil || (rs[0].Note != "") != tc.wantNote || c.active != tc.wantActive || c.level != tc.wantLevel || (len(c.writes) == 0) != tc.wantNoWrites {
			t.Fatalf("%s: %+v card %s/%d writes %v", name, rs[0], c.level, c.active, c.writes)
		}
	}
}

func TestParseProfilesRejectsAmbiguousLists(t *testing.T) {
	for name, text := range map[string]string{
		"duplicate index": " 0 BOOTUP_DEFAULT*:\n 0        COMPUTE :\n",
		"duplicate name":  " 0 BOOTUP_DEFAULT*:\n 1 BOOTUP_DEFAULT :\n",
		"two markers":     " 0 BOOTUP_DEFAULT*:\n 5        COMPUTE*:\n",
		"two digits":      " 0 BOOTUP_DEFAULT*:\n 10       COMPUTE :\n",
	} {
		if ps := ParseProfiles(text); ps != nil {
			t.Fatalf("%s: parsed %+v", name, ps)
		}
	}
}

func TestPredictWritesNothing(t *testing.T) {
	h := newFakeHost(t)
	h.add(t, addrA, 0, "auto")
	h.add(t, addrB, 5, "manual")
	s := h.sysfs()
	s.Write = func(path, value string) error { t.Fatalf("Predict wrote %s=%s", path, value); return nil }
	out := s.Predict([]string{addrA, addrB, "../../etc"})
	if !out[0].Set || !out[0].Compute || out[1].Set || !out[1].Compute || out[2].Set || out[2].Compute {
		t.Fatalf("%+v", out)
	}
}

// The guardian restores at EOF what it was told, with the real writer, and
// removes the journal.
func TestGuardMainRestoresOnEOF(t *testing.T) {
	h := newFakeHost(t)
	h.add(t, addrA, 5, "manual") // as Apply left it
	dir := t.TempDir()
	journal := filepath.Join(dir, addrA+".json")
	if err := os.WriteFile(journal, []byte("{}"), 0o600); err != nil {
		t.Fatal(err)
	}
	card := Card{Address: addrA, PrevLevel: "auto", PrevProfile: 0, PrevName: "BOOTUP_DEFAULT", Compute: 5, WroteManual: true, PostLevel: "manual", PostProfile: 5}
	r, w := io.Pipe()
	var acks bytes.Buffer
	done := make(chan int)
	go func() { done <- GuardMain(h.root, []string{dir}, r, &acks) }()
	for _, op := range []string{"intent", "held"} {
		b, _ := json.Marshal(guardMessage{Op: op, Card: card})
		if _, err := w.Write(append(b, '\n')); err != nil {
			t.Fatal(err)
		}
	}
	select {
	case <-done:
		t.Fatal("guardian returned before EOF")
	case <-time.After(50 * time.Millisecond):
	}
	_ = w.Close()
	if code := <-done; code != 0 {
		t.Fatalf("exit %d", code)
	}
	if acks.String() != "RAA" {
		t.Fatalf("acks %q", acks.String())
	}
	cardDir := filepath.Join(h.root, addrA)
	if b, _ := os.ReadFile(filepath.Join(cardDir, LevelFile)); string(b) != "auto" {
		t.Fatalf("level %q", b)
	}
	if b, _ := os.ReadFile(filepath.Join(cardDir, ProfileFile)); string(b) != "0" {
		t.Fatalf("profile %q", b)
	}
	if _, err := os.Stat(journal); !os.IsNotExist(err) {
		t.Fatalf("journal kept: %v", err)
	}
}

// F7/F9: a card left as someone else changed it is reported to the next
// launch; a bad address or argument is refused.
func TestGuardMainReportsSkipsAndRefusesBadInput(t *testing.T) {
	h := newFakeHost(t)
	h.add(t, addrA, 1, "high") // changed since
	dir := t.TempDir()
	card := Card{Address: addrA, PrevLevel: "auto", PrevProfile: 0, PrevName: "BOOTUP_DEFAULT", Compute: 5, PostLevel: "auto", PostProfile: 5}
	b, _ := json.Marshal(guardMessage{Op: "held", Card: card})
	bad, _ := json.Marshal(guardMessage{Op: "held", Card: Card{Address: "../../etc"}})
	in := strings.NewReader(string(b) + "\n" + string(bad) + "\n")
	if code := GuardMain(h.root, []string{dir}, in, io.Discard); code != 1 {
		t.Fatalf("exit %d", code)
	}
	lines := ReadReport(dir)
	if len(lines) != 1 || !strings.Contains(lines[0], "changed since ggrun set it") {
		t.Fatalf("report %v", lines)
	}
	if again := ReadReport(dir); len(again) != 0 {
		t.Fatalf("report not cleared: %v", again)
	}
	if code := GuardMain(h.root, []string{"relative"}, strings.NewReader(""), io.Discard); code != 2 {
		t.Fatalf("relative journal dir accepted: %d", code)
	}
}

// F5: a journal whose launch and guardian are both gone is repaired.
func TestReconcileRepairsAnOrphanedCard(t *testing.T) {
	h := newFakeHost(t)
	c := h.add(t, addrA, 5, "manual")
	dir := t.TempDir()
	card := Card{Address: addrA, PrevLevel: "auto", PrevProfile: 0, PrevName: "BOOTUP_DEFAULT", Compute: 5, WroteManual: true, PostLevel: "manual", PostProfile: 5}
	b, _ := json.Marshal(journalEntry{Card: card, Holder: 0, Guardian: 0})
	if err := os.WriteFile(filepath.Join(dir, addrA+".json"), b, 0o600); err != nil {
		t.Fatal(err)
	}
	lines := Reconcile(h.sysfs(), dir)
	if len(lines) != 1 || !strings.Contains(lines[0], "put back BOOTUP_DEFAULT") || c.level != "auto" || c.active != 0 {
		t.Fatalf("lines %v card %s/%d", lines, c.level, c.active)
	}
	if _, err := os.Stat(filepath.Join(dir, addrA+".json")); !os.IsNotExist(err) {
		t.Fatal("journal kept")
	}
}

func TestStartGuardFailsWithoutChanging(t *testing.T) {
	h := newFakeHost(t)
	c := h.add(t, addrA, 0, "auto")
	if _, err := StartGuard(h.sysfs(), GuardOptions{Exe: filepath.Join(h.root, "no-such-binary"), JournalDir: t.TempDir()}); err == nil {
		t.Fatal("no error")
	}
	if _, err := StartGuard(h.sysfs(), GuardOptions{Exe: "/bin/true", JournalDir: "relative"}); err == nil {
		t.Fatal("relative journal accepted")
	}
	if len(c.writes) != 0 {
		t.Fatalf("wrote %v", c.writes)
	}
}

const testRootEnv = "AMDPROFILE_TEST_ROOT"

func TestMain(m *testing.M) {
	if len(os.Args) == 3 && os.Args[1] == GuardCommand {
		os.Exit(GuardMain(os.Getenv(testRootEnv), os.Args[2:], os.Stdin, os.Stdout))
	}
	if os.Getenv(testHolderEnv) != "" {
		os.Exit(holderMain())
	}
	if os.Getenv(testJoinerEnv) != "" {
		os.Exit(joinerMain())
	}
	os.Exit(m.Run())
}

type goneHolder struct{ recHolder }

func (g *goneHolder) Held(Card) error { return ErrGuardianGone }

// R5-3b: the guardian exits between intent and held: the card goes back at
// once and is not reported as held.
func TestApplyPutsBackWhenTheGuardianIsGone(t *testing.T) {
	h := newFakeHost(t)
	c := h.add(t, addrA, 0, "auto")
	out := h.sysfs().Apply([]string{addrA}, &goneHolder{})
	if out[0].Set || out[0].Compute || c.level != "auto" || c.active != 0 || !strings.Contains(out[0].Note, "exited during the change") {
		t.Fatalf("outcome %+v card %s/%d", out[0], c.level, c.active)
	}
}

func TestRunningReadsOnly(t *testing.T) {
	h := newFakeHost(t)
	h.add(t, addrA, 5, "manual")
	h.add(t, addrB, 0, "auto")
	s := h.sysfs()
	s.Write = func(string, string) error { t.Fatal("wrote"); return nil }
	r := s.Running([]string{addrA, addrB, "0000:ff:00.0"})
	if !r[addrA] || r[addrB] || len(r) != 1 {
		t.Fatalf("%v", r)
	}
}

func writeJournal(t *testing.T, dir string, j journalEntry) string {
	t.Helper()
	b, _ := json.Marshal(j)
	p := filepath.Join(dir, j.Card.Address+".json")
	if err := os.WriteFile(p, b, 0o600); err != nil {
		t.Fatal(err)
	}
	return p
}

// A journal of an earlier boot is dropped without touching the card; a
// reused PID (start time differs) does not keep a dead launch's journal; a
// journal of a card that is gone is dropped.
func TestReconcileBootPIDReuseAndVanishedCard(t *testing.T) {
	card := Card{Address: addrA, PrevLevel: "auto", PrevProfile: 0, PrevName: "BOOTUP_DEFAULT", Compute: 5, WroteManual: true, PostLevel: "manual", PostProfile: 5}

	h := newFakeHost(t)
	c := h.add(t, addrA, 5, "manual")
	dir := t.TempDir()
	p := writeJournal(t, dir, journalEntry{Card: card, BootID: "another-boot"})
	if lines := Reconcile(h.sysfs(), dir); len(lines) != 0 || len(c.writes) != 0 {
		t.Fatalf("earlier boot: %v writes %v", lines, c.writes)
	}
	if _, err := os.Stat(p); bootID() != "" && !os.IsNotExist(err) {
		t.Fatal("journal of an earlier boot kept")
	}

	// This process is alive, but recorded with another start time: a reused PID.
	h = newFakeHost(t)
	c = h.add(t, addrA, 5, "manual")
	dir = t.TempDir()
	writeJournal(t, dir, journalEntry{Card: card, Holder: os.Getpid(), HolderStart: processStart(os.Getpid()) + 1, BootID: bootID()})
	if lines := Reconcile(h.sysfs(), dir); processStart(os.Getpid()) != 0 && (len(lines) != 1 || c.level != "auto") {
		t.Fatalf("reused PID kept the journal: %v card %s", lines, c.level)
	}
	// The same process with its real start time is alive: left alone.
	h = newFakeHost(t)
	c = h.add(t, addrA, 5, "manual")
	dir = t.TempDir()
	writeJournal(t, dir, journalEntry{Card: card, Holder: os.Getpid(), HolderStart: processStart(os.Getpid()), BootID: bootID()})
	if lines := Reconcile(h.sysfs(), dir); len(lines) != 0 || len(c.writes) != 0 {
		t.Fatalf("live holder reconciled: %v", lines)
	}

	// The card is gone.
	h = newFakeHost(t)
	dir = t.TempDir()
	p = writeJournal(t, dir, journalEntry{Card: card, BootID: bootID()})
	if lines := Reconcile(h.sysfs(), dir); len(lines) != 1 || !strings.Contains(lines[0], "card is gone") {
		t.Fatalf("vanished card: %v", lines)
	}
	if _, err := os.Stat(p); !os.IsNotExist(err) {
		t.Fatal("journal of a vanished card kept")
	}
}
