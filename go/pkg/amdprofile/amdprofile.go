// Package amdprofile selects the amdgpu COMPUTE power profile for the AMD
// cards a Vulkan backend runs on, and restores the previous state afterwards.
//
// Under ROCm the kernel switches a card to COMPUTE for the life of a compute
// process; under Vulkan nothing does, and a bursty load (a mixture-of-experts
// model with CPU experts) then runs near the idle clock in the default
// profile. The profile is set through two sysfs files of the card's PCI
// device folder:
//
//   - power_dpm_force_performance_level: auto, manual, high, low, profile_*;
//   - pp_power_profile_mode: a list of profiles, one line per profile
//     ("  5        COMPUTE :"), the active one marked with '*'. The column
//     layout differs between ASIC families; only the index, the name and the
//     marker are read.
//
// The kernel's powerplay path (Vega and older) accepts a profile write only at
// level manual; the swsmu path (Navi and newer) accepts it at any level. A
// write is therefore tried at the current level first, and manual is set only
// when that is refused.
//
// Only a card at level auto with a predefined, non-COMPUTE profile is changed:
// any other level, an active COMPUTE (the user's, another process's, or the
// kernel's own while a ROCm process runs) and a CUSTOM profile are left as
// they are and never restored. The one exception is COMPUTE another ggrun
// launch set and still holds (its journal says so): a launch joins it as one
// more holder, and the card is restored when the last holder ends.
//
// Every change is announced to a Holder (the restore guardian and its
// journal, guard.go) before the first write, and its observed result after
// the last, so whatever ends the process, the previous state is known to
// something that outlives it.
package amdprofile

import (
	"bufio"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
)

const (
	LevelFile   = "power_dpm_force_performance_level"
	ProfileFile = "pp_power_profile_mode"
	compute     = "COMPUTE"
	custom      = "CUSTOM"
)

// pciAddress is the canonical sysfs name of a PCI function.
var pciAddress = regexp.MustCompile(`^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$`)

// ValidAddress reports whether a is a canonical PCI address (lower-case hex,
// "0000:0c:00.0"): nothing else is ever joined to the sysfs root.
func ValidAddress(a string) bool { return pciAddress.MatchString(a) }

// Profile is one line of pp_power_profile_mode.
type Profile struct {
	Index  int
	Name   string
	Active bool
}

// profileLine matches one profile per line: "  5        COMPUTE :" and
// " 0 BOOTUP_DEFAULT*:" (vega10, vega20, navi10, sienna_cichlid, smu_v13_0_0,
// smu_v14_0_2), smu7's "  1 3D_FULL_SCREEN *:", and the colon-less
// " 5        COMPUTE" of renoir, vangogh and arcturus. Per-clock sub-lines
// ("   0(  GFXCLK) ...") and title lines do not match.
var profileLine = regexp.MustCompile(`^\s*(\d+)\s+([A-Z0-9_]*[A-Z][A-Z0-9_]*)\s*(\*?)\s*(?::|$)`)

// profileCell is one entry of smu_v13_0_7's single header row:
// "0 BOOTUP_DEFAULT* 1 3D_FULL_SCREEN  2 POWER_SAVING ...".
var profileCell = regexp.MustCompile(`(?:^|\s)(\d+) ([A-Z0-9_]*[A-Z][A-Z0-9_]*)(\*?)`)

// ParseProfiles reads the profile list. An unrecognised layout, a duplicate
// index or name, more than one marker, or an index the kernel's one-digit
// parser cannot take yields none.
func ParseProfiles(text string) []Profile {
	var lines []string
	sc := bufio.NewScanner(strings.NewReader(text))
	for sc.Scan() {
		lines = append(lines, sc.Text())
	}
	var out []Profile
	for _, line := range lines {
		m := profileLine.FindStringSubmatch(line)
		if m == nil {
			continue
		}
		if n, err := strconv.Atoi(m[1]); err == nil {
			out = append(out, Profile{Index: n, Name: m[2], Active: m[3] == "*"})
		}
	}
	if len(out) == 0 {
		for _, line := range lines {
			cells := profileCell.FindAllStringSubmatch(line, -1)
			if len(cells) < 2 {
				continue
			}
			for _, m := range cells {
				if n, err := strconv.Atoi(m[1]); err == nil {
					out = append(out, Profile{Index: n, Name: m[2], Active: m[3] == "*"})
				}
			}
			break
		}
	}
	return saneProfiles(out)
}

func saneProfiles(ps []Profile) []Profile {
	index, name, active := map[int]bool{}, map[string]bool{}, 0
	for _, p := range ps {
		if p.Index < 0 || p.Index > 9 || index[p.Index] || name[p.Name] {
			return nil
		}
		index[p.Index], name[p.Name] = true, true
		if p.Active {
			active++
		}
	}
	if active > 1 {
		return nil
	}
	return ps
}

// Card is what ggrun changes on one card: the state before, and once the
// writes are done, the state it observed after them. A restore writes the
// previous state back only while the card still shows that observed state.
type Card struct {
	Address     string `json:"address"`
	PrevLevel   string `json:"prev_level"`
	PrevProfile int    `json:"prev_profile"`
	PrevName    string `json:"prev_name"`
	Compute     int    `json:"compute"`
	WroteManual bool   `json:"wrote_manual"`
	// PostLevel is "" while the change is only announced (the writes may be
	// under way when the holder dies).
	PostLevel   string `json:"post_level,omitempty"`
	PostProfile int    `json:"post_profile"`
}

// Holder learns of every change: Intent before the first write to a card,
// Held with the observed result, Drop when the card was put back at once. An
// error from Intent stops the change before any write. Lock excludes other
// ggrun processes from the card between the first read and the last report.
// Join, under the lock, makes this launch one more holder of a change another
// ggrun launch made and holds: the card is restored when the last holder
// ends.
type Holder interface {
	Lock(address string) (unlock func(), err error)
	Intent(Card) error
	Held(Card) error
	Drop(Card) error
	Join(address string) (JoinResult, error)
}

// JoinResult is what Join did. Joined: Card is the other launch's change,
// now held by this launch too. Note (not joined): the record's holders were
// all gone and the card was repaired; the caller decides again.
type JoinResult struct {
	Card   Card
	Joined bool
	Note   string
}

// ErrGuardianGone is Held's error when the guardian has exited: nobody holds
// the card, so it is put back at once.
var ErrGuardianGone = errors.New("the restore guardian has exited")

// Outcome is the result for one requested card.
type Outcome struct {
	Address     string
	Set         bool // ggrun set COMPUTE; Card is held and will be restored
	Joined      bool // another ggrun launch set COMPUTE; this launch holds Card with it
	Compute     bool // the card runs COMPUTE (Set, Joined, or someone else's COMPUTE)
	Card        Card
	NotWritable bool
	Note        string
}

// Sysfs is a PCI device root ("/sys/bus/pci/devices" on Linux) and the write
// used on it. There is no default root, so a test cannot reach a real card by
// leaving it out.
type Sysfs struct {
	Root  string
	Write func(path, value string) error // nil: writeAttr
}

func (s Sysfs) write(path, value string) error {
	if s.Write != nil {
		return s.Write(path, value)
	}
	return writeAttr(path, value)
}

// writeAttr writes a sysfs attribute the way a shell redirect does; it never
// creates a file and never follows a symlink in the last component.
func writeAttr(path, value string) error {
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_TRUNC|oNoFollow, 0)
	if err != nil {
		return err
	}
	_, werr := f.WriteString(value)
	cerr := f.Close()
	if werr != nil {
		return werr
	}
	return cerr
}

// writable opens the file for writing without writing anything.
func writable(path string) error {
	f, err := os.OpenFile(path, os.O_WRONLY|oNoFollow, 0)
	if err != nil {
		return err
	}
	return f.Close()
}

type state struct {
	level    string
	profiles []Profile
}

func (st state) active() (Profile, bool) {
	for _, p := range st.profiles {
		if p.Active {
			return p, true
		}
	}
	return Profile{}, false
}

func (st state) find(name string) (Profile, bool) {
	for _, p := range st.profiles {
		if p.Name == name {
			return p, true
		}
	}
	return Profile{}, false
}

func (s Sysfs) dir(address string) string { return filepath.Join(s.Root, address) }

func (s Sysfs) read(address string) (state, error) {
	if !ValidAddress(address) {
		return state{}, fmt.Errorf("%q is not a PCI address", address)
	}
	dir := s.dir(address)
	level, err := os.ReadFile(filepath.Join(dir, LevelFile))
	if err != nil {
		return state{}, err
	}
	profiles, err := os.ReadFile(filepath.Join(dir, ProfileFile))
	if err != nil {
		return state{}, err
	}
	return state{level: strings.TrimSpace(string(level)), profiles: ParseProfiles(string(profiles))}, nil
}

// Predict is Apply without writing: what each card would run. It reads only.
func (s Sysfs) Predict(addresses []string) []Outcome {
	out := make([]Outcome, 0, len(addresses))
	for _, a := range addresses {
		o, _, change := s.decide(a)
		if change {
			o.Set, o.Compute = true, true
		}
		out = append(out, o)
	}
	return out
}

// Apply sets COMPUTE on each address it may change, announcing each change
// to h first. It never changes a card it cannot put back: a failed profile
// write puts back the level it wrote, an unconfirmed write the whole state.
func (s Sysfs) Apply(addresses []string, h Holder) []Outcome {
	out := make([]Outcome, 0, len(addresses))
	for _, a := range addresses {
		out = append(out, s.apply(a, h))
	}
	return out
}

// decide reads one card and returns the change to make, or the reason to
// leave it.
func (s Sysfs) decide(address string) (Outcome, Card, bool) {
	o := Outcome{Address: address}
	st, err := s.read(address)
	if err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			o.Note = "the driver exposes no power profile files; left as is"
		} else {
			o.Note = fmt.Sprintf("power profile unreadable (%v); left as is", err)
		}
		return o, Card{}, false
	}
	cp, ok := st.find(compute)
	if !ok {
		o.Note = "the card lists no COMPUTE power profile (or a list ggrun cannot read); left as is"
		return o, Card{}, false
	}
	cur, ok := st.active()
	switch {
	case !ok:
		o.Note = "the active power profile is not marked; left as is"
		return o, Card{}, false
	case cur.Name == compute:
		o.Compute = true
		o.Note = "COMPUTE is already active; left as is, and not restored by ggrun"
		return o, Card{}, false
	case cur.Name == custom:
		o.Note = "a CUSTOM power profile is active; left as is"
		return o, Card{}, false
	case st.level != "auto":
		o.Note = fmt.Sprintf("performance level is %q, an explicit setting; left as is", st.level)
		return o, Card{}, false
	}
	for _, f := range []string{LevelFile, ProfileFile} {
		if err := writable(filepath.Join(s.dir(address), f)); err != nil {
			o.NotWritable = true
			o.Note = fmt.Sprintf("%s is not writable (%v)", f, err)
			return o, Card{}, false
		}
	}
	return o, Card{Address: address, PrevLevel: st.level, PrevProfile: cur.Index, PrevName: cur.Name, Compute: cp.Index}, true
}

func (s Sysfs) apply(address string, h Holder) Outcome {
	unlock, err := h.Lock(address)
	if err != nil {
		return Outcome{Address: address, Note: fmt.Sprintf("the card's lock failed (%v); left as is", err)}
	}
	defer unlock()
	o, card, change := s.decide(address)
	if !change && o.Compute {
		r, err := h.Join(address)
		switch {
		case err != nil:
			o.Note += fmt.Sprintf("; it was set by another ggrun launch, but holding it with that launch failed (%v)", err)
			return o
		case r.Joined:
			o.Joined, o.Card = true, r.Card
			o.Note = "COMPUTE was set by another ggrun launch; held with it, and restored when the last ggrun launch holding it stops"
			return o
		case r.Note != "":
			// The record's holders were gone: the card was repaired; decide again.
			o, card, change = s.decide(address)
			if o.Note == "" {
				o.Note = r.Note
			} else {
				o.Note += "; " + r.Note
			}
		}
	}
	if !change {
		return o
	}
	if err := h.Intent(card); err != nil {
		o.Note = fmt.Sprintf("the restore guardian did not take the change (%v); left as is", err)
		return o
	}
	drop := func(note string) Outcome {
		o.Note = note
		if err := h.Drop(card); err != nil {
			o.Note += fmt.Sprintf("; the restore guardian keeps its record (%v) and checks the card when ggrun stops", err)
		}
		return o
	}
	levelPath := filepath.Join(s.dir(address), LevelFile)
	profilePath := filepath.Join(s.dir(address), ProfileFile)
	idx := strconv.Itoa(card.Compute)
	if err := s.write(profilePath, idx); err != nil {
		// powerplay: a profile is accepted only at level manual.
		if err := s.write(levelPath, "manual"); err != nil {
			return drop(fmt.Sprintf("setting level manual failed (%v); left as is", err))
		}
		card.WroteManual = true
		if err := s.write(profilePath, idx); err != nil {
			note := fmt.Sprintf("writing the COMPUTE profile failed (%v)", err)
			if rerr := s.write(levelPath, card.PrevLevel); rerr != nil {
				// Keep the guardian's record: it retries when ggrun stops.
				o.Note = note + fmt.Sprintf("; putting back level %s also failed (%v); the restore guardian retries when ggrun stops", card.PrevLevel, rerr)
				return o
			}
			return drop(note + fmt.Sprintf("; level %s put back", card.PrevLevel))
		}
	}
	now, err := s.read(address)
	a, ok := now.active()
	if err != nil || !ok || a.Name != compute {
		note := "the card did not report COMPUTE active after the write"
		if err != nil {
			note = fmt.Sprintf("the card could not be read after the write (%v)", err)
		}
		if errs := s.putBack(card); len(errs) > 0 {
			o.Note = note + fmt.Sprintf("; putting back the previous state failed (%v); the restore guardian retries when ggrun stops", errors.Join(errs...))
			return o
		}
		return drop(note + "; previous state put back")
	}
	card.PostLevel, card.PostProfile = now.level, a.Index
	if err := h.Held(card); errors.Is(err, ErrGuardianGone) {
		if errs := s.putBack(card); len(errs) > 0 {
			// The record stays: the next launch retries.
			o.Note = fmt.Sprintf("the restore guardian exited during the change; putting back the previous state failed (%v); undo by hand: %s", errors.Join(errs...), UndoHint(s.Root, card))
		} else {
			o.Note = "the restore guardian exited during the change; previous state put back"
			_ = h.Drop(card) // the record and journal go: nothing is held
		}
		return o
	} else if err != nil {
		// The guardian holds the intent; its restore accepts this state too.
		o.Note = fmt.Sprintf("the restore guardian did not confirm the result (%v); it restores from the announced change", err)
	}
	o.Set, o.Compute, o.Card = true, true, card
	return o
}

// Running reports which of the addresses run COMPUTE now. It reads only; an
// unreadable card counts as not running it.
func (s Sysfs) Running(addresses []string) map[string]bool {
	out := map[string]bool{}
	for _, a := range addresses {
		if st, err := s.read(a); err == nil {
			if p, ok := st.active(); ok && p.Name == compute {
				out[a] = true
			}
		}
	}
	return out
}

// RestoreResult is what a restore did to one card.
type RestoreResult struct {
	Address string
	Note    string // set when the card was left as is
	Err     error
}

// Restore writes back what Apply changed: the previous profile first (it may
// need level manual), then the previous level. A card that no longer shows
// what ggrun set was changed by someone else and is left as is, with a note.
// A card whose change was only announced is put back from any state the
// interrupted writes can leave.
func (s Sysfs) Restore(cards []Card) []RestoreResult {
	out := make([]RestoreResult, 0, len(cards))
	for _, c := range cards {
		r := RestoreResult{Address: c.Address}
		st, err := s.read(c.Address)
		if err != nil {
			r.Err = err
			out = append(out, r)
			continue
		}
		a, ok := st.active()
		switch {
		case !ok:
			r.Note = "the active profile is not marked; left as is"
		case c.PostLevel != "":
			if a.Index != c.PostProfile || st.level != c.PostLevel {
				r.Note = fmt.Sprintf("changed since ggrun set it (now %s at level %s); left as is", a.Name, st.level)
				break
			}
			// A level the kernel changed along with the profile goes back too.
			c.WroteManual = c.WroteManual || c.PostLevel != c.PrevLevel
			r.Err = errors.Join(s.putBack(c)...)
		case st.level == c.PrevLevel && a.Index == c.PrevProfile:
			// The announced change never reached the card.
		case st.level == c.PrevLevel && a.Index == c.Compute:
			c.WroteManual = false
			r.Err = errors.Join(s.putBack(c)...)
		case st.level == "manual" && (a.Index == c.Compute || a.Index == c.PrevProfile):
			c.WroteManual = true
			r.Err = errors.Join(s.putBack(c)...)
		default:
			r.Note = fmt.Sprintf("not in a state ggrun's change can leave (%s at level %s); left as is", a.Name, st.level)
		}
		out = append(out, r)
	}
	return out
}

// putBack writes the previous profile, then the previous level when ggrun
// wrote manual, without checking the current state.
func (s Sysfs) putBack(c Card) []error {
	var errs []error
	dir := s.dir(c.Address)
	if err := s.write(filepath.Join(dir, ProfileFile), strconv.Itoa(c.PrevProfile)); err != nil {
		errs = append(errs, fmt.Errorf("%s: restoring profile %s: %w", c.Address, c.PrevName, err))
	}
	if c.WroteManual {
		if err := s.write(filepath.Join(dir, LevelFile), c.PrevLevel); err != nil {
			errs = append(errs, fmt.Errorf("%s: restoring level %s: %w", c.Address, c.PrevLevel, err))
		}
	}
	return errs
}

// UndoHint is the line a user can run as root to undo a change by hand.
func UndoHint(root string, c Card) string {
	dir := filepath.Join(root, c.Address)
	hint := fmt.Sprintf("echo %d > %s", c.PrevProfile, filepath.Join(dir, ProfileFile))
	if c.WroteManual || (c.PostLevel != "" && c.PostLevel != c.PrevLevel) {
		hint += fmt.Sprintf("; echo %s > %s", c.PrevLevel, filepath.Join(dir, LevelFile))
	}
	return hint
}
