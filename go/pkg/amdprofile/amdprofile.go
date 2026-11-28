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
// they are and never restored.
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

// ParseProfiles reads the profile list. An unrecognised layout yields none.
func ParseProfiles(text string) []Profile {
	var out []Profile
	var lines []string
	sc := bufio.NewScanner(strings.NewReader(text))
	for sc.Scan() {
		lines = append(lines, sc.Text())
	}
	for _, line := range lines {
		m := profileLine.FindStringSubmatch(line)
		if m == nil {
			continue
		}
		n, err := strconv.Atoi(m[1])
		if err != nil {
			continue
		}
		out = append(out, Profile{Index: n, Name: m[2], Active: m[3] == "*"})
	}
	if len(out) > 0 {
		return out
	}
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
		return out
	}
	return nil
}

// Card is what ggrun changed on one card, and so what a restore writes back.
type Card struct {
	Address     string `json:"address"`
	PrevLevel   string `json:"prev_level"`
	PrevProfile int    `json:"prev_profile"`
	PrevName    string `json:"prev_name"`
	Compute     int    `json:"compute"`
	WroteManual bool   `json:"wrote_manual"`
}

// Outcome is the result for one requested card.
type Outcome struct {
	Address     string
	Set         bool // Card is held and must be restored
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
// creates a file.
func writeAttr(path, value string) error {
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_TRUNC, 0)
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
	f, err := os.OpenFile(path, os.O_WRONLY, 0)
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

// Apply sets COMPUTE on each address it may change. It never changes a card
// it cannot fully restore: a failed profile write puts back the level it
// wrote.
func (s Sysfs) Apply(addresses []string) []Outcome {
	out := make([]Outcome, 0, len(addresses))
	for _, a := range addresses {
		out = append(out, s.apply(a))
	}
	return out
}

func (s Sysfs) apply(address string) Outcome {
	o := Outcome{Address: address}
	st, err := s.read(address)
	if err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			o.Note = "the driver exposes no power profile files; left as is"
		} else {
			o.Note = fmt.Sprintf("power profile unreadable (%v); left as is", err)
		}
		return o
	}
	cp, ok := st.find(compute)
	if !ok {
		o.Note = "the card lists no COMPUTE power profile; left as is"
		return o
	}
	cur, ok := st.active()
	switch {
	case !ok:
		o.Note = "the active power profile is not marked; left as is"
		return o
	case cur.Name == compute:
		o.Note = "COMPUTE is already active; left as is, and not restored by ggrun"
		return o
	case cur.Name == custom:
		o.Note = "a CUSTOM power profile is active; left as is"
		return o
	case st.level != "auto":
		o.Note = fmt.Sprintf("performance level is %q, an explicit setting; left as is", st.level)
		return o
	}
	levelPath := filepath.Join(s.dir(address), LevelFile)
	profilePath := filepath.Join(s.dir(address), ProfileFile)
	for _, p := range []string{levelPath, profilePath} {
		if err := writable(p); err != nil {
			o.NotWritable = true
			o.Note = fmt.Sprintf("%s is not writable (%v)", filepath.Base(p), err)
			return o
		}
	}
	card := Card{Address: address, PrevLevel: st.level, PrevProfile: cur.Index, PrevName: cur.Name, Compute: cp.Index}
	idx := strconv.Itoa(cp.Index)
	if err := s.write(profilePath, idx); err != nil {
		// powerplay: a profile is accepted only at level manual.
		if err := s.write(levelPath, "manual"); err != nil {
			o.Note = fmt.Sprintf("setting level manual failed (%v); left as is", err)
			return o
		}
		card.WroteManual = true
		if err := s.write(profilePath, idx); err != nil {
			o.Note = fmt.Sprintf("writing the COMPUTE profile failed (%v)", err)
			if rerr := s.write(levelPath, st.level); rerr != nil {
				o.Note += fmt.Sprintf("; putting back level %s also failed (%v): the card stays at level manual until reset", st.level, rerr)
			} else {
				o.Note += fmt.Sprintf("; level %s put back", st.level)
			}
			return o
		}
	}
	if now, err := s.read(address); err == nil {
		if a, ok := now.active(); !ok || a.Name != compute {
			o.Note = "the card did not report COMPUTE active after the write"
			if errs := s.putBack(card); len(errs) > 0 {
				o.Note += fmt.Sprintf("; putting back the previous state failed: %v", errors.Join(errs...))
			} else {
				o.Note += "; previous state put back"
			}
			return o
		}
	}
	o.Set, o.Card = true, card
	return o
}

// Restore writes back what Apply changed: the previous profile first (it may
// need level manual), then the previous level. A card that no longer shows
// what ggrun set was changed by someone else and is left as is.
func (s Sysfs) Restore(cards []Card) []error {
	var errs []error
	for _, c := range cards {
		st, err := s.read(c.Address)
		if err != nil {
			errs = append(errs, fmt.Errorf("%s: %w", c.Address, err))
			continue
		}
		wantLevel := c.PrevLevel
		if c.WroteManual {
			wantLevel = "manual"
		}
		if a, ok := st.active(); !ok || a.Index != c.Compute || st.level != wantLevel {
			continue
		}
		errs = append(errs, s.putBack(c)...)
	}
	return errs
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
