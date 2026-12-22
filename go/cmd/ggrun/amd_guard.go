package main

import (
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/raketenkater/ggrun/pkg/config"
)

// Thermal and power limits of the mixed-vendor mode's watchdog
// (mixed_watchdog_linux.go). Every limit comes from a config key and is off
// at zero; with all of them off no watchdog runs and no backend start is
// hooked. The same readings refuse a start while a card is at or above a stop
// (mixedHostChecks.run, before the launch and before every backend start).

// mixedWatchdogCommand is the hidden subcommand the watchdog runs as.
const mixedWatchdogCommand = "__mixed-watchdog"

// Watchdog exit codes (the guard reads them).
const (
	wdExitServerGone = 0
	wdExitRefused    = 2
	wdExitTemp       = 6
	wdExitUnreadable = 8
	wdExitCap        = 9
)

// mixedThermalLimits are the configured stops; zero is off.
type mixedThermalLimits struct {
	JunctionStopC       int // MIXED_JUNCTION_STOP_C
	JunctionCritMarginC int // MIXED_JUNCTION_CRIT_MARGIN_C: each card's temp2_crit minus this
	MemStopC            int // MIXED_MEM_STOP_C
	MaxCapW             int // MIXED_POWER_CAP_W
}

func mixedThermalLimitsFromConfig(cfg *config.Config) mixedThermalLimits {
	if cfg == nil {
		return mixedThermalLimits{}
	}
	return mixedThermalLimits{JunctionStopC: cfg.MixedJunctionStopC, JunctionCritMarginC: cfg.MixedJunctionCritMarginC,
		MemStopC: cfg.MixedMemStopC, MaxCapW: cfg.MixedPowerCapW}
}

func (l mixedThermalLimits) junction() bool { return l.JunctionStopC > 0 || l.JunctionCritMarginC > 0 }
func (l mixedThermalLimits) temps() bool    { return l.junction() || l.MemStopC > 0 }

// on reports whether the watchdog has anything to watch.
func (l mixedThermalLimits) on() bool { return l.temps() || l.MaxCapW > 0 }

// mixedCard is one watched card with its stop values (0: not watched).
type mixedCard struct {
	PCI   string
	Hwmon string
	StopJ int
	StopM int
	CapW  int
}

// sensors are the hwmon files this card's limits read.
func (c mixedCard) sensors() []string {
	var out []string
	if c.StopJ > 0 {
		out = append(out, "temp2_input")
	}
	if c.StopM > 0 {
		out = append(out, "temp3_input")
	}
	if c.CapW > 0 {
		out = append(out, "power1_cap")
	}
	return out
}

func btoi(b bool) int {
	if b {
		return 1
	}
	return 0
}

func readMilli(path string) (int, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return 0, err
	}
	return strconv.Atoi(strings.TrimSpace(string(data)))
}

// mixedCardLimits finds the card's hwmon directory under root (the
// filesystem root of /sys) and derives its stop values. A junction margin
// needs the card's critical junction temperature; without it the card is
// refused rather than watched without a stop.
func mixedCardLimits(root, pci string, l mixedThermalLimits) (mixedCard, error) {
	c := mixedCard{PCI: pci, StopJ: l.JunctionStopC, StopM: l.MemStopC, CapW: l.MaxCapW}
	need := mixedCard{StopJ: btoi(l.junction()), StopM: l.MemStopC, CapW: l.MaxCapW}.sensors()
	dirs, _ := filepath.Glob(filepath.Join(root, "sys", "bus", "pci", "devices", pci, "hwmon", "hwmon*"))
	for _, d := range dirs {
		all := true
		for _, f := range need {
			if _, err := os.Stat(filepath.Join(d, f)); err != nil {
				all = false
				break
			}
		}
		if all {
			c.Hwmon = d
			break
		}
	}
	if c.Hwmon == "" {
		return c, fmt.Errorf("%s: no hwmon directory with %s", pci, strings.Join(need, ", "))
	}
	if l.JunctionCritMarginC > 0 {
		crit, err := readMilli(filepath.Join(c.Hwmon, "temp2_crit"))
		if err != nil || crit <= 0 {
			return c, fmt.Errorf("%s: critical junction temperature (temp2_crit) unreadable, so MIXED_JUNCTION_CRIT_MARGIN_C gives no stop value", pci)
		}
		if v := crit/1000 - l.JunctionCritMarginC; c.StopJ <= 0 || v < c.StopJ {
			c.StopJ = v
		}
	}
	return c, nil
}

// mixedReading is one reading of one card.
type mixedReading struct {
	Junction, Mem int // degrees C
	CapUW         int // microwatts, compared exactly
}

// read returns the card's watched readings, or an error naming the
// unreadable file. A value at or below zero counts as unreadable.
func (c mixedCard) read() (mixedReading, error) {
	var r mixedReading
	for _, f := range c.sensors() {
		v, err := readMilli(filepath.Join(c.Hwmon, f))
		if err != nil || v <= 0 {
			return r, fmt.Errorf("%s %s unreadable", c.PCI, f)
		}
		switch f {
		case "temp2_input":
			r.Junction = v / 1000
		case "temp3_input":
			r.Mem = v / 1000
		case "power1_cap":
			r.CapUW = v
		}
	}
	return r, nil
}

// verdict is the stop reason and exit code for one reading, or "" and 0.
func (c mixedCard) verdict(r mixedReading) (string, int) {
	switch {
	case c.StopJ > 0 && r.Junction >= c.StopJ:
		return fmt.Sprintf("%s junction %d C >= stop %d C", c.PCI, r.Junction, c.StopJ), wdExitTemp
	case c.StopM > 0 && r.Mem >= c.StopM:
		return fmt.Sprintf("%s memory %d C >= stop %d C", c.PCI, r.Mem, c.StopM), wdExitTemp
	case c.CapW > 0 && r.CapUW > c.CapW*1000000:
		return fmt.Sprintf("%s power cap %s W > %d W", c.PCI, watts(r.CapUW), c.CapW), wdExitCap
	}
	return "", 0
}

// describe is the card's stop values for the log.
func (c mixedCard) describe() string {
	var parts []string
	if c.StopJ > 0 {
		parts = append(parts, fmt.Sprintf("junction %d C", c.StopJ))
	}
	if c.StopM > 0 {
		parts = append(parts, fmt.Sprintf("memory %d C", c.StopM))
	}
	if c.CapW > 0 {
		parts = append(parts, fmt.Sprintf("cap above %d W", c.CapW))
	}
	return c.PCI + ": stop at " + strings.Join(parts, ", ")
}

// mixedCheckCards is the start check: every card readable and below every
// stop value.
func mixedCheckCards(root string, pcis []string, l mixedThermalLimits) ([]mixedCard, error) {
	cards := make([]mixedCard, 0, len(pcis))
	for _, pci := range pcis {
		c, err := mixedCardLimits(root, pci, l)
		if err != nil {
			return nil, err
		}
		r, err := c.read()
		if err != nil {
			return nil, err
		}
		if why, _ := c.verdict(r); why != "" {
			return nil, fmt.Errorf("%s", why)
		}
		cards = append(cards, c)
	}
	return cards, nil
}

// mixedWatchdogPlanNote is the dry run's line on what the watchdog would do.
func mixedWatchdogPlanNote(cards []string, l mixedThermalLimits) string {
	if len(cards) == 0 {
		return "watchdog: no AMD card selected, nothing to watch"
	}
	if !l.on() {
		return "watchdog off: no MIXED_JUNCTION_STOP_C, MIXED_JUNCTION_CRIT_MARGIN_C, MIXED_MEM_STOP_C or MIXED_POWER_CAP_W is set"
	}
	var parts []string
	for _, kv := range []struct {
		name string
		v    int
	}{{"junction stop %d C", l.JunctionStopC}, {"junction stop each card's critical value - %d C", l.JunctionCritMarginC}, {"memory stop %d C", l.MemStopC}, {"power cap above %d W", l.MaxCapW}} {
		if kv.v > 0 {
			parts = append(parts, fmt.Sprintf(kv.name, kv.v))
		}
	}
	return fmt.Sprintf("watchdog: a launch watches %s once a second (%s) and stops only its own server on a trip", strings.Join(cards, ", "), strings.Join(parts, ", "))
}

func readSysfsInt(path string) (int64, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return 0, err
	}
	return strconv.ParseInt(strings.TrimSpace(string(data)), 10, 64)
}

// readAMDPowerCap reads power1_cap (microwatts) from the card's hwmon
// directory.
func readAMDPowerCap(dir string) (string, int, error) {
	dirs, _ := filepath.Glob(filepath.Join(dir, "hwmon", "hwmon*"))
	for _, d := range dirs {
		v, err := readSysfsInt(filepath.Join(d, "power1_cap"))
		if err == nil && v > 0 {
			return d, int(v), nil
		}
	}
	return "", 0, fmt.Errorf("no hwmon power1_cap")
}

// watts prints a power value in microwatts.
func watts(uw int) string {
	if uw%1000000 == 0 {
		return strconv.Itoa(uw / 1000000)
	}
	return strconv.FormatFloat(float64(uw)/1e6, 'f', 1, 64)
}

// procStartTime is field 22 of /proc/<pid>/stat, or "" when the process is
// gone or a zombie. It tells the server from a later process with its PID.
func procStartTime(pid int) string {
	data, err := os.ReadFile(filepath.Join("/proc", strconv.Itoa(pid), "stat"))
	if err != nil {
		return ""
	}
	s := string(data)
	end := strings.LastIndexByte(s, ')')
	if end < 0 {
		return ""
	}
	f := strings.Fields(s[end+1:])
	// f[0] is the state (field 3); field 22 is f[19].
	if len(f) < 20 || f[0] == "Z" {
		return ""
	}
	return f[19]
}
