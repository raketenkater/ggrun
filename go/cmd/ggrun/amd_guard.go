package main

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"time"

	"github.com/raketenkater/ggrun/pkg/boundexec"
	"github.com/raketenkater/ggrun/pkg/config"
	"github.com/raketenkater/ggrun/pkg/detect"
	"github.com/raketenkater/ggrun/pkg/server"
)

// The temperature stop of AMD cards. Compute cards with passive heatsinks
// overheat within a minute without airflow, so every launch that selects an
// AMD card by address (amd:<n>, pci:<address>) is
// watched: each card stops at its own critical junction and memory
// temperature (hwmon temp2_crit, temp3_crit), or lower where the config says
// so; with no junction stop configured, the junction stop is
// amdDefaultCritMarginC below critical. A selected card whose temperature or critical value cannot be read is
// refused. The same readings are checked before every backend start; while
// one runs, a watchdog process reads them (amd_watchdog_linux.go).

// amdWatchdogCommand is the hidden subcommand the watchdog runs as.
const amdWatchdogCommand = "__amd-watchdog"

// amdDefaultCritMarginC is the junction margin below critical when neither
// AMD_JUNCTION_STOP_C nor AMD_JUNCTION_CRIT_MARGIN_C is set.
const amdDefaultCritMarginC = 10

// Watchdog exit codes (the guard reads them).
const (
	wdExitServerGone = 0
	wdExitRefused    = 2
	wdExitTemp       = 6
	wdExitUnreadable = 8
	wdExitCap        = 9
)

// amdTripKinds name a stop's kind in the first line of the trip file. Only an
// unreadable sensor may end by itself (a driver reset looks like that), so only
// that stop may be lifted, by the serving loop's restart (amdGuard.lift).
var amdTripKinds = map[int]string{
	wdExitRefused:    "refused",
	wdExitTemp:       "temperature",
	wdExitUnreadable: "unreadable",
	wdExitCap:        "power cap",
}

const amdTripKindPrefix = "kind: "

func amdTripText(code int, why string) string {
	return amdTripKindPrefix + amdTripKinds[code] + "\n" + why + "\n"
}

// parseAMDTrip reads a trip file. code is 0 when the first line names no known
// kind (a half-written file, say); such a stop is never lifted.
func parseAMDTrip(data string) (code int, why string) {
	first, rest, _ := strings.Cut(data, "\n")
	for c, kind := range amdTripKinds {
		if first == amdTripKindPrefix+kind && strings.HasSuffix(rest, "\n") {
			return c, strings.TrimSpace(rest)
		}
	}
	return 0, strings.TrimSpace(data)
}

// amdLimits are the configured limits; zero is unset. They only lower a
// card's own critical values; with both junction limits unset the margin is
// amdDefaultCritMarginC.
type amdLimits struct {
	JunctionStopC       int  // AMD_JUNCTION_STOP_C
	JunctionCritMarginC int  // AMD_JUNCTION_CRIT_MARGIN_C: each card's temp2_crit minus this
	MarginZero          bool // AMD_JUNCTION_CRIT_MARGIN_C=0: no built-in margin
	MemStopC            int  // AMD_MEM_STOP_C
	MaxCapW             int  // AMD_POWER_CAP_W
}

// amdCard is one watched card with its stop values.
type amdCard struct {
	PCI          string
	Hwmon        string
	StopJ, CritJ int
	StopM, CritM int
	SetJ, SetM   int // the configured stops
	CapW         int // highest allowed power cap; 0: not watched
}

// amdUnreadableError names the card and the file that gave no usable value.
type amdUnreadableError struct {
	PCI, Path string
	Err       error
}

func (e *amdUnreadableError) Error() string {
	why := e.Err
	var pathErr *fs.PathError
	if errors.As(why, &pathErr) {
		why = pathErr.Err
	}
	return fmt.Sprintf("%s %s unreadable (%s: %v)", e.PCI, filepath.Base(e.Path), e.Path, why)
}

func (e *amdUnreadableError) Unwrap() error { return e.Err }

// sensorUnreadable tells a check that could not read a card from one that read
// a value it refuses.
func sensorUnreadable(err error) bool {
	var unreadable *amdUnreadableError
	return errors.As(err, &unreadable)
}

// amdDecides picks the error that counts: one that is no unreadable sensor is
// final, a hung read is not repeated, otherwise the first one.
func amdDecides(errs ...error) error {
	rank := func(err error) int {
		switch {
		case err == nil:
			return 0
		case !sensorUnreadable(err):
			return 3
		case errors.Is(err, errAMDNoAnswer):
			return 2
		}
		return 1
	}
	var decides error
	for _, err := range errs {
		if rank(err) > rank(decides) {
			decides = err
		}
	}
	return decides
}

const (
	// amdReadTimeout bounds one sensor read: a hung driver must end in a
	// stop, not in a watchdog that waits with it.
	amdReadTimeout = 3 * time.Second
	amdRetryAfter  = 100 * time.Millisecond
)

var errAMDNoAnswer = fmt.Errorf("no answer within %s", amdReadTimeout)

// amdAnswer runs one sysfs or device call and gives up on it after
// amdReadTimeout. The call itself cannot be ended; its goroutine stays.
func amdAnswer[T any](call func() (T, error)) (T, error) {
	type answer struct {
		v   T
		err error
	}
	ch := make(chan answer, 1)
	go func() { v, err := call(); ch <- answer{v, err} }()
	timeout := time.NewTimer(amdReadTimeout)
	defer timeout.Stop()
	select {
	case a := <-ch:
		return a.v, a.err
	case <-timeout.C:
		var none T
		return none, errAMDNoAnswer
	}
}

// amdPersist runs read and decides whether a failure is final. A card that is
// changing its power state is given amdReadTimeout, any other one a second
// read; a hung read is not repeated. asleep means the driver has the card
// suspended (powered down), where recent kernels refuse sensor reads: err is
// that refusal, and the card is not a fault. A hot reading is no failure and
// is never read again.
func amdPersist(root, pci string, read func() error) (asleep bool, err error) {
	final := func(err error) bool {
		var unreadable *amdUnreadableError
		return !errors.As(err, &unreadable) || errors.Is(err, errAMDNoAnswer)
	}
	deadline := time.Now().Add(amdReadTimeout)
	for retried := false; ; time.Sleep(amdRetryAfter) {
		if err = read(); final(err) {
			return false, err
		}
		status, _ := readSysfs(filepath.Join(root, "sys", "bus", "pci", "devices", pci, "power", "runtime_status"))
		switch status {
		case "suspended":
			// The status is newer than the failure, so read once more.
			if again := read(); final(again) {
				return false, again
			}
			return true, err
		case "suspending", "resuming":
			if time.Now().After(deadline) {
				return false, err
			}
		default:
			if retried {
				return false, err
			}
			retried = true
		}
	}
}

// amdWake resumes a suspended card by opening its render node. The card stays
// awake while the file is open.
func amdWake(root, pci string) (*os.File, error) {
	nodes, _ := filepath.Glob(filepath.Join(root, "sys", "bus", "pci", "devices", pci, "drm", "renderD*"))
	if len(nodes) == 0 {
		return nil, errors.New("it has no render node")
	}
	return amdAnswer(func() (*os.File, error) {
		return openRenderNode(filepath.Join(root, "dev", "dri", filepath.Base(nodes[0])))
	})
}

// openRenderNode is replaced in tests, where opening a file wakes no card.
var openRenderNode = func(path string) (*os.File, error) { return os.OpenFile(path, os.O_RDWR, 0) }

// value reads one hwmon file. A value at or below zero counts as unreadable.
func (c amdCard) value(name string) (int, error) {
	path := filepath.Join(c.Hwmon, name)
	v, err := readSysfsInt(path)
	if err == nil && v <= 0 {
		err = fmt.Errorf("it reads %d", v)
	}
	if err != nil {
		return 0, &amdUnreadableError{PCI: c.PCI, Path: path, Err: err}
	}
	return int(v), nil
}

// amdCardLimits finds the card's hwmon directory under root (the filesystem
// root of /sys) and derives its stop values: the card's critical values,
// lowered by the configured ones. With an error the card still carries the stop
// values that are known: a sensor whose critical value cannot be read has the
// configured limit, or none.
func amdCardLimits(root, pci string, l amdLimits) (amdCard, error) {
	c := amdCard{PCI: pci, SetJ: l.JunctionStopC, SetM: l.MemStopC, CapW: l.MaxCapW}
	dir := filepath.Join(root, "sys", "bus", "pci", "devices", pci, "hwmon")
	dirs, _ := filepath.Glob(filepath.Join(dir, "hwmon*"))
	if len(dirs) == 0 {
		return c, &amdUnreadableError{PCI: pci, Path: dir, Err: errors.New("no hwmon directory")}
	}
	c.Hwmon = dirs[0]
	for _, d := range dirs {
		if _, err := os.Stat(filepath.Join(d, "temp2_crit")); err == nil {
			c.Hwmon = d
			break
		}
	}
	critJ, errJ := c.value("temp2_crit")
	critM, errM := c.value("temp3_crit")
	c.CritJ, c.CritM = critJ/1000, critM/1000
	if l.JunctionStopC <= 0 && l.JunctionCritMarginC <= 0 && !l.MarginZero {
		l.JunctionCritMarginC = amdDefaultCritMarginC
	}
	c.StopJ, c.StopM = l.JunctionStopC, l.MemStopC
	if errJ == nil {
		c.StopJ = c.CritJ - l.JunctionCritMarginC
		if l.JunctionStopC > 0 {
			c.StopJ = min(c.StopJ, l.JunctionStopC)
		}
	}
	if errM == nil {
		c.StopM = c.CritM
		if l.MemStopC > 0 {
			c.StopM = min(c.StopM, l.MemStopC)
		}
	}
	if errJ == nil && c.StopJ <= 0 || errM == nil && c.StopM <= 0 {
		return c, fmt.Errorf("%s: no usable stop value: junction %d C (critical %d C, AMD_JUNCTION_CRIT_MARGIN_C %d), memory %d C (critical %d C)", pci, c.StopJ, c.CritJ, l.JunctionCritMarginC, c.StopM, c.CritM)
	}
	return c, amdDecides(errJ, errM)
}

// amdReading is one reading of one card.
type amdReading struct {
	Junction, Mem int // degrees C
	CapUW         int // microwatts, compared exactly; 0: not watched
}

// read returns the card's watched readings. Its error names a file that could
// not be read; the other values are still there. All are read at the same time:
// one that hangs costs one amdReadTimeout, and next to nothing once another
// value is over its limit.
func (c amdCard) read() (r amdReading, err error) {
	type answer struct {
		i, v int
		err  error
	}
	names := []string{"temp2_input", "temp3_input"}
	if c.CapW > 0 {
		names = append(names, "power1_cap")
	}
	answers := make(chan answer, len(names))
	for i, name := range names {
		go func() { v, err := c.value(name); answers <- answer{i, v, err} }()
	}
	errs := make([]error, len(names))
	var enough <-chan time.Time
	for range names {
		select {
		case a := <-answers:
			errs[a.i] = a.err
			switch a.i {
			case 0:
				r.Junction = a.v / 1000
			case 1:
				r.Mem = a.v / 1000
			case 2:
				r.CapUW = a.v
			}
		case <-enough:
			return r, amdDecides(errs...)
		}
		if _, code := c.verdict(r); code != 0 && enough == nil {
			enough = time.After(amdRetryAfter)
		}
	}
	return r, amdDecides(errs...)
}

// verdict is the stop reason and exit code for one reading, or "" and 0. A
// value that was not read, or has no known stop, is not judged.
func (c amdCard) verdict(r amdReading) (string, int) {
	switch {
	case c.StopJ > 0 && r.Junction >= c.StopJ:
		return fmt.Sprintf("%s junction %d C >= stop %d C", c.PCI, r.Junction, c.StopJ), wdExitTemp
	case c.StopM > 0 && r.Mem >= c.StopM:
		return fmt.Sprintf("%s memory %d C >= stop %d C", c.PCI, r.Mem, c.StopM), wdExitTemp
	case c.CapW > 0 && r.CapUW > c.CapW*1000000:
		return fmt.Sprintf("%s power cap %s W > %d W (AMD_POWER_CAP_W)", c.PCI, watts(r.CapUW), c.CapW), wdExitCap
	}
	return "", 0
}

// describe is the card's stop values for the log.
func (c amdCard) describe() string {
	critical := func(crit, set int) string {
		if crit > 0 && set > crit {
			return fmt.Sprintf("critical %d C; a stop is never higher, so the %d C that are set do not count", crit, set)
		}
		return fmt.Sprintf("critical %d C", crit)
	}
	s := fmt.Sprintf("%s: stop at junction %d C (%s), memory %d C (%s)", c.PCI, c.StopJ, critical(c.CritJ, c.SetJ), c.StopM, critical(c.CritM, c.SetM))
	if c.CapW > 0 {
		s += fmt.Sprintf(", power cap above %d W", c.CapW)
	}
	return s
}

func describeAMDCards(cards []amdCard) string {
	parts := make([]string, len(cards))
	for i, c := range cards {
		parts[i] = c.describe()
	}
	return strings.Join(parts, "; ")
}

// amdLook is one look at one card. A value over its limit (code) and one that
// cannot be read (err) can come together; then the limit decides, because only
// an unreadable sensor may end by itself.
type amdLook struct {
	card    amdCard
	reading amdReading
	asleep  bool
	why     string
	code    int
	err     error
}

// judge takes in what a read of the card gave. It returns nil, so amdPersist
// reads nothing again, once a value is over its limit.
func (k *amdLook) judge(err error) error {
	k.err = err
	if k.why, k.code = k.card.verdict(k.reading); k.code != 0 {
		return nil
	}
	return err
}

// amdLookAtCard derives the card's stop values and reads it, waking it first if
// it is suspended.
func amdLookAtCard(root, pci string, l amdLimits) (k amdLook) {
	read := func() error {
		var limitErr, readErr error
		k.card, limitErr = amdCardLimits(root, pci, l)
		k.reading = amdReading{}
		if k.card.Hwmon != "" {
			k.reading, readErr = k.card.read()
		}
		return k.judge(amdDecides(limitErr, readErr))
	}
	asleep, err := amdPersist(root, pci, read)
	if !asleep {
		return k
	}
	node, wakeErr := amdWake(root, pci)
	if wakeErr != nil {
		k.err = fmt.Errorf("%w; the card is suspended and could not be woken: %v", err, wakeErr)
		return k
	}
	defer node.Close()
	_, _ = amdPersist(root, pci, read)
	return k
}

// amdLookAtAll looks at n cards at the same time, so a hung one delays no other.
// over is the first found over a limit; unless all is set, the rest is then not
// waited for.
func amdLookAtAll(n int, all bool, look func(i int) amdLook) (looks []amdLook, over *amdLook) {
	type answer struct {
		i int
		k amdLook
	}
	answers := make(chan answer, n)
	for i := range n {
		go func() { answers <- answer{i, look(i)} }()
	}
	looks = make([]amdLook, n)
	for range n {
		a := <-answers
		looks[a.i] = a.k
		if a.k.code != 0 && over == nil {
			if over = &looks[a.i]; !all {
				break
			}
		}
	}
	return looks, over
}

// amdReadable is the cards of looks, or the error of one that cannot be watched.
func amdReadable(looks []amdLook) ([]amdCard, error) {
	cards, errs := make([]amdCard, len(looks)), make([]error, len(looks))
	for i, k := range looks {
		cards[i], errs[i] = k.card, k.err
	}
	if err := amdDecides(errs...); err != nil {
		return nil, err
	}
	return cards, nil
}

// amdReadCards derives every card's stop values and reads it. Its error means
// a card cannot be watched.
func amdReadCards(root string, pcis []string, l amdLimits) ([]amdCard, error) {
	looks, _ := amdLookAtAll(len(pcis), true, func(i int) amdLook { return amdLookAtCard(root, pcis[i], l) })
	return amdReadable(looks)
}

// amdCheckCards is the start check: every card readable and below every
// stop value.
func amdCheckCards(root string, pcis []string, l amdLimits) ([]amdCard, error) {
	looks, over := amdLookAtAll(len(pcis), false, func(i int) amdLook { return amdLookAtCard(root, pcis[i], l) })
	if over != nil {
		if over.code == wdExitCap {
			return nil, fmt.Errorf("%s; fix: echo %d | sudo tee %s", over.why, over.card.CapW*1000000, filepath.Join(over.card.Hwmon, "power1_cap"))
		}
		return nil, fmt.Errorf("%s; fix: let the card cool down and check its fans", over.why)
	}
	return amdReadable(looks)
}

// amdHostChecks are the refusals of a launch on AMD cards. Root is the
// filesystem root of /sys (tests use a fake tree).
type amdHostChecks struct {
	Root       string
	Limits     amdLimits
	FanService string // AMD_FAN_SERVICE; "" is unset
	FanActive  func(service string) (bool, error)
	BusyMiB    int
}

// amdBusyMiB is the VRAM use above which a selected card counts as used by
// something else (an idle card shows a few MiB).
const amdBusyMiB = 512

func amdHostChecksFromConfig(cfg *config.Config) amdHostChecks {
	c := amdHostChecks{
		Root: "/",
		FanActive: func(service string) (bool, error) {
			out, err := boundexec.Output(10*time.Second, "systemctl", "is-active", service)
			if strings.TrimSpace(string(out)) == "active" {
				return true, nil
			}
			if len(out) > 0 {
				return false, nil
			}
			return false, err
		},
		BusyMiB: amdBusyMiB,
	}
	if cfg != nil {
		c.Limits = amdLimits{JunctionStopC: cfg.AMDJunctionStopC, JunctionCritMarginC: cfg.AMDJunctionCritMarginC, MemStopC: cfg.AMDMemStopC, MaxCapW: cfg.AMDPowerCapW, MarginZero: cfg.AMDJunctionCritMarginZero}
		c.FanService = strings.TrimSpace(cfg.AMDFanService)
	}
	return c
}

// startCheck runs before the launch and before every backend start.
func (c amdHostChecks) startCheck(cards []string) error {
	if c.FanService != "" && c.FanActive != nil {
		if ok, err := c.FanActive(c.FanService); !ok {
			why := "inactive"
			if err != nil {
				why = err.Error()
			}
			return fmt.Errorf("the fan service %s (AMD_FAN_SERVICE) is %s; fix: sudo systemctl start %s (check: systemctl is-active %s)", c.FanService, why, c.FanService, c.FanService)
		}
	}
	_, err := amdCheckCards(c.Root, cards, c.Limits)
	return explainUnreadable(err)
}

// explainUnreadable adds the consequence and the checks to the refusal of a
// card that cannot be read; any other error passes unchanged.
func explainUnreadable(err error) error {
	var unreadable *amdUnreadableError
	if !errors.As(err, &unreadable) {
		return err
	}
	return fmt.Errorf("%w, so no temperature stop can protect the card; check that it is present (lspci -s %s), driven by amdgpu and not stuck suspended (power/runtime_status)", err, unreadable.PCI)
}

// busyCheck runs once, before the launch: no selected card is in use. Cards
// of a numeric selection may drive a display, so they skip it.
func (c amdHostChecks) busyCheck(w amdWatch) error {
	if !w.Selected {
		return nil
	}
	for _, pci := range w.Cards {
		path := filepath.Join(c.Root, "sys", "bus", "pci", "devices", pci, "mem_info_vram_used")
		used, err := readSysfsInt(path)
		if err != nil {
			return &amdUnreadableError{PCI: pci, Path: path, Err: err}
		}
		if mib := int(used >> 20); mib > c.BusyMiB {
			return fmt.Errorf("%s already has %d MiB in use by something else; fix: stop what uses the card or select another card; check with cat %s", pci, mib, path)
		}
	}
	return nil
}

// amdWatch is what the temperature stop covers in one launch.
type amdWatch struct {
	Cards    []string // PCI addresses of the watched cards
	Selected bool     // selected by address: an unreadable card refuses the launch
	Note     string   // why AMD cards of the launch run without a stop
}

func amdGPUName(name string) bool {
	name = strings.ToLower(name)
	return strings.Contains(name, "amd") || strings.Contains(name, "radeon")
}

// amdKVProbeRefusal refuses kv-probe on AMD GPUs: it starts the backend
// outside pkg/server, so no temperature stop would run, and it reads memory
// use from nvidia-smi, so it could not measure them anyway.
func amdKVProbeRefusal(caps *detect.Capabilities) error {
	for _, g := range caps.GPUs {
		if amdGPUName(g.Name) {
			return fmt.Errorf("kv-probe measures NVIDIA GPUs only (through nvidia-smi) and runs without the AMD temperature stop; GPU %d is %s", g.Index, g.Name)
		}
	}
	return nil
}

// amdStopExitCode is ggrun's exit status after the temperature stop ended its
// server. A service manager must not start it again by itself
// (RestartPreventExitStatus=4, examples/systemd/ggrun.service): the card would
// heat up again.
const amdStopExitCode = 4

// exitOnAMDStop ends ggrun when the temperature stop, not a crash, ended the
// server; otherwise it returns. p may be nil; idle are the plan's idleCards.
func exitOnAMDStop(p *server.Process, idle []string, stopCompanions func()) {
	why := amdStopReason()
	if why == "" {
		return
	}
	if p != nil {
		_ = p.Stop()
	}
	stopCompanions()
	fmt.Fprintf(os.Stderr, "[launch] the AMD temperature stop ended the server, this is not a crash: %s. Check cooling and the card, then launch again.%s\n", why, idleCardHint(why, idle))
	os.Exit(amdStopExitCode)
}

// watch finds the launch's AMD cards. A launch without one gets the zero
// value. Cards detection found by name (vulkaninfo, no PCI address) are
// watched when the launch uses all of them and the PCI inventory has as many
// amdgpu cards, so no index has to be matched to an address; those that
// cannot be read (an APU, a card without critical values) and every other
// such launch run as before, with a note. be is the launch's backend: a CPU
// launch counts too unless the devices are hidden from it, since a Vulkan
// build may still compute on a GPU it sees.
func (c amdHostChecks) watch(req *launchRequest, caps *detect.Capabilities, be *backendInfo) amdWatch {
	if cards := amdSelectedCards(req); len(cards) > 0 {
		return amdWatch{Cards: cards, Selected: true}
	}
	if req == nil || req.vendorSelection != nil || caps == nil {
		return amdWatch{}
	}
	if _, visible := gpuVisibilityEnv(req, backendDialect(be)); visible == "-1" {
		return amdWatch{}
	}
	indices, _ := parseGPUIndices(req.GPUsFlag)
	chosen := map[int]bool{}
	for _, i := range indices {
		chosen[i] = true
	}
	detected, used := 0, 0
	for _, g := range caps.GPUs {
		if g.PCIBusID != "" || !amdGPUName(g.Name) {
			continue
		}
		detected++
		if len(chosen) == 0 || chosen[g.Index] {
			used++
		}
	}
	if used == 0 {
		return amdWatch{}
	}
	const none = "no temperature stop runs for "
	if runtime.GOOS != "linux" {
		return amdWatch{Note: none + "this launch's AMD GPUs: it reads the Linux amdgpu sensors"}
	}
	var amdgpu []string
	displays, _ := detect.ReadPCIDisplays(c.Root)
	for _, d := range displays {
		if d.Vendor == "amd" && d.Driver == "amdgpu" {
			amdgpu = append(amdgpu, d.Address)
		}
	}
	if used != detected || detected != len(amdgpu) {
		return amdWatch{Note: none + "this launch's AMD GPUs: their PCI addresses are not known; select them with GGRUN_EXPERIMENTAL_AMD=1 and --gpus amd:<n> or pci:<address>"}
	}
	var w amdWatch
	var unread []string
	for _, pci := range amdgpu {
		if _, err := amdReadCards(c.Root, []string{pci}, c.Limits); err != nil {
			unread = append(unread, err.Error())
			continue
		}
		w.Cards = append(w.Cards, pci)
	}
	if len(unread) > 0 {
		w.Note = none + strings.Join(unread, "; ")
	}
	return w
}

// dryRun is what a launch would do about its AMD cards now. A card that
// cannot be watched is the launch's refusal; a refusal over the present state
// (a hot or busy card, stopped fans, a raised cap) is only reported, so a
// plan can be made while the cards are in use.
func (c amdHostChecks) dryRun(req *launchRequest, caps *detect.Capabilities, be *backendInfo) ([]string, error) {
	w := c.watch(req, caps, be)
	var lines []string
	if w.Note != "" {
		lines = append(lines, w.Note)
	}
	if len(w.Cards) == 0 {
		return lines, nil
	}
	cards, err := amdReadCards(c.Root, w.Cards, c.Limits)
	if err != nil {
		return lines, explainUnreadable(err)
	}
	lines = append(lines, "AMD temperature stop: a launch checks before every backend start and once a second, and stops its own server on a trip: "+describeAMDCards(cards))
	refusal := c.startCheck(w.Cards)
	if refusal == nil {
		refusal = c.busyCheck(w)
	}
	if refusal != nil {
		lines = append(lines, "a launch now would be refused: "+refusal.Error())
	}
	return lines, nil
}

// amdSelectedCards are the PCI addresses of the selection's AMD cards.
func amdSelectedCards(req *launchRequest) []string {
	if req == nil || req.vendorSelection == nil {
		return nil
	}
	var out []string
	for _, d := range req.vendorSelection.Devices {
		if d.Display.Vendor == "amd" {
			out = append(out, d.Display.Address)
		}
	}
	return out
}

// readSysfs is one sysfs file's trimmed text, or an error after
// amdReadTimeout.
func readSysfs(path string) (string, error) {
	data, err := amdAnswer(func() ([]byte, error) { return os.ReadFile(path) })
	return strings.TrimSpace(string(data)), err
}

func readSysfsInt(path string) (int64, error) {
	text, err := readSysfs(path)
	if err != nil {
		return 0, err
	}
	return strconv.ParseInt(text, 10, 64)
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
