package main

import (
	"errors"
	"fmt"
	"os"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/raketenkater/ggrun/pkg/config"
	"github.com/raketenkater/ggrun/pkg/detect"
	"github.com/raketenkater/ggrun/pkg/placement"
	"github.com/raketenkater/ggrun/pkg/server"
)

const (
	// maxServingRestarts bounds the restarts of a dead or hung backend in any
	// hour: one that keeps failing needs a person, not a loop. A runtime
	// out-of-memory re-plan has its own budget.
	maxServingRestarts   = 3
	servingRestartWindow = time.Hour
	// servingReleaseWait bounds the wait for the old backend's memory: a large
	// host-memory image returns slowly.
	servingReleaseWait = 5 * time.Minute
	// exitNoRestart is ggrun's exit status when starting again would be wrong: a
	// card is gone or has no room for the same server, an unkillable backend may
	// still hold the cards, the launch's safety check refuses a start, or the
	// restarts are used up (a new ggrun would begin with a fresh budget). A service
	// manager can keep it down (RestartPreventExitStatus).
	exitNoRestart = 4
)

var servingRestartDelays = [maxServingRestarts]time.Duration{0, 30 * time.Second, 5 * time.Minute}

// restartBudget is the rolling restart budget of one ggrun session. config can
// set another number than maxServingRestarts.
type restartBudget struct {
	at     []time.Time
	config *config.Config
}

// most is how many restarts one hour may hold.
func (b *restartBudget) most() int {
	if n, set := b.config.Number("RESTARTS_PER_HOUR"); set {
		return n
	}
	return maxServingRestarts
}

// take spends one restart: its number within the last hour and the delay before
// it. ok is false when the hour's budget is used up.
func (b *restartBudget) take(now time.Time) (number int, delay time.Duration, ok bool) {
	for len(b.at) > 0 && now.Sub(b.at[0]) >= servingRestartWindow {
		b.at = b.at[1:]
	}
	if len(b.at) >= b.most() {
		return len(b.at), 0, false
	}
	delay = servingRestartDelays[min(len(b.at), maxServingRestarts-1)]
	b.at = append(b.at, now)
	return len(b.at), delay, true
}

// backendStoppedOnPurpose reports an exit status that means someone stopped the
// backend: a clean exit, SIGINT, SIGTERM, or Ctrl+C on Windows.
func backendStoppedOnPurpose(code int) bool {
	const windowsControlC = 0xC000013A
	return code == 0 || code == 128+2 || code == 128+15 || uint32(code) == windowsControlC
}

func describeExit(code int) string {
	if code > 128 && code < 128+65 {
		return fmt.Sprintf("signal %d", code-128)
	}
	return fmt.Sprintf("exit status %d", code)
}

// awaitExitCode is p's exit status, waiting briefly for the process to be
// reaped after it was seen dead.
func awaitExitCode(p *server.Process) (int, bool) {
	for i := 0; ; i++ {
		if code, ok := p.ExitCode(); ok || i >= 50 {
			return code, ok
		}
		time.Sleep(100 * time.Millisecond)
	}
}

// errServingStopped ends a recovery because the user or the launch asked ggrun
// to stop.
var errServingStopped = errors.New("stop requested")

// The errors below, and server.StartRefused, are the states in which no backend
// may start: none goes away by trying again.
type cardLostError struct{ card servingCard }

func (e *cardLostError) Error() string {
	return fmt.Sprintf("%s is gone from the PCI bus. ggrun stops the server and does not restart it on fewer cards. Check the card and the kernel log (dmesg), and launch again once it is back", e.card)
}

type backendAliveError struct{ detail string }

func (e *backendAliveError) Error() string {
	return fmt.Sprintf("the old backend process could not be ended (%s). It may still hold GPU memory, so ggrun does not start a second one; restarting the machine clears it", e.detail)
}

type cardFullError struct{ detail string }

func (e *cardFullError) Error() string { return e.detail }

type restartsUsedUpError struct {
	cause string
	most  int
}

func (e *restartsUsedUpError) Error() string {
	if e.most == 0 {
		return e.cause + ". ggrun does not start it again (RESTARTS_PER_HOUR=0)"
	}
	return fmt.Sprintf("%s. ggrun already restarted the backend %d times within an hour and gives up", e.cause, e.most)
}

func startRefused(err error) error {
	return fmt.Errorf("the server is down and is not restarted: %w", &server.StartRefused{Err: err})
}

// startRefusal is why the launch's own safety check (a temperature watchdog that
// stopped the backend, for example) allows no further start, or nil.
func startRefusal() error {
	if server.PreStartCheck == nil {
		return nil
	}
	if err := server.PreStartCheck(); err != nil {
		return startRefused(err)
	}
	return nil
}

// restartCheck is the safety check for a restart with the same command: a stop
// for an unreadable sensor does not refuse it, the readings now decide.
func restartCheck() error {
	if amdSensorStop() != "" {
		return amdSensorsBack()
	}
	if server.PreStartCheck == nil {
		return nil
	}
	return server.PreStartCheck()
}

// restartRefusal is startRefusal for a restart with the same command. A sensor
// that cannot be read now is no refusal, because a driver reset looks like that:
// the release waits for it. sensorStop says that this ended the last backend.
func restartRefusal() (sensorStop string, err error) {
	if why := amdSensorStop(); why != "" {
		sensorStop = "the AMD temperature stop ended the server: " + why
	}
	if err := restartCheck(); err != nil && !sensorUnreadable(err) {
		return "", startRefused(err)
	}
	return sensorStop, nil
}

// startBlocked is why no backend may start now: a card is gone, or refusal says
// so. The card comes first, because a watchdog that lost its sensors only knows
// that it stopped the backend. A card away for a moment is waited for.
func startBlocked(cards *cardWatch, waitForCards, refusal func() error) error {
	if cards.lost(); cards.away() {
		if err := waitForCards(); err != nil {
			return err
		}
	}
	return refusal()
}

func recoveryExitStatus(err error) int {
	var lost *cardLostError
	var alive *backendAliveError
	var refused *server.StartRefused
	var usedUp *restartsUsedUpError
	var full *cardFullError
	if errors.As(err, &lost) || errors.As(err, &alive) || errors.As(err, &refused) || errors.As(err, &usedUp) || errors.As(err, &full) {
		return exitNoRestart
	}
	return 1
}

// backendRecovery brings a dead backend back with the argv it ran.
type backendRecovery struct {
	budget *restartBudget
	// release waits until the old backend and its memory are gone.
	release func(stop <-chan struct{}) error
	start   func() error
	say     func(string)
}

// run restarts until a backend is ready, the budget is used up, or stop closes.
func (r *backendRecovery) run(stop <-chan struct{}, cause string) error {
	// A load can take longer than the budget's window, so the attempts of one
	// outage are counted as well.
	for attempt := 1; ; attempt++ {
		if stopRequested(stop) {
			return errServingStopped
		}
		// Also after a failed attempt: the check may have ended that load.
		sensorStop, err := restartRefusal()
		if err != nil {
			return err
		}
		if sensorStop != "" {
			cause = sensorStop
		}
		number, delay, ok := r.budget.take(time.Now())
		most := r.budget.most()
		if !ok || attempt > most {
			return &restartsUsedUpError{cause, most}
		}
		when := ""
		if delay > 0 {
			when = " in " + delay.String()
		}
		r.say(fmt.Sprintf("%s. Restarting it%s with the same command (restart %d of at most %d an hour); a request that was running has failed and can be sent again", cause, when, number, most))
		// Before the delay, so a lost card is named at once; after it, because the
		// cards may have changed meanwhile.
		if err := r.release(stop); err != nil {
			return err
		}
		if delay > 0 {
			select {
			case <-stop:
				return errServingStopped
			case <-time.After(delay):
			}
			if err := r.release(stop); err != nil {
				return err
			}
		}
		// The release found every sensor readable; the start checks them again and
		// gets a new watchdog.
		if err := amdLiftSensorStop(); err != nil {
			return startRefused(err)
		}
		err = r.start()
		if stopRequested(stop) {
			return errServingStopped // the caller stops whatever start left
		}
		if err == nil {
			return nil
		}
		var failure *server.StartupFailure
		if !errors.As(err, &failure) && !sensorUnreadable(err) && amdSensorStop() == "" {
			return fmt.Errorf("the backend could not be started again: %w", err)
		}
		cause = fmt.Sprintf("the restarted backend did not come up (%v)", err)
	}
}

func stopRequested(stop <-chan struct{}) bool {
	select {
	case <-stop:
		return true
	default:
		return false
	}
}

// servingCards are the GPUs the plan uses, with their use before the start.
func servingCards(strategy *placement.Strategy, runtimeCaps *detect.Capabilities, visibleToPhysical map[int]int, baseline *detect.Capabilities) []servingCard {
	if strategy == nil || runtimeCaps == nil || strategy.Type == placement.CPUOnly {
		return nil
	}
	used := map[int]int{}
	if baseline != nil {
		for _, g := range baseline.GPUs {
			used[g.Index] = g.VRAMUsedMB
		}
	}
	var cards []servingCard
	for i, g := range runtimeCaps.GPUs {
		// A card the plan leaves out may belong to another program.
		if usesCardSubset(strategy) && !slices.Contains(strategy.Devices, i) {
			continue
		}
		if strategy.OTString == "" && len(strategy.TensorSplit) == len(runtimeCaps.GPUs) && strategy.TensorSplit[i] == 0 {
			continue
		}
		index := physicalGPUIndex(g.Index, visibleToPhysical)
		address, _ := detect.CanonicalPCIAddress(g.PCIBusID)
		cards = append(cards, servingCard{Name: g.Name, Address: address, Index: index, AMD: isAMDCard(g), BaselineMB: used[index],
			TotalMB: g.VRAMTotalMB + g.VRAMHeldBackMB - g.VRAMReservedMB})
		_, cards[len(cards)-1].MemoryFile = cardMemoryFileMB("/", address)
	}
	return cards
}

// idleCards are the addresses of the selected cards that a card-subset plan does
// not use.
func idleCards(strategy *placement.Strategy, runtimeCaps *detect.Capabilities) []string {
	if !usesCardSubset(strategy) || runtimeCaps == nil {
		return nil
	}
	var idle []string
	for i, g := range runtimeCaps.GPUs {
		if address, ok := detect.CanonicalPCIAddress(g.PCIBusID); ok && !slices.Contains(strategy.Devices, i) {
			idle = append(idle, address)
		}
	}
	return idle
}

// idleCardHint is the way out when why, a temperature stop, names an idle card:
// the stop watches every selected card.
func idleCardHint(why string, idle []string) string {
	for _, address := range idle {
		if strings.Contains(why, address) {
			return " " + address + " is selected but not used by this plan; leave it out with --gpus."
		}
	}
	return ""
}

// servingCardWatch watches the plan's cards and every card the temperature stop
// watches, except the idle ones: one that leaves the bus is lost, not only
// unreadable.
func servingCardWatch(root string, cards []servingCard, idle []string, lostAfter time.Duration) *cardWatch {
	cards = slices.Clone(cards)
	for _, pci := range amdWatchedCards() {
		if !slices.Contains(idle, pci) && !slices.ContainsFunc(cards, func(c servingCard) bool { return c.Address == pci }) {
			cards = append(cards, servingCard{Name: "AMD", Address: pci})
		}
	}
	return newCardWatch(root, cards, lostAfter)
}

// servingCardUsedMB is the card's used memory now.
func servingCardUsedMB(c servingCard) (int, bool) {
	if c.MemoryFile {
		return cardMemoryFileMB("/", c.Address)
	}
	if c.AMD {
		return 0, false
	}
	return placement.ReadVRAMUsed(c.Index)
}

// measureHeld records what a backend that serves holds on each card. The use
// before the launch is taken from the first launch, so after a re-plan the
// growth of another program counts as held: that can only ask for too much.
func measureHeld(cards []servingCard, usedMB func(servingCard) (int, bool)) []servingCard {
	for i, c := range cards {
		if used, ok := usedMB(c); ok {
			cards[i].HeldMB, cards[i].Measured = max(0, used-c.BaselineMB), true
		}
	}
	return cards
}

// gpuUsedMB is a card's used memory: amdgpu's own file by PCI address, because
// nvidia-smi knows no AMD card and may answer for another card at that index.
func gpuUsedMB(gpu detect.GPU) int {
	if mb, ok := cardMemoryFileMB("/", gpu.PCIBusID); ok {
		return mb
	}
	if isAMDCard(gpu) {
		return 0
	}
	return placement.QueryVRAMUsed(gpu.Index)
}

// startServingAgain loads the argv that was serving. The start is bounded like a
// first one: it fails when the load stops making progress.
func startServingAgain(req *launchRequest, cfg *config.Config, model *placement.ModelProfile, be *backendInfo, caps *detect.Capabilities, serverArgs []string) (*server.Process, error) {
	limit := loadLimit{Window: startLoadWindow(model)}
	if total := configHealthTimeout(cfg); total > 0 {
		limit = loadLimit{Total: total}
	}
	p, err := startLaunchProcess(req, cfg, model, be, caps, serverArgs, limit)
	if err != nil {
		if p != nil && !errors.Is(err, server.ErrStartCanceled) {
			if stopErr := p.Stop(); stopErr != nil {
				return p, &backendAliveError{detail: stopErr.Error()}
			}
		}
		return p, err
	}
	// After a card dropped out and came back, the backend may number the cards
	// differently.
	if err := postLoadDeviceCheck(req, p); err != nil {
		_ = p.Stop()
		return p, err
	}
	return p, nil
}

// restoreMemoryLimits gives a restarted backend the scope limits its
// predecessor ended with, which were sized from a measured footprint.
func restoreMemoryLimits(p *server.Process, highMB, maxMB int) {
	if maxMB <= 0 {
		return
	}
	err := p.SetMemoryMaxMB(maxMB)
	if err == nil && highMB > 0 {
		err = p.SetMemoryHighMB(highMB)
	}
	if err != nil {
		fmt.Fprintf(os.Stderr, "[launch] the restarted server keeps its start memory limit: %v\n", err)
	}
}

// launchHostMemoryBack is hostMemoryBack for this launch's plan.
func launchHostMemoryBack(req *launchRequest, caps, baseline *detect.Capabilities, strategy *placement.Strategy) func() bool {
	if caps == nil || baseline == nil {
		return nil
	}
	credited := cacheHoldAvailableMB(currentAvailableRAMMB, req.cacheHold, caps.RAM.TotalMB)
	return hostMemoryBack(baseline.RAM.FreeMB, currentAvailableRAMMB, func() bool {
		now := *caps
		now.RAM.FreeMB = credited()
		return validateHostMemoryContainment(req, &now, strategy) == nil
	}, defaultHostMemorySettle.flatFor)
}

// releaseWait holds a restart until nothing of the old backend is left.
type releaseWait struct {
	cards  []servingCard
	watch  *cardWatch
	usedMB func(servingCard) (mb int, ok bool)
	// gone reports that the old process no longer exists.
	gone func() bool
	// startCheck is restartCheck; nil means nothing refuses. An unreadable sensor
	// is waited for, any other refusal ends the wait.
	startCheck func() error
	// hostReady reports that the host memory is back; nil means it is.
	hostReady func() bool
	// flatFor is how long a card's reading must have stopped falling before the
	// free memory counts.
	flatFor     time.Duration
	poll, limit time.Duration
	say         func(string)
}

func (w releaseWait) run(stop <-chan struct{}) error {
	start := time.Now()
	told := false
	readings := map[int]*steadyFree{}
	for {
		if stopRequested(stop) {
			return errServingStopped
		}
		if card := w.watch.lost(); card != nil {
			return &cardLostError{*card}
		}
		alive, holder, pause := !w.gone(), "", w.poll
		var held, unreadable error // set while a card's memory or sensor is what the restart waits for
		switch {
		case alive:
			holder = "the old backend process is still ending"
		case w.watch.away():
			holder = "a card does not answer on the PCI bus"
		default:
			if w.startCheck != nil {
				if unreadable = w.startCheck(); unreadable != nil {
					if !sensorUnreadable(unreadable) {
						return startRefused(unreadable)
					}
					holder = unreadable.Error()
					if errors.Is(unreadable, errAMDNoAnswer) {
						pause = 30 * w.poll // every hung read leaves a thread behind
					}
					break
				}
			}
			for _, c := range w.cards {
				if readings[c.Index] == nil {
					readings[c.Index] = &steadyFree{}
				}
				// Every card is read every time, so their readings settle together.
				if err := w.cardReady(c, readings[c.Index]); err != nil && held == nil {
					held, holder = err, err.Error()
				}
			}
			if holder == "" && w.hostReady != nil && !w.hostReady() {
				holder = "host memory is still returning, or the launch no longer fits into what is free"
			}
		}
		if holder == "" {
			return nil
		}
		waited := time.Since(start)
		if waited >= w.limit {
			if alive {
				return &backendAliveError{fmt.Sprintf("still there %s after it was killed", w.limit)}
			}
			if unreadable != nil {
				return startRefused(fmt.Errorf("%w; still so after %s", unreadable, w.limit))
			}
			if held != nil {
				return &cardFullError{fmt.Sprintf("%v after %s, so ggrun does not load the model again", held, w.limit)}
			}
			return fmt.Errorf("the old backend's memory did not come back within %s (%s), so ggrun does not load the model again", w.limit, holder)
		}
		if !told && waited >= 10*w.poll {
			told = true
			w.say("waiting before the restart: " + holder)
		}
		select {
		case <-stop:
		case <-time.After(pause):
		}
	}
}

// cardReady is nil when the same server fits on c again: the card is back at its
// use before the launch, or its reading is steady and leaves what the server held
// there. Another program may have grown on the card meanwhile.
func (w releaseWait) cardReady(c servingCard, reading *steadyFree) error {
	used, ok := w.usedMB(c)
	if !ok {
		if !c.Measured && !c.MemoryFile {
			return nil // this card's use could never be read on this machine
		}
		return fmt.Errorf("the memory use of %s cannot be read", c)
	}
	if used <= c.BaselineMB+failedLaunchGPUReleaseToleranceMB {
		return nil
	}
	if !c.Measured || c.TotalMB <= 0 {
		return fmt.Errorf("%s still holds %d MiB, %d MiB before the launch", c, used, c.BaselineMB)
	}
	free, need := c.TotalMB-used, c.HeldMB+failedLaunchGPUReleaseToleranceMB
	steady := reading.flat(free, failedLaunchGPUReleaseToleranceMB, w.flatFor)
	if free < need {
		return fmt.Errorf("%s has %d MiB free and the same server needs %d MiB there; another program or memory that was not released holds the rest", c, free, need)
	}
	if !steady {
		return fmt.Errorf("the memory of %s is still settling", c)
	}
	return nil
}

// steadyFree tells when a free-memory reading has stopped rising.
type steadyFree struct {
	best  int
	since time.Time
}

// flat takes the next reading and reports whether none in the last flatFor rose
// by more than margin above the best one before it.
func (s *steadyFree) flat(free, margin int, flatFor time.Duration) bool {
	if s.since.IsZero() || free > s.best+margin {
		s.best, s.since = free, time.Now()
		return false
	}
	return time.Since(s.since) >= flatFor
}

// hostMemoryBack reports whether host memory has returned. Other programs may
// have taken some of it while the server ran, so once the reading stops rising
// it is enough that the plan still fits into what is free now.
func hostMemoryBack(baselineMB int, available func() int, fits func() bool, flatFor time.Duration) func() bool {
	reading := &steadyFree{}
	return func() bool {
		now := available()
		if now <= 0 || now >= baselineMB-failedLaunchRAMReleaseToleranceMB {
			return true
		}
		return reading.flat(now, 256, flatFor) && fits()
	}
}

// backendFamily is the backend's processes by pid and start time. The launched
// pid can be a wrapper that ends before the backend behind it does.
type backendFamily map[int]string

func familyOf(p *server.Process) backendFamily {
	family := backendFamily{}
	for pid := range processTreePIDs(serverProcessPID(p)) {
		if start := procStartTime(pid); start != "" {
			family[pid] = start
		}
	}
	return family
}

func (f backendFamily) gone() bool {
	for pid, start := range f {
		if procStartTime(pid) == start {
			return false
		}
	}
	return true
}

// swapLog is a progress log whose backend can be replaced by a restart.
type swapLog struct{ log atomic.Value }

type progressLogBox struct{ log claudeProgressLog }

func (s *swapLog) set(p *server.Process) { s.log.Store(progressLogBox{remoteProgressLog(p)}) }

func (s *swapLog) Tail(max int) string {
	if box, ok := s.log.Load().(progressLogBox); ok && box.log != nil {
		return box.log.Tail(max)
	}
	return ""
}

// besideClient runs a serving loop while Claude Code owns the terminal.
type besideClient struct {
	once sync.Once
	quit chan struct{}
	done chan struct{}
}

func superviseBesideClient(serve func(stop <-chan struct{})) *besideClient {
	s := &besideClient{quit: make(chan struct{}), done: make(chan struct{})}
	go func() {
		defer close(s.done)
		serve(s.quit)
	}()
	return s
}

// stop ends the loop and waits for it, so a stop that follows is never taken for
// a crash and a restart in progress is canceled. It is idempotent.
func (s *besideClient) stop() {
	s.once.Do(func() { close(s.quit) })
	<-s.done
}
