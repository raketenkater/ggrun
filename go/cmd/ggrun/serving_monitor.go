package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/raketenkater/ggrun/pkg/config"
	"github.com/raketenkater/ggrun/pkg/detect"
)

const (
	// A step of the backend is one batch, and its slot counters move once per
	// batch. servingSlowestTokS is a prompt speed no working setup is expected
	// to fall below, so a batch that takes longer than at this speed, and longer
	// than servingHangFloor, is a hang and not a slow step.
	servingSlowestTokS = 10
	servingHangFloor   = 10 * time.Minute
	// servingSilentAfter is how long the HTTP server may stay silent while the
	// process uses no CPU.
	servingSilentAfter = 3 * time.Minute
	// defaultBackendBatch is llama-server's --batch-size without the flag.
	defaultBackendBatch = 2048
)

// servingMonitor looks for a serving backend that is alive but no longer
// working, and for a card that left the PCI bus. /health answers from its own
// thread during a hung GPU job, so progress is read from the slot counters.
type servingMonitor struct {
	healthURL, slotsURL, apiKey string
	interval, probeTimeout      time.Duration
	// hangAfter is how long a request may be processed without any slot counter
	// moving; zero turns the rule off.
	hangAfter time.Duration
	// slotsAnswered says this backend gave a usable /slots answer before. Only
	// then does a missing answer mean anything.
	slotsAnswered bool
	// silentAfter bounds a backend whose HTTP server is silent while the process
	// uses no CPU; zero turns the rule off.
	silentAfter time.Duration
	cards       *cardWatch
	note        func(string)
}

// servingFault is why the monitor wants the backend stopped.
type servingFault struct {
	hang string
	lost *servingCard
}

// newServingMonitor sets the hang limits for a launch and checks once whether
// this backend reports slot progress at all; when it does not, the user is told
// and only the silence rule stays.
func newServingMonitor(cfg *config.Config, baseURL string, serverArgs []string, cards *cardWatch, note func(string)) *servingMonitor {
	apiKey, _, _ := strings.Cut(lastArg(serverArgs, "--api-key"), ",") // a list of accepted keys
	m := &servingMonitor{
		healthURL: baseURL + "/health", slotsURL: baseURL + "/slots", apiKey: apiKey,
		interval: 10 * time.Second, probeTimeout: 5 * time.Second, cards: cards, note: note,
	}
	m.hangAfter, m.silentAfter = servingHangLimits(cfg, serverArgs)
	switch {
	case m.hangAfter <= 0:
		note("hang detection is off (SERVE_HANG_TIMEOUT=0)")
	case argIntValue(serverArgs, "--sleep-idle-seconds") > 0:
		// A /slots request counts as work: polling it would keep the server awake.
		m.stopHangRule("--sleep-idle-seconds is set and asking for slot progress would keep the server awake")
	default:
		r := m.readSlots(context.Background(), m.probeTimeout)
		if r.unsupported != "" {
			m.stopHangRule(r.unsupported)
		}
		m.slotsAnswered = r.answered
	}
	return m
}

func (m *servingMonitor) stopHangRule(why string) {
	m.hangAfter = 0
	m.note(fmt.Sprintf("a request that hangs while the server still answers will not be noticed: %s", why))
}

// servingHangLimits is the progress limit and the silence limit of a launch.
func servingHangLimits(cfg *config.Config, serverArgs []string) (hangAfter, silentAfter time.Duration) {
	setting := ""
	if cfg != nil {
		setting = cfg.ServeHangTimeout
	}
	seconds, auto, err := config.ParseServeHangTimeout(setting)
	if err == nil && !auto {
		if seconds == 0 {
			return 0, 0
		}
		return time.Duration(seconds) * time.Second, servingSilentAfter
	}
	batch := argIntValue(serverArgs, "-b", "--batch-size")
	if batch <= 0 {
		batch = defaultBackendBatch
	}
	return max(servingHangFloor, time.Duration(batch/servingSlowestTokS)*time.Second), servingSilentAfter
}

func lastArg(args []string, name string) string {
	value := ""
	for i := 0; i+1 < len(args); i++ {
		if args[i] == name {
			value = args[i+1]
		}
	}
	return value
}

// retime takes the limits of the argv that serves now: a re-planned one can use
// another batch size. A rule that was turned off stays off.
func (m *servingMonitor) retime(cfg *config.Config, serverArgs []string) {
	if m.hangAfter > 0 {
		m.hangAfter, _ = servingHangLimits(cfg, serverArgs)
	}
}

// run watches b until a fault or until ctx ends, which returns no fault.
func (m *servingMonitor) run(ctx context.Context, b servingBackend) servingFault {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	readings := make(chan slotReading)
	if m.hangAfter > 0 {
		go m.pollSlots(ctx, m.hangAfter, readings)
	}
	ticker := time.NewTicker(m.interval)
	defer ticker.Stop()
	// lastMoved is the last sign of progress, moved on by the time that says
	// nothing about it.
	lastMoved, lastTick := time.Now(), time.Now()
	last := slotReading{}
	var silentSince time.Time
	lastTicks, ticksOK := b.CPUTicks()
	answered := false // /slots answered since the last tick
	for {
		select {
		case <-ctx.Done():
			return servingFault{}
		case r := <-readings:
			if r.unsupported != "" {
				m.stopHangRule(r.unsupported) // the poll has ended
				continue
			}
			answered, m.slotsAnswered = true, true
			if !r.processing || r.counters != last.counters {
				lastMoved = time.Now()
			}
			last = r
			continue
		case <-ticker.C:
		}
		if card := m.cards.lost(); card != nil {
			return servingFault{lost: card}
		}
		healthy := m.answers(ctx)
		if ctx.Err() != nil {
			return servingFault{}
		}
		now := time.Now()

		if m.hangAfter > 0 {
			if !answered && (!healthy || !m.slotsAnswered) {
				// Nothing answers: the HTTP side is starved or the process is
				// stuck, which the silence rule tells apart. And an engine that
				// never answered /slots cannot be judged by it.
				lastMoved = lastMoved.Add(now.Sub(lastTick))
			}
			if now.Sub(lastMoved) >= m.hangAfter {
				return servingFault{hang: fmt.Sprintf("the backend hangs: a request made no progress for %s", m.hangAfter)}
			}
		}
		lastTick = now

		ticks, ok := b.CPUTicks()
		idle := ok && ticksOK && ticks == lastTicks
		lastTicks, ticksOK = ticks, ok
		switch {
		case healthy || answered || !idle || m.silentAfter <= 0:
			silentSince = time.Time{}
		case silentSince.IsZero():
			silentSince = now
		case now.Sub(silentSince) >= m.silentAfter:
			return servingFault{hang: fmt.Sprintf("the backend hangs: it stopped answering and used no CPU for %s", m.silentAfter)}
		}
		answered = false
	}
}

// pollSlots sends every /slots answer until ctx ends or the backend turns out to
// have no usable counters. Some engines answer only between two batches, which
// can take minutes, so one request stays open until its answer or the hang limit.
func (m *servingMonitor) pollSlots(ctx context.Context, wait time.Duration, readings chan<- slotReading) {
	for {
		if r := m.readSlots(ctx, wait); r.answered || r.unsupported != "" {
			select {
			case readings <- r:
			case <-ctx.Done():
				return
			}
			if r.unsupported != "" {
				return
			}
		}
		select {
		case <-ctx.Done():
			return
		case <-time.After(m.interval):
		}
	}
}

func (m *servingMonitor) get(ctx context.Context, url string, wait time.Duration) (status int, body []byte, err error) {
	ctx, cancel := context.WithTimeout(ctx, wait)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return 0, nil, err
	}
	if m.apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+m.apiKey)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return 0, nil, err
	}
	defer resp.Body.Close()
	body, err = io.ReadAll(io.LimitReader(resp.Body, 16<<20))
	return resp.StatusCode, body, err
}

// answers reports whether the HTTP server answered /health at all.
func (m *servingMonitor) answers(ctx context.Context) bool {
	_, _, err := m.get(ctx, m.healthURL, m.probeTimeout)
	return err == nil
}

// slotReading is one /slots answer reduced to what the hang rule needs.
type slotReading struct {
	answered    bool
	unsupported string // why this backend cannot be judged by its slots
	processing  bool
	counters    string // the task and token counters of every slot
}

func (m *servingMonitor) readSlots(ctx context.Context, wait time.Duration) slotReading {
	status, body, err := m.get(ctx, m.slotsURL, wait)
	switch {
	case err != nil:
		return slotReading{}
	case status >= 500 && status != http.StatusNotImplemented:
		return slotReading{answered: true} // loading or refusing work: not a hung request
	case status != http.StatusOK:
		return slotReading{unsupported: fmt.Sprintf("the backend's /slots endpoint returned %d", status)}
	}
	return parseSlots(body)
}

func parseSlots(body []byte) slotReading {
	const missing = "the backend's /slots endpoint reports no progress counters"
	var slots []struct {
		ID           int             `json:"id"`
		IsProcessing *bool           `json:"is_processing"`
		Task         *int            `json:"id_task"`
		PromptTokens *int            `json:"n_prompt_tokens_processed"`
		NextToken    json.RawMessage `json:"next_token"`
	}
	if json.Unmarshal(body, &slots) != nil || len(slots) == 0 {
		return slotReading{unsupported: missing}
	}
	r := slotReading{answered: true}
	for _, s := range slots {
		if s.IsProcessing == nil {
			return slotReading{unsupported: missing}
		}
		// A slot that never had a task carries no counters yet.
		if s.Task == nil && !*s.IsProcessing {
			continue
		}
		decoded, ok := slotDecoded(s.NextToken)
		if s.Task == nil || s.PromptTokens == nil || !ok {
			return slotReading{unsupported: missing}
		}
		r.processing = r.processing || *s.IsProcessing
		r.counters += fmt.Sprintf("%d:%d/%d/%d ", s.ID, *s.Task, *s.PromptTokens, decoded)
	}
	return r
}

// slotDecoded reads n_decoded from next_token, which llama-server writes as an
// object or, in newer builds, as an array holding that object.
func slotDecoded(raw json.RawMessage) (int, bool) {
	type nextToken struct {
		Decoded *int `json:"n_decoded"`
	}
	var one nextToken
	if json.Unmarshal(raw, &one) != nil {
		var list []nextToken
		if json.Unmarshal(raw, &list) != nil || len(list) == 0 {
			return 0, false
		}
		one = list[0]
	}
	if one.Decoded == nil {
		return 0, false
	}
	return *one.Decoded, true
}

// servingCard is one GPU the backend runs on.
type servingCard struct {
	Name    string
	Address string // canonical PCI address; "" when unknown
	Index   int    // physical index, as nvidia-smi counts
	// BaselineMB is the card's memory use before the main backend started.
	BaselineMB int
	// TotalMB is what programs can use of the card, 0 when unknown.
	TotalMB int
	// HeldMB is what the backend held here while it served; Measured says it was
	// read at all.
	HeldMB   int
	Measured bool
	// MemoryFile says the card's memory is read from amdgpu's sysfs file.
	MemoryFile bool
	// AMD says nvidia-smi does not know the card: without a memory file its use
	// cannot be read.
	AMD bool
}

func (c servingCard) String() string {
	if c.Address == "" {
		return fmt.Sprintf("GPU %d (%s)", c.Index, c.Name)
	}
	return fmt.Sprintf("GPU %s (%s)", c.Address, c.Name)
}

// cardWatch notices a card that left the PCI bus. Only cards seen on the bus at
// its creation are watched: in some virtual machines a usable GPU never appears
// under the address its driver reports.
type cardWatch struct {
	root  string // "/" on a host
	cards []servingCard
	// lostAfter is how long a card must stay away: during a driver reset it can
	// be unreadable for a moment and then come back.
	lostAfter time.Duration
	since     map[string]time.Time
}

const cardLostAfter = 10 * time.Second

func newCardWatch(root string, cards []servingCard, lostAfter time.Duration) *cardWatch {
	w := &cardWatch{root: root, lostAfter: lostAfter, since: map[string]time.Time{}}
	for _, c := range cards {
		if c.Address != "" && cardOnBus(root, c.Address) {
			w.cards = append(w.cards, c)
		}
	}
	return w
}

// lost returns a card that has been away for lostAfter, or nil.
func (w *cardWatch) lost() *servingCard {
	if w == nil {
		return nil
	}
	for i, c := range w.cards {
		if cardOnBus(w.root, c.Address) {
			delete(w.since, c.Address)
			continue
		}
		if since, away := w.since[c.Address]; !away {
			w.since[c.Address] = time.Now()
		} else if time.Since(since) >= w.lostAfter {
			return &w.cards[i]
		}
	}
	return nil
}

// away reports whether a watched card is missing right now.
func (w *cardWatch) away() bool { return w != nil && len(w.since) > 0 }

// cardOnBus reads the card's vendor id from its PCI configuration space. A card
// that dropped off the bus can keep its directory and its cached attributes,
// but every configuration read then returns all ones.
func cardOnBus(root, address string) bool {
	f, err := os.Open(filepath.Join(root, "sys/bus/pci/devices", address, "config"))
	if err != nil {
		return false
	}
	defer f.Close()
	var vendor [2]byte
	if _, err := io.ReadFull(f, vendor[:]); err != nil {
		return false
	}
	return vendor != [2]byte{0xff, 0xff}
}

// cardMemoryFileMB is a card's used memory from amdgpu's sysfs file; ok is
// false for a card without one (another vendor's driver).
func cardMemoryFileMB(root, address string) (int, bool) {
	address, valid := detect.CanonicalPCIAddress(address)
	if !valid {
		return 0, false
	}
	used, err := readSysfsInt(filepath.Join(root, "sys/bus/pci/devices", address, "mem_info_vram_used"))
	if err != nil {
		return 0, false
	}
	return int(used >> 20), true
}
