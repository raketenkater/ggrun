package claudeauto

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// EffortSupport is what a backend's chat template does with Anthropic
// output_config.effort, as llama-server publishes it under
// /props chat_template_caps. Levels are the efforts the template honors;
// Rejected are the ones it raises on, which llama-server answers with HTTP 400.
// Effort values outside both lists are passed to the template unchanged.
type EffortSupport struct {
	Levels   []string `json:"reasoning_effort_levels"`
	Rejected []string `json:"reasoning_effort_rejected"`
}

// effortScale orders the effort names clients send, lowest first. Claude Code
// uses low..max; minimal is OpenAI's lowest level.
var effortScale = []string{"minimal", "low", "medium", "high", "xhigh", "max"}

// claudeEffortLevels are the levels Claude Code accepts in CLAUDE_CODE_EFFORT_LEVEL.
var claudeEffortLevels = []string{"low", "medium", "high", "xhigh", "max"}

// Map returns the effort to send for want. A level the template rejects becomes
// the nearest level it honors, preferring the next higher one; "" means drop
// the field because no listed level is on the scale. Every other value,
// including any value when the backend published no levels, is returned as is.
func (s EffortSupport) Map(want string) string {
	if want == "" || len(s.Levels) == 0 || !slices.Contains(s.Rejected, want) {
		return want
	}
	at := slices.Index(effortScale, want)
	if at < 0 {
		return ""
	}
	for d := 1; d < len(effortScale); d++ {
		for _, i := range []int{at + d, at - d} {
			if i >= 0 && i < len(effortScale) && slices.Contains(s.Levels, effortScale[i]) {
				return effortScale[i]
			}
		}
	}
	return ""
}

// errNoEffortProps marks a backend that answered but publishes no usable
// /props: it is not asked again.
var errNoEffortProps = errors.New("backend publishes no effort levels")

// errEffortPropsDenied marks a backend that wants credentials for /props (for
// example llama-server --api-key); mapping stays off and the user is told once.
var errEffortPropsDenied = errors.New("backend refused the effort-level query")

// FetchEffortSupport reads the effort levels from a llama-server /props
// endpoint. A server that publishes no levels yields an empty EffortSupport and
// no error, so requests pass through unchanged.
func FetchEffortSupport(ctx context.Context, baseURL string) (EffortSupport, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, strings.TrimRight(baseURL, "/")+"/props", nil)
	if err != nil {
		return EffortSupport{}, err
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return EffortSupport{}, err
	}
	defer resp.Body.Close()
	switch {
	case resp.StatusCode == http.StatusNotFound:
		return EffortSupport{}, fmt.Errorf("%w: /props answered %s", errNoEffortProps, resp.Status)
	case resp.StatusCode == http.StatusUnauthorized || resp.StatusCode == http.StatusForbidden:
		return EffortSupport{}, fmt.Errorf("%w: /props answered %s", errEffortPropsDenied, resp.Status)
	case resp.StatusCode != http.StatusOK:
		return EffortSupport{}, fmt.Errorf("/props answered %s", resp.Status) // e.g. 503 while loading: retried
	}
	var props struct {
		Caps EffortSupport `json:"chat_template_caps"`
	}
	if err := json.NewDecoder(io.LimitReader(resp.Body, 4<<20)).Decode(&props); err != nil {
		return EffortSupport{}, fmt.Errorf("%w: read /props: %v", errNoEffortProps, err)
	}
	return props.Caps, nil
}

// DefaultEffort returns want mapped onto the levels of the backend behind
// baseURL, or want itself when the levels cannot be read within two seconds.
func DefaultEffort(baseURL, want string) string {
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	s, err := FetchEffortSupport(ctx, baseURL)
	if err != nil {
		return want
	}
	// The default must stay a level Claude Code and the client profile accept
	// (a template whose only level is "minimal" keeps the default).
	if mapped := s.Map(want); slices.Contains(claudeEffortLevels, mapped) {
		return mapped
	}
	return want
}

// effortCache holds one backend's EffortSupport once the launcher has read it
// (Router.LoadEffortSupport). The request path never asks the backend itself:
// until the levels are known, requests pass through unchanged.
type effortCache struct {
	baseURL string
	support atomic.Pointer[EffortSupport]
	mu      sync.Mutex
	noted   map[string]bool
}

func (c *effortCache) get() (EffortSupport, bool) {
	if c == nil {
		return EffortSupport{}, false
	}
	if s := c.support.Load(); s != nil {
		return *s, true
	}
	return EffortSupport{}, false
}

// load reads the backend's levels, retrying while it is still starting, until
// it answers or ctx ends. A backend without usable /props stops the retries.
func (c *effortCache) load(ctx context.Context, every time.Duration) {
	if c == nil || c.baseURL == "" {
		return
	}
	for {
		attempt, cancel := context.WithTimeout(ctx, 2*time.Second)
		s, err := FetchEffortSupport(attempt, c.baseURL)
		cancel()
		if err == nil {
			c.support.Store(&s)
			return
		}
		if errors.Is(err, errNoEffortProps) {
			return
		}
		if errors.Is(err, errEffortPropsDenied) {
			fmt.Fprintf(os.Stderr, "[claude-code] effort levels unavailable (%v); efforts the model's template rejects are not remapped\n", err)
			return
		}
		select {
		case <-ctx.Done():
			return
		case <-time.After(every):
		}
	}
}

// effortRetryEvery is how often the loader asks a backend that is still loading.
var effortRetryEvery = 2 * time.Second

// LoadEffortSupport reads, in the background, which effort levels the main and
// reviewer chat templates accept, so a requested level a template rejects is
// mapped to the nearest one it accepts instead of failing with HTTP 400. The
// launcher calls it once its backends are starting. It retries for as long as
// a backend is still loading, however long that takes, and stops when every
// backend has answered or the router is closed.
func (r *Router) LoadEffortSupport() {
	if r == nil {
		return
	}
	ctx, cancel := context.WithCancel(context.Background())
	r.effortStop = cancel // Close stops the loader with the router.
	caches := []*effortCache{r.mainEffort}
	if r.reviewerEffort != r.mainEffort {
		caches = append(caches, r.reviewerEffort)
	}
	var wg sync.WaitGroup
	for _, c := range caches {
		wg.Add(1)
		go func(c *effortCache) { defer wg.Done(); c.load(ctx, effortRetryEvery) }(c)
	}
	go func() { wg.Wait(); cancel() }()
}

// apply rewrites output_config.effort in an Anthropic /v1/messages body to a
// level this backend's template accepts. Bodies that need no change are
// returned byte-for-byte. Each distinct mapping is announced once.
func (c *effortCache) apply(body []byte) []byte {
	s, ok := c.get()
	if !ok || len(s.Levels) == 0 {
		return body
	}
	out, from, to := mapRequestEffort(body, s)
	if from == "" {
		return body
	}
	c.mu.Lock()
	if c.noted == nil {
		c.noted = map[string]bool{}
	}
	first := !c.noted[from]
	c.noted[from] = true
	c.mu.Unlock()
	if first {
		if to == "" {
			fmt.Fprintf(os.Stderr, "[claude-code] effort %q is not supported by this model's chat template (levels: %s); sending no effort\n", from, strings.Join(s.Levels, ", "))
		} else {
			fmt.Fprintf(os.Stderr, "[claude-code] effort %q is not supported by this model's chat template; using %q (levels: %s)\n", from, to, strings.Join(s.Levels, ", "))
		}
	}
	return out
}

// mapRequestEffort returns the rewritten body and the effort it replaced
// (from) with its replacement (to, "" when the field was dropped). from is ""
// when the body was left alone.
func mapRequestEffort(body []byte, s EffortSupport) (out []byte, from, to string) {
	var top map[string]json.RawMessage
	if json.Unmarshal(body, &top) != nil {
		return body, "", ""
	}
	raw, ok := top["output_config"]
	if !ok {
		return body, "", ""
	}
	var cfg map[string]json.RawMessage
	if json.Unmarshal(raw, &cfg) != nil {
		return body, "", ""
	}
	var want string
	if json.Unmarshal(cfg["effort"], &want) != nil || want == "" {
		return body, "", ""
	}
	mapped := s.Map(want)
	if mapped == want {
		return body, "", ""
	}
	if mapped == "" {
		delete(cfg, "effort")
	} else {
		cfg["effort"], _ = json.Marshal(mapped)
	}
	encoded, err := json.Marshal(cfg)
	if err != nil {
		return body, "", ""
	}
	top["output_config"] = encoded
	if out, err = json.Marshal(top); err != nil {
		return body, "", ""
	}
	return out, want, mapped
}
