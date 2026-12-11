// Package websearch is ggrun's built-in, key-free web search: a local SearXNG
// when one answers with real results, then DuckDuckGo's HTML and lite pages,
// then keyless public APIs (Stack Exchange, Wikipedia, GitHub and others).
// Every request carries an honest "ggrun/<version>" User-Agent. A source that
// answers with a block page, a captcha, a rate limit or no results is skipped
// and the reason is reported; nothing tries to look like a browser.
package websearch

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
	"sync"
	"time"
)

// Backend values for the SEARCH_BACKEND config key.
const (
	BackendAuto    = "auto"    // SearXNG, then DuckDuckGo, then the API sources
	BackendSearXNG = "searxng" // SearXNG, then the API sources
	BackendDDG     = "ddg"     // DuckDuckGo html and lite, then the API sources
	BackendAPIs    = "apis"    // the API sources only
	BackendOff     = "off"     // no search
)

// DefaultSearXNGURL is SearXNG's stock listen address (its settings.yml ships
// port 8888). It is tried only in auto mode when no URL is configured, and only
// counts when it returns real results.
const DefaultSearXNGURL = "http://127.0.0.1:8888"

// Source names. The API names are what the search tool's `source` accepts.
const (
	SrcSearXNG       = "searxng"
	SrcDDGHTML       = "duckduckgo-html"
	SrcDDGLite       = "duckduckgo-lite"
	SrcWikipedia     = "wikipedia"
	SrcGitHub        = "github"
	SrcStackExchange = "stackoverflow"
	SrcNPM           = "npm"
	SrcCrates        = "crates"
	SrcGoPkg         = "pkg.go.dev"
	SrcHackerNews    = "hackernews"
	SrcArXiv         = "arxiv"
)

// fallbackSources answer when general web search is unavailable. They are
// fast, keyless and cover most technical questions.
var fallbackSources = []string{SrcStackExchange, SrcWikipedia, SrcGitHub}

// Result is one search hit.
type Result struct {
	Title, URL, Snippet, Source string
}

// Outcome says how one source did for one call.
type Outcome struct {
	Source string
	Status string // ok, blocked, empty, error, skipped
	Reason string
	Count  int
}

func (o Outcome) String() string {
	if o.Status == "ok" {
		return fmt.Sprintf("%s: %d results", o.Source, o.Count)
	}
	return fmt.Sprintf("%s: %s (%s)", o.Source, o.Status, o.Reason)
}

// Response is the result of one search call.
type Response struct {
	Results  []Result
	Outcomes []Outcome
	// Fallback is true when the results come from the API sources because no
	// general web search answered.
	Fallback bool
}

// Answered names the sources that supplied results.
func (r Response) Answered() []string {
	var out []string
	for _, o := range r.Outcomes {
		if o.Status == "ok" {
			out = append(out, o.Source)
		}
	}
	return out
}

// Failures lists the outcomes of sources that did not answer.
func (r Response) Failures() []string {
	var out []string
	for _, o := range r.Outcomes {
		if o.Status != "ok" {
			out = append(out, o.String())
		}
	}
	return out
}

// Options configure an Engine.
type Options struct {
	Backend    string // auto (default), searxng, ddg, apis, off
	SearXNGURL string // empty: try DefaultSearXNGURL
	Version    string // goes into the User-Agent
	// SourceTimeout, when set, caps every source's own timeout (the launch
	// check uses a short one).
	SourceTimeout time.Duration
	// HTTPClient is used for all search requests (tests inject one).
	HTTPClient *http.Client
	// Endpoints overrides a source's base URL by source name (tests).
	Endpoints map[string]string
}

// Engine runs searches. It is safe for concurrent use. A source that blocked
// is not asked again for blockCooldown, so a long-running MCP server does not
// keep hitting an engine that already refused it.
type Engine struct {
	opts   Options
	ua     string
	client *http.Client
	now    func() time.Time

	// defaultSearXNG is DefaultSearXNGURL (tests point it elsewhere).
	defaultSearXNG string

	mu        sync.Mutex
	blocked   map[string]blockMark
	lastArXiv time.Time
}

type blockMark struct {
	at     time.Time
	reason string
}

const blockCooldown = 10 * time.Minute

// arXivSpacing is the gap arXiv's API etiquette asks for between calls.
const arXivSpacing = 3 * time.Second

// maxSearchBody caps how much of a search response is read.
const maxSearchBody = 2 << 20

// NormalizeBackend validates a SEARCH_BACKEND value; empty means auto.
func NormalizeBackend(v string) (string, error) {
	switch s := strings.ToLower(strings.TrimSpace(v)); s {
	case "":
		return BackendAuto, nil
	case BackendAuto, BackendSearXNG, BackendDDG, BackendAPIs, BackendOff:
		return s, nil
	default:
		return "", fmt.Errorf("search backend %q: want auto, searxng, ddg, apis or off", v)
	}
}

// NormalizeSearXNGURL validates a SEARCH_SEARXNG_URL value.
func NormalizeSearXNGURL(v string) (string, error) {
	v = strings.TrimRight(strings.TrimSpace(v), "/")
	if v == "" {
		return "", nil
	}
	u, err := url.Parse(v)
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
		return "", fmt.Errorf("searxng url %q: want http(s)://host[:port][/path]", v)
	}
	return v, nil
}

// New returns an Engine for opts.
func New(opts Options) *Engine {
	if b, err := NormalizeBackend(opts.Backend); err == nil {
		opts.Backend = b
	} else {
		opts.Backend = BackendAuto
	}
	if u, err := NormalizeSearXNGURL(opts.SearXNGURL); err == nil {
		opts.SearXNGURL = u
	} else {
		opts.SearXNGURL = ""
	}
	client := opts.HTTPClient
	if client == nil {
		client = &http.Client{}
	}
	v := strings.TrimSpace(opts.Version)
	if v == "" {
		v = "dev"
	}
	return &Engine{
		opts:    opts,
		ua:      "ggrun/" + strings.TrimPrefix(v, "v") + " (+https://github.com/raketenkater/ggrun)",
		client:  client,
		now:     time.Now,
		blocked: map[string]blockMark{},

		defaultSearXNG: DefaultSearXNGURL,
	}
}

// Backend returns the configured backend.
func (e *Engine) Backend() string { return e.opts.Backend }

// UserAgent is the User-Agent sent with every request.
func (e *Engine) UserAgent() string { return e.ua }

// Sources lists the names the search tool's `source` argument accepts.
func Sources() []string {
	out := []string{"auto"}
	for _, s := range sourceOrder {
		out = append(out, s)
	}
	return out
}

// Search runs one query. source "" or "auto" walks the configured chain; a
// source name asks only that source. limit caps the results (1-25).
func (e *Engine) Search(ctx context.Context, query, source string, limit int) (Response, error) {
	query = strings.TrimSpace(query)
	if query == "" {
		return Response{}, errors.New("empty query")
	}
	if limit <= 0 {
		limit = 10
	}
	if limit > 25 {
		limit = 25
	}
	source = strings.ToLower(strings.TrimSpace(source))
	if source != "" && source != "auto" {
		src, ok := sources[source]
		if !ok {
			return Response{}, fmt.Errorf("unknown source %q (known: %s)", source, strings.Join(Sources(), ", "))
		}
		if e.opts.Backend == BackendOff {
			return Response{}, errors.New("web search is off (SEARCH_BACKEND=off)")
		}
		res, out := e.ask(ctx, src, query, limit)
		return Response{Results: res, Outcomes: []Outcome{out}}, nil
	}
	var resp Response
	for _, name := range e.generalChain() {
		res, out := e.ask(ctx, sources[name], query, limit)
		resp.Outcomes = append(resp.Outcomes, out)
		if len(res) > 0 {
			resp.Results = res
			return resp, nil
		}
		if ctx.Err() != nil {
			return resp, nil
		}
	}
	if e.opts.Backend == BackendOff {
		return resp, nil
	}
	resp.Fallback = true
	resp.Results, resp.Outcomes = e.askFallback(ctx, query, limit, resp.Outcomes)
	return resp, nil
}

func (e *Engine) generalChain() []string {
	switch e.opts.Backend {
	case BackendAuto:
		return []string{SrcSearXNG, SrcDDGHTML, SrcDDGLite}
	case BackendSearXNG:
		return []string{SrcSearXNG}
	case BackendDDG:
		return []string{SrcDDGHTML, SrcDDGLite}
	}
	return nil
}

// askFallback asks the fallback API sources in parallel and merges their
// results.
func (e *Engine) askFallback(ctx context.Context, query string, limit int, outs []Outcome) ([]Result, []Outcome) {
	per := (limit + len(fallbackSources) - 1) / len(fallbackSources)
	if per < 3 {
		per = 3
	}
	results := make([][]Result, len(fallbackSources))
	outcomes := make([]Outcome, len(fallbackSources))
	var wg sync.WaitGroup
	for i, name := range fallbackSources {
		wg.Add(1)
		go func(i int, name string) {
			defer wg.Done()
			results[i], outcomes[i] = e.ask(ctx, sources[name], query, per)
		}(i, name)
	}
	wg.Wait()
	// Round-robin, so every source that answered is represented.
	var merged []Result
	for k := 0; len(merged) < limit; k++ {
		added := false
		for i := range results {
			if k < len(results[i]) && len(merged) < limit {
				merged = append(merged, results[i][k])
				added = true
			}
		}
		if !added {
			break
		}
	}
	return merged, append(outs, outcomes...)
}

// ask runs one source once and classifies the answer.
func (e *Engine) ask(ctx context.Context, src *sourceDef, query string, limit int) ([]Result, Outcome) {
	out := Outcome{Source: src.name}
	if mark, ok := e.blockedSince(src.name); ok {
		out.Status, out.Reason = "skipped", fmt.Sprintf("blocked %s ago: %s", e.now().Sub(mark.at).Round(time.Second), mark.reason)
		return nil, out
	}
	base := e.opts.Endpoints[src.name]
	explicit := base != ""
	if src.name == SrcSearXNG && !explicit {
		base, explicit = e.opts.SearXNGURL, e.opts.SearXNGURL != ""
		if base == "" {
			base = e.defaultSearXNG
		}
	}
	if base == "" {
		base = src.base
	}
	timeout := src.timeout
	if src.name == SrcSearXNG && !explicit {
		// An unconfigured default instance must not slow the chain down.
		timeout = 2 * time.Second
	}
	if e.opts.SourceTimeout > 0 && timeout > e.opts.SourceTimeout {
		timeout = e.opts.SourceTimeout
	}
	if src.name == SrcArXiv {
		if err := e.waitArXiv(ctx); err != nil {
			out.Status, out.Reason = "error", err.Error()
			return nil, out
		}
	}
	cctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	req, err := src.build(cctx, base, query, limit)
	if err != nil {
		out.Status, out.Reason = "error", err.Error()
		return nil, out
	}
	req.Header.Set("User-Agent", e.ua)
	resp, err := e.client.Do(req)
	if err != nil {
		out.Status, out.Reason = "error", describeNetErr(err, timeout)
		if src.name == SrcSearXNG && !explicit {
			out.Status, out.Reason = "skipped", "no SearXNG at the default "+e.defaultSearXNG+" (set SEARCH_SEARXNG_URL to use one)"
		}
		return nil, out
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(io.LimitReader(resp.Body, maxSearchBody))
	if err != nil {
		out.Status, out.Reason = "error", "reading answer: "+describeNetErr(err, timeout)
		return nil, out
	}
	if status, reason := classify(src, resp, body); status != "" {
		out.Status, out.Reason = status, reason
		if status == "blocked" {
			e.markBlocked(src.name, reason)
		}
		return nil, out
	}
	res, note, err := src.parse(body)
	if err != nil {
		out.Status, out.Reason = "error", "unreadable answer: "+err.Error()
		return nil, out
	}
	res = cleanResults(res, src.name, limit)
	if len(res) == 0 && src.html {
		if blocked, reason := blockPage(body); blocked {
			out.Status, out.Reason = "blocked", reason
			e.markBlocked(src.name, reason)
			return nil, out
		}
	}
	if len(res) == 0 {
		out.Status, out.Reason = "empty", "no results"
		if note != "" {
			out.Reason += "; " + note
		}
		return nil, out
	}
	out.Status, out.Count = "ok", len(res)
	if note != "" {
		out.Reason = note
	}
	return res, out
}

func describeNetErr(err error, timeout time.Duration) string {
	if errors.Is(err, context.DeadlineExceeded) || strings.Contains(err.Error(), "Client.Timeout") {
		return fmt.Sprintf("no answer within %s", timeout)
	}
	var uerr *url.Error
	if errors.As(err, &uerr) {
		return uerr.Err.Error()
	}
	return err.Error()
}

func (e *Engine) blockedSince(name string) (blockMark, bool) {
	e.mu.Lock()
	defer e.mu.Unlock()
	m, ok := e.blocked[name]
	if !ok {
		return m, false
	}
	if e.now().Sub(m.at) >= blockCooldown {
		delete(e.blocked, name)
		return m, false
	}
	return m, true
}

func (e *Engine) markBlocked(name, reason string) {
	e.mu.Lock()
	e.blocked[name] = blockMark{at: e.now(), reason: reason}
	e.mu.Unlock()
}

func (e *Engine) waitArXiv(ctx context.Context) error {
	e.mu.Lock()
	wait := e.lastArXiv.Add(arXivSpacing).Sub(e.now())
	if wait < 0 {
		wait = 0
	}
	e.lastArXiv = e.now().Add(wait)
	e.mu.Unlock()
	if wait == 0 {
		return nil
	}
	t := time.NewTimer(wait)
	defer t.Stop()
	select {
	case <-t.C:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

// blockMarkers are phrases of block, captcha and challenge pages. They are
// checked only on HTML answers that yielded no results.
var blockMarkers = []struct{ marker, reason string }{
	{"<title>captcha", "captcha page"},
	{"g-recaptcha", "captcha page"},
	{"h-captcha", "captcha page"},
	{"anomaly-modal", "bot-check page"},
	{"bots use duckduckgo too", "bot-check page"},
	{"verifying your request", "JavaScript challenge page"},
	{"anubis_challenge", "JavaScript challenge page"},
	{"challenge-platform", "JavaScript challenge page"},
	{"automated queries", "automated queries refused"},
	{"unusual traffic", "automated queries refused"},
}

// classify returns "" when the answer looks like a result page, else the
// outcome status (blocked, error) and the reason.
func classify(src *sourceDef, resp *http.Response, body []byte) (string, string) {
	code := resp.StatusCode
	switch {
	case code == http.StatusTooManyRequests:
		return "blocked", "rate limited (HTTP 429)"
	case code == http.StatusForbidden:
		if src.name == SrcSearXNG {
			return "error", "HTTP 403: the instance refuses format=json (enable json under search.formats)"
		}
		if src.name == SrcGitHub && resp.Header.Get("X-RateLimit-Remaining") == "0" {
			return "blocked", "rate limited (HTTP 403, unauthenticated search limit reached)"
		}
		return "blocked", "refused (HTTP 403)"
	case code == http.StatusAccepted && src.html:
		// DuckDuckGo answers a client it treats as a bot with an empty 202.
		return "blocked", "bot check (HTTP 202 without results)"
	case code == http.StatusServiceUnavailable:
		return "blocked", "unavailable or blocking (HTTP 503)"
	case code >= 500:
		return "error", fmt.Sprintf("HTTP %d", code)
	case code == http.StatusBadRequest && src.name == SrcStackExchange && strings.Contains(string(body), "throttle"):
		return "blocked", "rate limited (throttle violation)"
	case code != http.StatusOK:
		return "error", fmt.Sprintf("HTTP %d", code)
	}
	if host := resp.Request.URL.Hostname(); strings.HasPrefix(host, "consent.") {
		return "blocked", "consent wall (" + host + ")"
	}
	return "", ""
}

// blockPage reports whether an HTML answer that yielded no results is a
// block, captcha or challenge page. It is asked only when parsing found no
// results, so a real result page that mentions such a phrase (a query about
// bot detection) is never mistaken for a block.
func blockPage(body []byte) (bool, string) {
	head := body
	if len(head) > 256<<10 {
		head = head[:256<<10]
	}
	low := strings.ToLower(string(head))
	for _, m := range blockMarkers {
		if strings.Contains(low, m.marker) {
			return true, m.reason
		}
	}
	return false, ""
}

// cleanResults drops hits without an http(s) URL or title, removes duplicate
// URLs, labels the source and applies the limit.
func cleanResults(in []Result, source string, limit int) []Result {
	seen := map[string]bool{}
	var out []Result
	for _, r := range in {
		r.Title = collapse(r.Title)
		r.Snippet = collapse(r.Snippet)
		u, err := url.Parse(r.URL)
		if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" || r.Title == "" {
			continue
		}
		if seen[r.URL] {
			continue
		}
		seen[r.URL] = true
		if r.Source == "" {
			r.Source = source
		}
		if len(r.Snippet) > 400 {
			r.Snippet = truncateRunes(r.Snippet, 400) + "..."
		}
		out = append(out, r)
		if len(out) == limit {
			break
		}
	}
	return out
}

func truncateRunes(s string, n int) string {
	if len(s) <= n {
		return s
	}
	cut := n
	for cut > 0 && !utf8Start(s[cut]) {
		cut--
	}
	return s[:cut]
}

func utf8Start(b byte) bool { return b&0xC0 != 0x80 }
