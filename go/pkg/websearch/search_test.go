package websearch

import (
	"context"
	"errors"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

// Fixtures in testdata are recorded answers of the real services (trimmed to
// a few results; the client address in the Anubis page is replaced by a
// documentation address). searxng_empty_captcha.json is the recorded SearXNG
// answer shape with the results emptied and the CAPTCHA entry SearXNG
// reported for DuckDuckGo on another run.

func fixture(t *testing.T, name string) []byte {
	t.Helper()
	b, err := os.ReadFile(filepath.Join("testdata", name))
	if err != nil {
		t.Fatal(err)
	}
	return b
}

// loopbackOnly fails any request that would leave the machine, so a test can
// never reach a real search engine.
type loopbackOnly struct{}

func (loopbackOnly) RoundTrip(r *http.Request) (*http.Response, error) {
	if h := r.URL.Hostname(); h != "127.0.0.1" && h != "::1" {
		return nil, errors.New("test tried to reach " + h)
	}
	return http.DefaultTransport.RoundTrip(r)
}

// serve answers with status and body, counting hits and checking the UA.
func serve(t *testing.T, status int, body []byte, hits *int32) *httptest.Server {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if hits != nil {
			atomic.AddInt32(hits, 1)
		}
		if ua := r.Header.Get("User-Agent"); !strings.HasPrefix(ua, "ggrun/") {
			t.Errorf("User-Agent %q is not ggrun's own", ua)
		}
		w.WriteHeader(status)
		w.Write(body)
	}))
	t.Cleanup(srv.Close)
	return srv
}

// deadURL is a loopback address with nothing listening.
func deadURL(t *testing.T) string {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	u := "http://" + ln.Addr().String()
	ln.Close()
	return u
}

func testEngine(t *testing.T, backend string, eps map[string]string) *Engine {
	t.Helper()
	full := map[string]string{}
	for _, name := range sourceOrder {
		if name != SrcSearXNG { // unset SearXNG means "try the default"
			full[name] = deadURL(t) // every source not given is down
		}
	}
	for k, v := range eps {
		full[k] = v
	}
	e := New(Options{Backend: backend, Version: "v1.2.3", HTTPClient: &http.Client{Transport: loopbackOnly{}}, Endpoints: full, SourceTimeout: 2 * time.Second})
	e.defaultSearXNG = deadURL(t)
	return e
}

func search(t *testing.T, e *Engine, source string) Response {
	t.Helper()
	resp, err := e.Search(context.Background(), "golang context cancellation", source, 10)
	if err != nil {
		t.Fatal(err)
	}
	return resp
}

func outcome(resp Response, src string) Outcome {
	for _, o := range resp.Outcomes {
		if o.Source == src {
			return o
		}
	}
	return Outcome{}
}

func TestParsersReadRecordedResultPages(t *testing.T) {
	cases := []struct {
		src, file string
		min       int
		firstURL  string
	}{
		{SrcSearXNG, "searxng_results.json", 3, "https://go.dev/doc/database/cancel-operations"},
		{SrcDDGHTML, "ddg_html_results.html", 3, "https://go.dev/doc/database/cancel-operations"},
		{SrcDDGLite, "ddg_lite_results.html", 3, "https://instagit.com/ggml-org/llama.cpp/how-to-enable-vulkan-backend-for-gpu-inference/"},
		{SrcGoPkg, "pkggodev_results.html", 2, "https://pkg.go.dev/context"},
		{SrcStackExchange, "stackexchange_results.json", 3, ""},
		{SrcWikipedia, "wikipedia_results.json", 1, ""},
		{SrcGitHub, "github_results.json", 1, ""},
		{SrcNPM, "npm_results.json", 3, ""},
		{SrcCrates, "crates_results.json", 3, "https://crates.io/crates/"},
		{SrcHackerNews, "hn_results.json", 1, "https://dave.cheney.net/"}, // comment hits without a title are dropped
		{SrcArXiv, "arxiv_results.xml", 2, "http"},
	}
	for _, c := range cases {
		t.Run(c.src, func(t *testing.T) {
			raw, note, err := sources[c.src].parse(fixture(t, c.file))
			if err != nil {
				t.Fatal(err)
			}
			res := cleanResults(raw, c.src, 25)
			if len(res) < c.min {
				t.Fatalf("got %d results, want >= %d (note %q): %+v", len(res), c.min, note, res)
			}
			if c.firstURL != "" && !strings.HasPrefix(res[0].URL, c.firstURL) {
				t.Fatalf("first URL %q, want prefix %q", res[0].URL, c.firstURL)
			}
			for _, r := range res {
				if strings.Contains(r.URL, "duckduckgo.com") || r.Title == "" || strings.ContainsAny(r.Title, "<>") {
					t.Fatalf("bad result %+v", r)
				}
			}
		})
	}
}

func TestDDGResultsKeepSnippetsAndDecodeRedirects(t *testing.T) {
	raw, _, _ := parseDDGHTML(fixture(t, "ddg_html_results.html"))
	res := cleanResults(raw, SrcDDGHTML, 10)
	if res[0].Title != "Canceling in-progress operations - The Go Programming Language" {
		t.Fatalf("title %q", res[0].Title)
	}
	if !strings.HasPrefix(res[0].Snippet, "Canceling database operations after a timeout") {
		t.Fatalf("snippet %q", res[0].Snippet)
	}
	if got := ddgTarget("//duckduckgo.com/y.js?ad_domain=x&u3=y"); got != "" {
		t.Fatalf("an ad link must be dropped, got %q", got)
	}
}

func TestSearXNGAnswersFirstAndDDGIsNotAsked(t *testing.T) {
	var ddg int32
	e := testEngine(t, BackendAuto, map[string]string{
		SrcSearXNG: serve(t, 200, fixture(t, "searxng_results.json"), nil).URL,
		SrcDDGHTML: serve(t, 200, fixture(t, "ddg_html_results.html"), &ddg).URL,
	})
	resp := search(t, e, "")
	if len(resp.Results) != 3 || resp.Fallback || strings.Join(resp.Answered(), ",") != SrcSearXNG {
		t.Fatalf("resp %+v", resp)
	}
	if ddg != 0 {
		t.Fatal("DuckDuckGo must not be asked when SearXNG answered")
	}
}

func TestSearXNGEmptyIsNotSuccessAndReportsUnresponsiveEngines(t *testing.T) {
	e := testEngine(t, BackendAuto, map[string]string{
		SrcSearXNG: serve(t, 200, fixture(t, "searxng_empty_captcha.json"), nil).URL,
		SrcDDGHTML: serve(t, 200, fixture(t, "ddg_html_results.html"), nil).URL,
	})
	resp := search(t, e, "")
	o := outcome(resp, SrcSearXNG)
	if o.Status != "empty" || !strings.Contains(o.Reason, "duckduckgo: CAPTCHA") {
		t.Fatalf("searxng outcome %+v", o)
	}
	if strings.Join(resp.Answered(), ",") != SrcDDGHTML || len(resp.Results) != 3 {
		t.Fatalf("resp %+v", resp)
	}
}

func TestBlockPagesCountAsFailure(t *testing.T) {
	cases := []struct {
		name   string
		status int
		file   string
		body   string
		want   string
	}{
		{"captcha 200 (recorded)", 200, "mojeek_captcha_200.html", "", "captcha page"},
		{"anubis challenge 200 (recorded)", 200, "startpage_anubis_200.html", "", "JavaScript challenge page"},
		{"automated queries 403 (recorded)", 403, "mojeek_refused_403.html", "", "HTTP 403"},
		{"rate limit 429", 429, "", "Too Many Requests", "HTTP 429"},
		{"ddg empty 202", 202, "", "", "HTTP 202"},
		{"ddg anomaly page", 200, "", `<html><body><div class="anomaly-modal__title">Unfortunately, bots use DuckDuckGo too.</div></body></html>`, "bot-check page"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			body := []byte(c.body)
			if c.file != "" {
				body = fixture(t, c.file)
			}
			var lite int32
			e := testEngine(t, BackendDDG, map[string]string{
				SrcDDGHTML: serve(t, c.status, body, nil).URL,
				SrcDDGLite: serve(t, 200, fixture(t, "ddg_lite_results.html"), &lite).URL,
			})
			resp := search(t, e, "")
			o := outcome(resp, SrcDDGHTML)
			if o.Status != "blocked" || !strings.Contains(o.Reason, c.want) {
				t.Fatalf("outcome %+v, want blocked with %q", o, c.want)
			}
			if lite != 1 || strings.Join(resp.Answered(), ",") != SrcDDGLite {
				t.Fatalf("lite must answer after html was blocked: %+v", resp)
			}
		})
	}
}

func TestEmptyResultPageIsNotSuccess(t *testing.T) {
	e := testEngine(t, BackendDDG, map[string]string{
		SrcDDGHTML:   serve(t, 200, []byte(`<html><body><div class="no-results">No results.</div></body></html>`), nil).URL,
		SrcDDGLite:   serve(t, 200, []byte(`<html><body><table></table></body></html>`), nil).URL,
		SrcWikipedia: serve(t, 200, fixture(t, "wikipedia_empty.json"), nil).URL,
	})
	resp := search(t, e, "")
	for _, src := range []string{SrcDDGHTML, SrcDDGLite, SrcWikipedia} {
		if o := outcome(resp, src); o.Status != "empty" {
			t.Fatalf("%s outcome %+v, want empty", src, o)
		}
	}
	if len(resp.Results) != 0 {
		t.Fatalf("results %+v", resp.Results)
	}
}

func TestTimeoutSkipsToNextSource(t *testing.T) {
	slow := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		select {
		case <-r.Context().Done():
		case <-time.After(5 * time.Second):
		}
	}))
	t.Cleanup(slow.Close)
	e := testEngine(t, BackendDDG, map[string]string{
		SrcDDGHTML: slow.URL,
		SrcDDGLite: serve(t, 200, fixture(t, "ddg_lite_results.html"), nil).URL,
	})
	e.opts.SourceTimeout = 300 * time.Millisecond
	start := time.Now()
	resp := search(t, e, "")
	if o := outcome(resp, SrcDDGHTML); o.Status != "error" || !strings.Contains(o.Reason, "no answer within") {
		t.Fatalf("outcome %+v", o)
	}
	if len(resp.Results) == 0 || time.Since(start) > 3*time.Second {
		t.Fatalf("lite must answer promptly after the timeout: %+v", resp)
	}
}

func TestAllGeneralEnginesDownFallsBackToAPIs(t *testing.T) {
	e := testEngine(t, BackendAuto, map[string]string{
		SrcSearXNG:       serve(t, 200, fixture(t, "searxng_empty_captcha.json"), nil).URL,
		SrcDDGHTML:       serve(t, 202, nil, nil).URL,
		SrcDDGLite:       serve(t, 200, fixture(t, "mojeek_captcha_200.html"), nil).URL,
		SrcStackExchange: serve(t, 200, fixture(t, "stackexchange_results.json"), nil).URL,
		SrcWikipedia:     serve(t, 200, fixture(t, "wikipedia_results.json"), nil).URL,
		SrcGitHub:        serve(t, 429, []byte(`{"message":"rate limit"}`), nil).URL,
	})
	resp := search(t, e, "")
	if !resp.Fallback || len(resp.Results) == 0 {
		t.Fatalf("want API fallback results, got %+v", resp)
	}
	got := strings.Join(resp.Answered(), ",")
	if got != SrcStackExchange+","+SrcWikipedia {
		t.Fatalf("answered %q", got)
	}
	if resp.Results[0].Source != SrcStackExchange || resp.Results[1].Source != SrcWikipedia {
		t.Fatalf("fallback results must interleave the sources: %+v", resp.Results[:2])
	}
	text := FormatResponse("q", resp)
	for _, want := range []string{"keyless API sources", "searxng: empty", "duckduckgo-html: blocked", "duckduckgo-lite: blocked (captcha page)", "github: blocked (rate limited (HTTP 429))"} {
		if !strings.Contains(text, want) {
			t.Fatalf("formatted answer lacks %q:\n%s", want, text)
		}
	}
}

func TestNothingAnswersSaysWhy(t *testing.T) {
	e := testEngine(t, BackendAuto, nil)
	resp := search(t, e, "")
	if len(resp.Results) != 0 {
		t.Fatalf("results %+v", resp.Results)
	}
	text := FormatResponse("q", resp)
	if !strings.Contains(text, "No search results") || !strings.Contains(text, "no SearXNG at the default") {
		t.Fatalf("answer:\n%s", text)
	}
	for _, src := range append([]string{SrcDDGHTML, SrcDDGLite}, fallbackSources...) {
		if !strings.Contains(text, src+": ") {
			t.Fatalf("answer lacks %s:\n%s", src, text)
		}
	}
}

func TestBlockedSourceCoolsDown(t *testing.T) {
	var hits int32
	e := testEngine(t, BackendDDG, map[string]string{SrcDDGHTML: serve(t, 429, nil, &hits).URL})
	now := time.Now()
	e.now = func() time.Time { return now }
	search(t, e, SrcDDGHTML)
	resp := search(t, e, SrcDDGHTML)
	if hits != 1 || resp.Outcomes[0].Status != "skipped" || !strings.Contains(resp.Outcomes[0].Reason, "rate limited") {
		t.Fatalf("hits %d, outcome %+v", hits, resp.Outcomes[0])
	}
	now = now.Add(blockCooldown)
	search(t, e, SrcDDGHTML)
	if hits != 2 {
		t.Fatalf("after the cooldown the source must be asked again, hits %d", hits)
	}
}

func TestNamedSourceAsksOnlyThatSource(t *testing.T) {
	var ddg int32
	e := testEngine(t, BackendAuto, map[string]string{
		SrcDDGHTML: serve(t, 200, fixture(t, "ddg_html_results.html"), &ddg).URL,
		SrcNPM:     serve(t, 200, fixture(t, "npm_results.json"), nil).URL,
	})
	resp := search(t, e, "npm")
	if len(resp.Outcomes) != 1 || len(resp.Results) != 3 || ddg != 0 {
		t.Fatalf("resp %+v ddg %d", resp, ddg)
	}
	if _, err := e.Search(context.Background(), "x", "google", 5); err == nil {
		t.Fatal("unknown source must be an error")
	}
}

func TestArXivRateLimitIsBlocked(t *testing.T) {
	e := testEngine(t, BackendAuto, map[string]string{SrcArXiv: serve(t, 429, fixture(t, "arxiv_429.txt"), nil).URL})
	if o := search(t, e, SrcArXiv).Outcomes[0]; o.Status != "blocked" {
		t.Fatalf("outcome %+v", o)
	}
}

func TestGitHubSearchLimitIsBlocked(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("X-RateLimit-Remaining", "0")
		w.WriteHeader(403)
	}))
	t.Cleanup(srv.Close)
	e := testEngine(t, BackendAuto, map[string]string{SrcGitHub: srv.URL})
	if o := search(t, e, SrcGitHub).Outcomes[0]; o.Status != "blocked" || !strings.Contains(o.Reason, "limit") {
		t.Fatalf("outcome %+v", o)
	}
}

func TestConsentRedirectIsBlocked(t *testing.T) {
	req := &http.Request{URL: &url.URL{Scheme: "https", Host: "consent.google.com", Path: "/ml"}}
	status, reason := classify(sources[SrcDDGHTML], &http.Response{StatusCode: 200, Request: req}, []byte("<html></html>"))
	if status != "blocked" || !strings.Contains(reason, "consent") {
		t.Fatalf("%s %s", status, reason)
	}
}

func TestSearXNGJSONDisabledIsExplained(t *testing.T) {
	e := testEngine(t, BackendSearXNG, map[string]string{SrcSearXNG: serve(t, 403, []byte("Forbidden"), nil).URL})
	if o := outcome(search(t, e, ""), SrcSearXNG); !strings.Contains(o.Reason, "format=json") {
		t.Fatalf("outcome %+v", o)
	}
}

func TestBackendOffSearchesNothing(t *testing.T) {
	var hits int32
	e := testEngine(t, BackendOff, map[string]string{SrcStackExchange: serve(t, 200, fixture(t, "stackexchange_results.json"), &hits).URL})
	resp := search(t, e, "")
	if len(resp.Results) != 0 || hits != 0 {
		t.Fatalf("off must search nothing: %+v", resp)
	}
}

func TestConfigValues(t *testing.T) {
	for in, want := range map[string]string{"": "auto", "DDG": "ddg", " apis ": "apis", "off": "off"} {
		if got, err := NormalizeBackend(in); err != nil || got != want {
			t.Fatalf("%q -> %q %v", in, got, err)
		}
	}
	if _, err := NormalizeBackend("brave"); err == nil {
		t.Fatal("unknown backend must be refused")
	}
	if got, err := NormalizeSearXNGURL("https://search.example.org/searx/"); err != nil || got != "https://search.example.org/searx" {
		t.Fatalf("%q %v", got, err)
	}
	if _, err := NormalizeSearXNGURL("search.example.org"); err == nil {
		t.Fatal("a URL without scheme must be refused")
	}
	if ua := New(Options{Version: "v0.9.1"}).UserAgent(); !strings.HasPrefix(ua, "ggrun/0.9.1") {
		t.Fatalf("UA %q", ua)
	}
}

func TestResultPageMentioningBlockPhrasesIsNotBlocked(t *testing.T) {
	page := strings.Replace(string(fixture(t, "ddg_html_results.html")), "Canceling database operations after a timeout",
		"Why sites see automated queries and unusual traffic: verifying your request", 1)
	e := testEngine(t, BackendDDG, map[string]string{SrcDDGHTML: serve(t, 200, []byte(page), nil).URL})
	resp := search(t, e, "")
	if o := outcome(resp, SrcDDGHTML); o.Status != "ok" || len(resp.Results) != 3 {
		t.Fatalf("a real result page must count as results: %+v", o)
	}
}
