package claudeauto

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"
)

// deepSeekV4Effort is modelled on a template that lists low..max and raises on
// xhigh, which llama-server answers with HTTP 400.
var deepSeekV4Effort = EffortSupport{Levels: []string{"low", "medium", "high", "max"}, Rejected: []string{"minimal", "xhigh"}}

func TestEffortMapPicksNearestSupportedLevel(t *testing.T) {
	upToHigh := EffortSupport{Levels: []string{"low", "medium", "high"}, Rejected: []string{"xhigh", "max"}}
	cases := []struct {
		s          EffortSupport
		want, sent string
	}{
		{deepSeekV4Effort, "xhigh", "max"},   // next higher preferred
		{deepSeekV4Effort, "minimal", "low"}, // nothing below: next higher
		{deepSeekV4Effort, "high", "high"},   // supported: unchanged
		{deepSeekV4Effort, "max", "max"},     // supported: unchanged
		{upToHigh, "xhigh", "high"},          // nothing above: next lower
		{upToHigh, "max", "high"},            // two steps down
		{deepSeekV4Effort, "turbo", "turbo"}, // not rejected: template decides
		{EffortSupport{}, "xhigh", "xhigh"},  // no levels published: pass through
		{EffortSupport{Levels: []string{"x"}, Rejected: []string{"xhigh"}}, "xhigh", ""}, // nothing on the scale: drop
	}
	for _, c := range cases {
		if got := c.s.Map(c.want); got != c.sent {
			t.Errorf("Map(%q) with %v = %q, want %q", c.want, c.s.Levels, got, c.sent)
		}
	}
}

func TestMapRequestEffortRewritesOnlyRejectedEffort(t *testing.T) {
	body := []byte(`{"model":"local","output_config":{"effort":"xhigh","format":"x"},"messages":[]}`)
	out, from, to := mapRequestEffort(body, deepSeekV4Effort)
	if from != "xhigh" || to != "max" {
		t.Fatalf("mapped %q -> %q, want xhigh -> max", from, to)
	}
	var got struct {
		Model        string            `json:"model"`
		OutputConfig map[string]string `json:"output_config"`
	}
	if err := json.Unmarshal(out, &got); err != nil {
		t.Fatal(err)
	}
	if got.Model != "local" || got.OutputConfig["effort"] != "max" || got.OutputConfig["format"] != "x" {
		t.Fatalf("rewritten body lost or changed fields: %s", out)
	}
	for _, keep := range []string{
		`{"model":"local","output_config":{"effort":"high"} ,"messages":[]}`,
		`{"model":"local","messages":[]}`,
		`{"model":"local","output_config":"odd","messages":[]}`,
		`not json`,
	} {
		if out, from, _ := mapRequestEffort([]byte(keep), deepSeekV4Effort); from != "" || string(out) != keep {
			t.Errorf("body %s changed to %s", keep, out)
		}
	}
	dropped, _, _ := mapRequestEffort(body, EffortSupport{Levels: []string{"x"}, Rejected: []string{"xhigh"}})
	if strings.Contains(string(dropped), "effort") || !strings.Contains(string(dropped), `"format":"x"`) {
		t.Fatalf("an unmappable effort must be dropped and nothing else: %s", dropped)
	}
}

func TestFetchEffortSupportReadsTemplateCaps(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/props" {
			http.NotFound(w, r)
			return
		}
		_, _ = io.WriteString(w, `{"chat_template_caps":{"supports_tools":true,"reasoning_effort_levels":["low","medium","high","max"],"reasoning_effort_rejected":["minimal","xhigh"]}}`)
	}))
	defer srv.Close()
	if got := DefaultEffort(srv.URL, "xhigh"); got != "max" {
		t.Fatalf("DefaultEffort = %q, want max", got)
	}
	if got := DefaultEffort("http://127.0.0.1:1", "xhigh"); got != "xhigh" {
		t.Fatalf("unreachable backend must keep the default, got %q", got)
	}
}

// effortBackend publishes support at /props and records the effort of every
// /v1/messages body it receives.
func effortBackend(t *testing.T, support string) (*httptest.Server, func() []string) {
	t.Helper()
	var mu sync.Mutex
	var seen []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/props" {
			if support == "" {
				http.NotFound(w, r)
				return
			}
			_, _ = io.WriteString(w, `{"chat_template_caps":`+support+`}`)
			return
		}
		var body struct {
			OutputConfig struct {
				Effort *string `json:"effort"`
			} `json:"output_config"`
		}
		_ = json.NewDecoder(r.Body).Decode(&body)
		e := "<none>"
		if body.OutputConfig.Effort != nil {
			e = *body.OutputConfig.Effort
		}
		mu.Lock()
		seen = append(seen, e)
		mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"type":"message","content":[{"type":"text","text":"ok"}]}`)
	}))
	t.Cleanup(srv.Close)
	return srv, func() []string { mu.Lock(); defer mu.Unlock(); return append([]string(nil), seen...) }
}

func TestRouterMapsEffortToTheServedTemplate(t *testing.T) {
	ds := `{"reasoning_effort_levels":["low","medium","high","max"],"reasoning_effort_rejected":["minimal","xhigh"]}`
	for _, c := range []struct {
		name, support string
		want          []string
	}{
		{"template without xhigh", ds, []string{"max", "high", "low"}},
		{"backend without /props", "", []string{"xhigh", "high", "minimal"}},
		{"template with every level", `{"reasoning_effort_levels":["minimal","low","medium","high","xhigh","max"],"reasoning_effort_rejected":[]}`, []string{"xhigh", "high", "minimal"}},
	} {
		t.Run(c.name, func(t *testing.T) {
			backend, seen := effortBackend(t, c.support)
			router, err := StartRouter(backend.URL, backend.URL, false, 0)
			if err != nil {
				t.Fatal(err)
			}
			defer router.Close()
			router.LoadEffortSupport()
			if c.support != "" {
				deadline := time.Now().Add(3 * time.Second)
				for _, ok := router.mainEffort.get(); !ok && time.Now().Before(deadline); _, ok = router.mainEffort.get() {
					time.Sleep(10 * time.Millisecond)
				}
			} else {
				time.Sleep(100 * time.Millisecond) // the 404 answer stops the loader
			}
			for _, effort := range []string{"xhigh", "high", "minimal"} {
				body := `{"model":"local","max_tokens":64,"output_config":{"effort":"` + effort + `"},"messages":[{"role":"user","content":"hi"}]}`
				resp, err := http.Post(router.URL()+"/v1/messages", "application/json", strings.NewReader(body))
				if err != nil {
					t.Fatal(err)
				}
				_, _ = io.Copy(io.Discard, resp.Body)
				resp.Body.Close()
				if resp.StatusCode != http.StatusOK {
					t.Fatalf("effort %s: status %d", effort, resp.StatusCode)
				}
			}
			if got := seen(); strings.Join(got, ",") != strings.Join(c.want, ",") {
				t.Fatalf("backend saw efforts %v, want %v", got, c.want)
			}
		})
	}
}

// Requests that arrive before the levels are read pass through unchanged and
// never wait on the backend: the request path makes no /props call.
func TestRouterSendsNoPropsRequestWithoutLoader(t *testing.T) {
	var props int
	var mu sync.Mutex
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/props" {
			mu.Lock()
			props++
			mu.Unlock()
		}
		_, _ = io.WriteString(w, `{"type":"message","content":[]}`)
	}))
	defer backend.Close()
	router, err := StartRouter(backend.URL, backend.URL, false, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer router.Close()
	resp, err := http.Post(router.URL()+"/v1/messages", "application/json", strings.NewReader(`{"model":"local","output_config":{"effort":"xhigh"},"messages":[]}`))
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	mu.Lock()
	defer mu.Unlock()
	if props != 0 {
		t.Fatalf("request path asked /props %d time(s)", props)
	}
}

// A separate reviewer has its own template: cheap-tier work it serves gets a
// level it accepts, and work that falls back to the main model gets the main
// model's level.
func TestRouterMapsEffortPerBackend(t *testing.T) {
	upToHigh := `{"reasoning_effort_levels":["low","medium","high"],"reasoning_effort_rejected":["minimal","xhigh","max"]}`
	ds := `{"reasoning_effort_levels":["low","medium","high","max"],"reasoning_effort_rejected":["minimal","xhigh"]}`
	main, mainSeen := effortBackend(t, ds)
	reviewer, reviewerSeen := effortBackend(t, upToHigh)
	router, err := StartRouter(main.URL, reviewer.URL, false, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer router.Close()
	router.LoadEffortSupport()
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		_, a := router.mainEffort.get()
		_, b := router.reviewerEffort.get()
		if a && b {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	post := func(model string) {
		body := `{"model":"` + model + `","max_tokens":64,"output_config":{"effort":"xhigh"},"messages":[{"role":"user","content":"hi"}]}`
		resp, err := http.Post(router.URL()+"/v1/messages", "application/json", strings.NewReader(body))
		if err != nil {
			t.Fatal(err)
		}
		_, _ = io.Copy(io.Discard, resp.Body)
		resp.Body.Close()
	}
	post("local")
	post(UtilityAlias)
	if got := strings.Join(mainSeen(), ","); got != "max" {
		t.Fatalf("main backend saw %q, want max", got)
	}
	if got := strings.Join(reviewerSeen(), ","); got != "high" {
		t.Fatalf("reviewer backend saw %q, want high", got)
	}
}

func TestDefaultEffortStaysAClaudeLevel(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.WriteString(w, `{"chat_template_caps":{"reasoning_effort_levels":["minimal"],"reasoning_effort_rejected":["xhigh"]}}`)
	}))
	defer srv.Close()
	if got := DefaultEffort(srv.URL, "xhigh"); got != "xhigh" {
		t.Fatalf("DefaultEffort = %q; a non-Claude level must not become the default", got)
	}
}

func TestEffortLoaderRetriesWhileBackendLoads(t *testing.T) {
	var mu sync.Mutex
	calls := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		calls++
		n := calls
		mu.Unlock()
		if n == 1 {
			http.Error(w, `{"error":{"message":"Loading model"}}`, http.StatusServiceUnavailable)
			return
		}
		_, _ = io.WriteString(w, `{"chat_template_caps":`+`{"reasoning_effort_levels":["high"],"reasoning_effort_rejected":["xhigh"]}}`)
	}))
	defer srv.Close()
	c := &effortCache{baseURL: srv.URL}
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	c.load(ctx, 10*time.Millisecond)
	if s, ok := c.get(); !ok || s.Map("xhigh") != "high" {
		t.Fatalf("loader gave up on a loading backend: %v %v", s, ok)
	}
	denied := &effortCache{baseURL: httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "unauthorized", http.StatusUnauthorized)
	})).URL}
	denied.load(ctx, 10*time.Millisecond) // must return, not spin until ctx ends
	if _, ok := denied.get(); ok {
		t.Fatal("a refused query must leave mapping off")
	}
}

// A slow model can take longer to load than any fixed limit, so the loader keeps
// asking until the router closes, and stops then.
func TestEffortLoaderStopsWithTheRouter(t *testing.T) {
	old := effortRetryEvery
	effortRetryEvery = 5 * time.Millisecond
	defer func() { effortRetryEvery = old }()
	var mu sync.Mutex
	calls := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/props" {
			mu.Lock()
			calls++
			mu.Unlock()
		}
		http.Error(w, `{"error":{"message":"Loading model"}}`, http.StatusServiceUnavailable)
	}))
	defer srv.Close()
	router, err := StartRouter(srv.URL, srv.URL, false, 0)
	if err != nil {
		t.Fatal(err)
	}
	router.LoadEffortSupport()
	count := func() int { mu.Lock(); defer mu.Unlock(); return calls }
	deadline := time.Now().Add(3 * time.Second)
	for count() < 5 && time.Now().Before(deadline) {
		time.Sleep(5 * time.Millisecond)
	}
	if count() < 5 {
		t.Fatalf("loader stopped asking a loading backend after %d call(s)", count())
	}
	router.Close()
	time.Sleep(50 * time.Millisecond)
	before := count()
	time.Sleep(100 * time.Millisecond)
	if after := count(); after != before {
		t.Fatalf("loader still asking after Close: %d -> %d calls", before, after)
	}
}
