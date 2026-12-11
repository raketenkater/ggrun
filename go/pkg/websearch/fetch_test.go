package websearch

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"net/netip"
	"strings"
	"testing"
)

func TestPublicAddr(t *testing.T) {
	refused := []string{
		"127.0.0.1", "127.8.9.10", "::1", "10.1.2.3", "172.16.0.1", "192.168.1.1",
		"169.254.169.254", "fe80::1", "fc00::1", "fd12:3456::1", "0.0.0.0", "::",
		"100.64.0.1", "224.0.0.1", "ff02::1", "::ffff:127.0.0.1", "::ffff:169.254.169.254",
		"::ffff:10.0.0.1", "64:ff9b::a00:1", "64:ff9b:1::1", "2002:a00:1::1", "192.0.2.1",
	}
	for _, s := range refused {
		if publicAddr(netip.MustParseAddr(s)) {
			t.Errorf("%s must be refused", s)
		}
	}
	for _, s := range []string{"8.8.8.8", "1.1.1.1", "2606:4700:4700::1111", "140.82.112.3"} {
		if !publicAddr(netip.MustParseAddr(s)) {
			t.Errorf("%s must be allowed", s)
		}
	}
}

func TestFetchRefusesLoopbackAndLocalhost(t *testing.T) {
	var hit bool
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { hit = true }))
	defer srv.Close()
	f := NewFetcher("ggrun/test")
	_, port, _ := strings.Cut(strings.TrimPrefix(srv.URL, "http://"), ":")
	for _, u := range []string{srv.URL, "http://localhost:" + port + "/", "http://[::ffff:127.0.0.1]:" + port + "/"} {
		if _, err := f.Fetch(context.Background(), u, 0, 0); !errors.Is(err, ErrNonPublicAddress) {
			t.Fatalf("%s: err %v, want ErrNonPublicAddress", u, err)
		}
	}
	if hit {
		t.Fatal("the guarded fetcher must not connect to loopback")
	}
}

// onlyAddr models "addr is a public host" on loopback: the guard allows that
// one ip:port and refuses everything else, the way guardPublic refuses a
// private address.
func onlyAddr(addr string) func(string) error {
	return func(a string) error {
		if a == addr {
			return nil
		}
		return fmt.Errorf("%w (%s)", ErrNonPublicAddress, a)
	}
}

func TestFetchChecksEveryRedirectHop(t *testing.T) {
	var privateHit bool
	private := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { privateHit = true }))
	defer private.Close()
	public := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, private.URL+"/secret", http.StatusFound)
	}))
	defer public.Close()
	f := newFetcher("ggrun/test", onlyAddr(strings.TrimPrefix(public.URL, "http://")))
	if _, err := f.Fetch(context.Background(), public.URL, 0, 0); !errors.Is(err, ErrNonPublicAddress) {
		t.Fatalf("redirect to a refused address: err %v", err)
	}
	if privateHit {
		t.Fatal("the redirect target must not be contacted")
	}
}

func TestFetchRefusesOtherSchemesAndCredentials(t *testing.T) {
	f := NewFetcher("ggrun/test")
	for _, u := range []string{"file:///etc/passwd", "ftp://example.org/", "gopher://x/", "//example.org", "https://user:pw@example.org/"} {
		if _, err := f.Fetch(context.Background(), u, 0, 0); err == nil {
			t.Fatalf("%s must be refused", u)
		}
	}
}

func fetchFrom(t *testing.T, h http.HandlerFunc, start, max int) (Page, error) {
	t.Helper()
	srv := httptest.NewServer(h)
	t.Cleanup(srv.Close)
	f := newFetcher("ggrun/test", onlyAddr(strings.TrimPrefix(srv.URL, "http://")))
	return f.Fetch(context.Background(), srv.URL, start, max)
}

func TestFetchReturnsReadableTextOfHTML(t *testing.T) {
	page, err := fetchFrom(t, func(w http.ResponseWriter, r *http.Request) {
		if !strings.HasPrefix(r.Header.Get("User-Agent"), "ggrun/") {
			t.Errorf("UA %q", r.Header.Get("User-Agent"))
		}
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		fmt.Fprint(w, `<!doctype html><html><head><title>Doc &amp; Title</title><style>p{color:red}</style></head>
<body><script>var secret = "x";</script><nav><a href="/">Home</a></nav><h1>Heading</h1><p>First <b>bold</b> para.</p><ul><li>one</li><li>two</li></ul></body></html>`)
	}, 0, 0)
	if err != nil {
		t.Fatal(err)
	}
	if page.Title != "Doc & Title" {
		t.Fatalf("title %q", page.Title)
	}
	for _, want := range []string{"Heading", "First bold para.", "- one", "- two"} {
		if !strings.Contains(page.Text, want) {
			t.Fatalf("text lacks %q:\n%s", want, page.Text)
		}
	}
	if strings.Contains(page.Text, "secret") || strings.Contains(page.Text, "color") {
		t.Fatalf("script/style leaked:\n%s", page.Text)
	}
}

func TestFetchCapsTextAndPages(t *testing.T) {
	body := strings.Repeat("abcdefghij", 20000) // 200 000 chars
	h := func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/plain")
		fmt.Fprint(w, body)
	}
	page, err := fetchFrom(t, h, 0, 1000)
	if err != nil {
		t.Fatal(err)
	}
	if len(page.Text) != 1000 || !page.Truncated || page.TotalChars != len(body) {
		t.Fatalf("len %d truncated %v total %d", len(page.Text), page.Truncated, page.TotalChars)
	}
	page, _ = fetchFrom(t, h, 0, 10*MaxFetchChars)
	if len(page.Text) != MaxFetchChars {
		t.Fatalf("hard cap not applied: %d", len(page.Text))
	}
	page, _ = fetchFrom(t, h, len(body)-5, 100)
	if page.Text != "fghij" || page.Truncated {
		t.Fatalf("tail %q truncated %v", page.Text, page.Truncated)
	}
}

func TestFetchRefusesBinary(t *testing.T) {
	_, err := fetchFrom(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/pdf")
		w.Write([]byte("%PDF-1.7"))
	}, 0, 0)
	if err == nil || !strings.Contains(err.Error(), "not text") {
		t.Fatalf("err %v", err)
	}
}

func TestTokenizerHandlesQuotesEntitiesAndRawText(t *testing.T) {
	toks := tokenize(`<a class='x y' href="/l/?a=1&amp;b=2" data-x=plain>T&eacute;st</a><script>if (a<b) {"</a>"}</script><!-- <a class="x"> --><b>after</b>`)
	var starts []string
	for _, tk := range toks {
		if tk.kind == startToken {
			starts = append(starts, tk.name)
		}
	}
	if strings.Join(starts, ",") != "a,script,b" {
		t.Fatalf("start tags %v", starts)
	}
	a := toks[0]
	if !a.hasClass("y") || a.attr("href") != "/l/?a=1&b=2" || a.attr("data-x") != "plain" {
		t.Fatalf("attrs %v", a.attrs)
	}
	if s, _ := textUntilClose(toks, 0); s != "Tést" {
		t.Fatalf("text %q", s)
	}
}
