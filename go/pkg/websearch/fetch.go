package websearch

import (
	"context"
	"errors"
	"fmt"
	"io"
	"mime"
	"net"
	"net/http"
	"net/netip"
	"net/url"
	"strings"
	"syscall"
	"time"
	"unicode/utf8"
)

// Fetch limits.
const (
	fetchTimeout      = 20 * time.Second
	fetchMaxBytes     = 3 << 20 // bytes read from the wire
	fetchMaxRedirects = 5
	// DefaultFetchChars is how much text fetch_content returns unless asked
	// for less or more; MaxFetchChars is the hard cap.
	DefaultFetchChars = 20000
	MaxFetchChars     = 60000
)

// ErrNonPublicAddress is returned when a fetch would reach a loopback,
// private, link-local or otherwise non-public address.
var ErrNonPublicAddress = errors.New("refused: address is not a public internet address")

// publicAddr reports whether ip is a routable public address. Loopback,
// private (RFC 1918, ULA), link-local (incl. cloud metadata 169.254.169.254),
// CGNAT, unspecified, multicast and documentation ranges are refused;
// IPv4-mapped IPv6 is judged as its IPv4 address.
func publicAddr(ip netip.Addr) bool {
	ip = ip.Unmap()
	if !ip.IsValid() || ip.IsLoopback() || ip.IsPrivate() || ip.IsUnspecified() ||
		ip.IsLinkLocalUnicast() || ip.IsLinkLocalMulticast() || ip.IsInterfaceLocalMulticast() ||
		ip.IsMulticast() {
		return false
	}
	for _, p := range nonPublicPrefixes {
		if p.Contains(ip) {
			return false
		}
	}
	return true
}

var nonPublicPrefixes = []netip.Prefix{
	netip.MustParsePrefix("0.0.0.0/8"),
	netip.MustParsePrefix("100.64.0.0/10"), // carrier-grade NAT
	netip.MustParsePrefix("192.0.0.0/24"),
	netip.MustParsePrefix("192.0.2.0/24"),
	netip.MustParsePrefix("198.18.0.0/15"),
	netip.MustParsePrefix("198.51.100.0/24"),
	netip.MustParsePrefix("203.0.113.0/24"),
	netip.MustParsePrefix("240.0.0.0/4"),
	netip.MustParsePrefix("64:ff9b::/96"),   // NAT64 can reach private IPv4
	netip.MustParsePrefix("64:ff9b:1::/48"), // local-use NAT64
	netip.MustParsePrefix("2002::/16"),      // 6to4 embeds an IPv4 address
	netip.MustParsePrefix("2001:db8::/32"),
}

// guardPublic refuses a dial to any non-public address. It runs as the
// dialer's Control hook, so it sees the address the socket is about to
// connect to (after DNS) on every connection, including each redirect hop:
// redirects and DNS rebinding cannot slip a private address past it.
func guardPublic(address string) error {
	host, _, err := net.SplitHostPort(address)
	if err != nil {
		return err
	}
	ip, err := netip.ParseAddr(host)
	if err != nil || !publicAddr(ip) {
		return fmt.Errorf("%w (%s)", ErrNonPublicAddress, host)
	}
	return nil
}

// Fetcher reads web pages for the fetch_content tool.
type Fetcher struct {
	ua     string
	client *http.Client
}

// NewFetcher returns a Fetcher that refuses non-public addresses.
func NewFetcher(userAgent string) *Fetcher { return newFetcher(userAgent, guardPublic) }

// newFetcher takes the dial guard so tests can model a public host on
// loopback; guard sees "ip:port" of every connection attempt.
func newFetcher(userAgent string, guard func(address string) error) *Fetcher {
	dialer := &net.Dialer{
		Timeout: 10 * time.Second,
		Control: func(_, address string, _ syscall.RawConn) error { return guard(address) },
	}
	tr := &http.Transport{
		// No proxy: through a proxy the guard would only see the proxy's
		// address, not the destination. Fetch says so when one is configured.
		Proxy:                 nil,
		DialContext:           dialer.DialContext,
		TLSHandshakeTimeout:   10 * time.Second,
		ResponseHeaderTimeout: 15 * time.Second,
		MaxIdleConns:          4,
		IdleConnTimeout:       30 * time.Second,
	}
	return &Fetcher{
		ua: userAgent,
		client: &http.Client{
			Transport: tr,
			Timeout:   fetchTimeout,
			CheckRedirect: func(req *http.Request, via []*http.Request) error {
				if len(via) >= fetchMaxRedirects {
					return fmt.Errorf("stopped after %d redirects", fetchMaxRedirects)
				}
				if req.URL.Scheme != "http" && req.URL.Scheme != "https" {
					return fmt.Errorf("redirect to unsupported scheme %q", req.URL.Scheme)
				}
				return nil
			},
		},
	}
}

// Page is a fetched page as text.
type Page struct {
	URL         string // final URL after redirects
	Title       string
	ContentType string
	Text        string
	Truncated   bool
	TotalChars  int
}

// Fetch downloads rawURL and returns its readable text, at most maxChars
// characters (0 = DefaultFetchChars, capped at MaxFetchChars), starting at
// character offset start.
func (f *Fetcher) Fetch(ctx context.Context, rawURL string, start, maxChars int) (Page, error) {
	u, err := url.Parse(strings.TrimSpace(rawURL))
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
		return Page{}, fmt.Errorf("want an http(s) URL, got %q", rawURL)
	}
	if u.User != nil {
		return Page{}, errors.New("URLs with credentials are not fetched")
	}
	if maxChars <= 0 {
		maxChars = DefaultFetchChars
	}
	if maxChars > MaxFetchChars {
		maxChars = MaxFetchChars
	}
	if start < 0 {
		start = 0
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u.String(), nil)
	if err != nil {
		return Page{}, err
	}
	req.Header.Set("User-Agent", f.ua)
	req.Header.Set("Accept", "text/html,application/xhtml+xml,text/plain;q=0.9,application/json;q=0.8,*/*;q=0.5")
	resp, err := f.client.Do(req)
	if err != nil {
		if errors.Is(err, ErrNonPublicAddress) {
			return Page{}, ErrNonPublicAddress
		}
		var uerr *url.Error
		if errors.As(err, &uerr) {
			err = uerr.Err
		}
		if p, _ := http.ProxyFromEnvironment(req); p != nil {
			err = fmt.Errorf("%w (fetch_content connects directly and ignores the configured proxy %s)", err, p.Host)
		}
		return Page{}, err
	}
	defer resp.Body.Close()
	page := Page{URL: resp.Request.URL.String()}
	if resp.StatusCode != http.StatusOK {
		return page, fmt.Errorf("HTTP %d from %s", resp.StatusCode, page.URL)
	}
	ct := resp.Header.Get("Content-Type")
	mt, _, _ := mime.ParseMediaType(ct)
	page.ContentType = mt
	body, err := io.ReadAll(io.LimitReader(resp.Body, fetchMaxBytes))
	if err != nil {
		return page, fmt.Errorf("reading %s: %v", page.URL, err)
	}
	var text string
	switch {
	case mt == "text/html" || mt == "application/xhtml+xml" || (mt == "" && looksHTML(body)):
		page.Title, text = readableText(string(body))
	case strings.HasPrefix(mt, "text/") || mt == "application/json" || strings.HasSuffix(mt, "+json") ||
		mt == "application/xml" || strings.HasSuffix(mt, "+xml") || mt == "":
		if !utf8.Valid(body) && mt == "" {
			return page, errors.New("binary content is not returned")
		}
		text = strings.ToValidUTF8(string(body), "?")
	default:
		return page, fmt.Errorf("content type %q is not text; not returned", mt)
	}
	runes := []rune(text)
	page.TotalChars = len(runes)
	if start > len(runes) {
		start = len(runes)
	}
	end := start + maxChars
	if end < len(runes) {
		page.Truncated = true
	} else {
		end = len(runes)
	}
	page.Text = string(runes[start:end])
	return page, nil
}

func looksHTML(b []byte) bool {
	head := strings.ToLower(string(b[:min(len(b), 512)]))
	return strings.Contains(head, "<html") || strings.Contains(head, "<!doctype html")
}
