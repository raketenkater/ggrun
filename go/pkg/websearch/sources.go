package websearch

import (
	"context"
	"encoding/json"
	"encoding/xml"
	"fmt"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"time"
)

type sourceDef struct {
	name    string
	desc    string
	base    string
	timeout time.Duration
	html    bool // answer is an HTML result page (block-page markers apply)
	build   func(ctx context.Context, base, query string, limit int) (*http.Request, error)
	// parse returns the hits and an optional note (e.g. SearXNG's
	// unresponsive engines).
	parse func(body []byte) ([]Result, string, error)
}

// sourceOrder is the order sources are listed in the tool description.
var sourceOrder = []string{
	SrcSearXNG, SrcDDGHTML, SrcDDGLite,
	SrcStackExchange, SrcWikipedia, SrcGitHub, SrcNPM, SrcCrates, SrcGoPkg, SrcHackerNews, SrcArXiv,
}

var sources = map[string]*sourceDef{
	SrcSearXNG: {
		name: SrcSearXNG, desc: "SearXNG instance (SEARCH_SEARXNG_URL or the local default)",
		timeout: 8 * time.Second, build: buildSearXNG, parse: parseSearXNG,
	},
	SrcDDGHTML: {
		name: SrcDDGHTML, desc: "DuckDuckGo HTML results", base: "https://html.duckduckgo.com/html/",
		timeout: 6 * time.Second, html: true, build: getWith("q", nil), parse: parseDDGHTML,
	},
	SrcDDGLite: {
		name: SrcDDGLite, desc: "DuckDuckGo lite results", base: "https://lite.duckduckgo.com/lite/",
		timeout: 6 * time.Second, html: true, build: getWith("q", nil), parse: parseDDGLite,
	},
	SrcStackExchange: {
		name: SrcStackExchange, desc: "Stack Overflow questions (Stack Exchange API)", base: "https://api.stackexchange.com/2.3/search/advanced",
		timeout: 6 * time.Second, build: getWith("q", map[string]string{"site": "stackoverflow", "order": "desc", "sort": "relevance", "pagesize": "{n}"}),
		parse: parseStackExchange,
	},
	SrcWikipedia: {
		name: SrcWikipedia, desc: "English Wikipedia articles", base: "https://en.wikipedia.org/w/rest.php/v1/search/page",
		timeout: 6 * time.Second, build: getWith("q", map[string]string{"limit": "{n}"}), parse: parseWikipedia,
	},
	SrcGitHub: {
		name: SrcGitHub, desc: "GitHub repositories (10 searches/min without a login)", base: "https://api.github.com/search/repositories",
		timeout: 6 * time.Second, build: getWith("q", map[string]string{"per_page": "{n}"}), parse: parseGitHub,
	},
	SrcNPM: {
		name: SrcNPM, desc: "npm packages", base: "https://registry.npmjs.org/-/v1/search",
		timeout: 6 * time.Second, build: getWith("text", map[string]string{"size": "{n}"}), parse: parseNPM,
	},
	SrcCrates: {
		name: SrcCrates, desc: "Rust crates (crates.io)", base: "https://crates.io/api/v1/crates",
		timeout: 6 * time.Second, build: getWith("q", map[string]string{"per_page": "{n}"}), parse: parseCrates,
	},
	SrcGoPkg: {
		name: SrcGoPkg, desc: "Go packages (pkg.go.dev)", base: "https://pkg.go.dev/search",
		timeout: 8 * time.Second, html: true, build: getWith("q", map[string]string{"m": "package"}), parse: parseGoPkg,
	},
	SrcHackerNews: {
		name: SrcHackerNews, desc: "Hacker News stories (Algolia API)", base: "https://hn.algolia.com/api/v1/search",
		timeout: 10 * time.Second, build: getWith("query", map[string]string{"hitsPerPage": "{n}", "tags": "story"}), parse: parseHackerNews,
	},
	SrcArXiv: {
		name: SrcArXiv, desc: "arXiv papers (slow; calls are spaced)", base: "https://export.arxiv.org/api/query",
		timeout: 20 * time.Second, build: buildArXiv, parse: parseArXiv,
	},
}

// getWith builds a GET to base with the query under key plus fixed params;
// "{n}" in a value is replaced by the result limit.
func getWith(key string, params map[string]string) func(context.Context, string, string, int) (*http.Request, error) {
	return func(ctx context.Context, base, query string, limit int) (*http.Request, error) {
		u, err := url.Parse(base)
		if err != nil {
			return nil, err
		}
		q := u.Query()
		q.Set(key, query)
		for k, v := range params {
			q.Set(k, strings.ReplaceAll(v, "{n}", strconv.Itoa(limit)))
		}
		u.RawQuery = q.Encode()
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, u.String(), nil)
		if err == nil {
			req.Header.Set("Accept", "*/*")
		}
		return req, err
	}
}

func buildSearXNG(ctx context.Context, base, query string, limit int) (*http.Request, error) {
	return getWith("q", map[string]string{"format": "json"})(ctx, strings.TrimRight(base, "/")+"/search", query, limit)
}

func buildArXiv(ctx context.Context, base, query string, limit int) (*http.Request, error) {
	return getWith("search_query", map[string]string{"max_results": "{n}"})(ctx, base, "all:"+query, limit)
}

func parseSearXNG(body []byte) ([]Result, string, error) {
	var doc struct {
		Results []struct {
			URL     string `json:"url"`
			Title   string `json:"title"`
			Content string `json:"content"`
		} `json:"results"`
		Unresponsive [][]any `json:"unresponsive_engines"`
	}
	if err := json.Unmarshal(body, &doc); err != nil {
		return nil, "", notJSON(err)
	}
	var out []Result
	for _, r := range doc.Results {
		out = append(out, Result{Title: r.Title, URL: r.URL, Snippet: r.Content})
	}
	var bad []string
	for _, u := range doc.Unresponsive {
		parts := make([]string, 0, len(u))
		for _, p := range u {
			parts = append(parts, fmt.Sprint(p))
		}
		bad = append(bad, strings.Join(parts, ": "))
	}
	note := ""
	if len(bad) > 0 {
		note = "unresponsive engines: " + strings.Join(bad, ", ")
	}
	return out, note, nil
}

func notJSON(err error) error { return fmt.Errorf("not the expected JSON (%v)", err) }

// ddgTarget returns the destination of a DuckDuckGo result link: the uddg
// parameter of its redirect, or a direct off-site http(s) link. Ads and
// internal links return "".
func ddgTarget(href string) string {
	if strings.HasPrefix(href, "//") {
		href = "https:" + href
	}
	u, err := url.Parse(href)
	if err != nil {
		return ""
	}
	if t := u.Query().Get("uddg"); t != "" {
		return t
	}
	if (u.Scheme == "http" || u.Scheme == "https") && !strings.HasSuffix(u.Hostname(), "duckduckgo.com") {
		return href
	}
	return ""
}

func parseDDGHTML(body []byte) ([]Result, string, error) {
	toks := tokenize(string(body))
	var out []Result
	for i := 0; i < len(toks); i++ {
		t := toks[i]
		if t.kind != startToken || t.name != "a" {
			continue
		}
		switch {
		case t.hasClass("result__a"):
			title, end := textUntilClose(toks, i)
			out = append(out, Result{Title: title, URL: ddgTarget(t.attr("href"))})
			i = end
		case t.hasClass("result__snippet") && len(out) > 0:
			s, end := textUntilClose(toks, i)
			out[len(out)-1].Snippet = s
			i = end
		}
	}
	return out, "", nil
}

func parseDDGLite(body []byte) ([]Result, string, error) {
	toks := tokenize(string(body))
	var out []Result
	for i := 0; i < len(toks); i++ {
		t := toks[i]
		if t.kind != startToken {
			continue
		}
		switch {
		case t.name == "a" && t.hasClass("result-link"):
			title, end := textUntilClose(toks, i)
			out = append(out, Result{Title: title, URL: ddgTarget(t.attr("href"))})
			i = end
		case t.name == "td" && t.hasClass("result-snippet") && len(out) > 0:
			s, end := textUntilClose(toks, i)
			out[len(out)-1].Snippet = s
			i = end
		}
	}
	return out, "", nil
}

func parseGoPkg(body []byte) ([]Result, string, error) {
	toks := tokenize(string(body))
	var out []Result
	inHeader := false
	for i := 0; i < len(toks); i++ {
		t := toks[i]
		if t.kind != startToken {
			continue
		}
		switch {
		case t.name == "div" && t.hasClass("SearchSnippet-headerContainer"):
			inHeader = true
		case t.name == "a" && inHeader:
			inHeader = false
			title, end := textUntilClose(toks, i)
			href := t.attr("href")
			if strings.HasPrefix(href, "/") {
				href = "https://pkg.go.dev" + href
			}
			out = append(out, Result{Title: title, URL: href})
			i = end
		case t.name == "p" && t.hasClass("SearchSnippet-synopsis") && len(out) > 0:
			s, end := textUntilClose(toks, i)
			out[len(out)-1].Snippet = s
			i = end
		}
	}
	return out, "", nil
}

// stripTags removes inline markup (search-match highlights) from API text.
func stripTags(s string) string {
	var b strings.Builder
	for _, t := range tokenize(s) {
		if t.kind == textToken {
			b.WriteString(t.text)
		}
	}
	return b.String()
}

func parseStackExchange(body []byte) ([]Result, string, error) {
	var doc struct {
		Items []struct {
			Title       string   `json:"title"`
			Link        string   `json:"link"`
			Tags        []string `json:"tags"`
			IsAnswered  bool     `json:"is_answered"`
			AnswerCount int      `json:"answer_count"`
			Score       int      `json:"score"`
		} `json:"items"`
	}
	if err := json.Unmarshal(body, &doc); err != nil {
		return nil, "", notJSON(err)
	}
	var out []Result
	for _, it := range doc.Items {
		snip := fmt.Sprintf("score %d, %d answers", it.Score, it.AnswerCount)
		if len(it.Tags) > 0 {
			snip += ", tags: " + strings.Join(it.Tags, " ")
		}
		out = append(out, Result{Title: stripTags(it.Title), URL: it.Link, Snippet: snip})
	}
	return out, "", nil
}

func parseWikipedia(body []byte) ([]Result, string, error) {
	var doc struct {
		Pages []struct {
			Key, Title, Excerpt, Description string
		} `json:"pages"`
	}
	if err := json.Unmarshal(body, &doc); err != nil {
		return nil, "", notJSON(err)
	}
	var out []Result
	for _, p := range doc.Pages {
		snip := stripTags(p.Excerpt)
		if p.Description != "" {
			snip = p.Description + ": " + snip
		}
		out = append(out, Result{Title: p.Title, URL: "https://en.wikipedia.org/wiki/" + url.PathEscape(p.Key), Snippet: snip})
	}
	return out, "", nil
}

func parseGitHub(body []byte) ([]Result, string, error) {
	var doc struct {
		Items []struct {
			FullName    string `json:"full_name"`
			HTMLURL     string `json:"html_url"`
			Description string `json:"description"`
			Stars       int    `json:"stargazers_count"`
		} `json:"items"`
	}
	if err := json.Unmarshal(body, &doc); err != nil {
		return nil, "", notJSON(err)
	}
	var out []Result
	for _, it := range doc.Items {
		snip := it.Description
		if it.Stars > 0 {
			snip = fmt.Sprintf("%s (%d stars)", snip, it.Stars)
		}
		out = append(out, Result{Title: it.FullName, URL: it.HTMLURL, Snippet: snip})
	}
	return out, "", nil
}

func parseNPM(body []byte) ([]Result, string, error) {
	var doc struct {
		Objects []struct {
			Package struct {
				Name, Description, Version string
				Links                      struct {
					NPM string `json:"npm"`
				} `json:"links"`
			} `json:"package"`
		} `json:"objects"`
	}
	if err := json.Unmarshal(body, &doc); err != nil {
		return nil, "", notJSON(err)
	}
	var out []Result
	for _, o := range doc.Objects {
		p := o.Package
		link := p.Links.NPM
		if link == "" {
			link = "https://www.npmjs.com/package/" + p.Name
		}
		out = append(out, Result{Title: p.Name + " " + p.Version, URL: link, Snippet: p.Description})
	}
	return out, "", nil
}

func parseCrates(body []byte) ([]Result, string, error) {
	var doc struct {
		Crates []struct {
			ID          string `json:"id"`
			Description string `json:"description"`
			Version     string `json:"max_stable_version"`
		} `json:"crates"`
	}
	if err := json.Unmarshal(body, &doc); err != nil {
		return nil, "", notJSON(err)
	}
	var out []Result
	for _, c := range doc.Crates {
		out = append(out, Result{Title: strings.TrimSpace(c.ID + " " + c.Version), URL: "https://crates.io/crates/" + url.PathEscape(c.ID), Snippet: c.Description})
	}
	return out, "", nil
}

func parseHackerNews(body []byte) ([]Result, string, error) {
	var doc struct {
		Hits []struct {
			Title    string `json:"title"`
			URL      string `json:"url"`
			ObjectID string `json:"objectID"`
			Points   int    `json:"points"`
		} `json:"hits"`
	}
	if err := json.Unmarshal(body, &doc); err != nil {
		return nil, "", notJSON(err)
	}
	var out []Result
	for _, h := range doc.Hits {
		discussion := "https://news.ycombinator.com/item?id=" + url.QueryEscape(h.ObjectID)
		link := h.URL
		snip := fmt.Sprintf("%d points; discussion: %s", h.Points, discussion)
		if link == "" {
			link = discussion
		}
		out = append(out, Result{Title: h.Title, URL: link, Snippet: snip})
	}
	return out, "", nil
}

func parseArXiv(body []byte) ([]Result, string, error) {
	var feed struct {
		Entries []struct {
			ID      string `xml:"id"`
			Title   string `xml:"title"`
			Summary string `xml:"summary"`
		} `xml:"entry"`
	}
	if err := xml.Unmarshal(body, &feed); err != nil {
		return nil, "", fmt.Errorf("not the expected Atom feed (%v)", err)
	}
	var out []Result
	for _, en := range feed.Entries {
		out = append(out, Result{Title: en.Title, URL: en.ID, Snippet: en.Summary})
	}
	return out, "", nil
}
