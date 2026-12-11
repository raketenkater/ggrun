package websearch

import (
	"html"
	"strings"
)

// A small HTML tokenizer: enough to read search result pages and turn a
// fetched page into plain text. It is forgiving rather than exact; the search
// parsers only rely on start tags, their attributes, end tags and text.

type tokenKind int

const (
	textToken tokenKind = iota
	startToken
	endToken
)

type token struct {
	kind  tokenKind
	name  string // lower-case tag name
	attrs map[string]string
	text  string // unescaped text for textToken
}

func (t token) attr(name string) string { return t.attrs[name] }

// hasClass reports whether the tag's class attribute holds class c.
func (t token) hasClass(c string) bool {
	for _, f := range strings.Fields(t.attrs["class"]) {
		if f == c {
			return true
		}
	}
	return false
}

// rawTextTags hold text that is not markup and is never shown as page text.
var rawTextTags = map[string]bool{"script": true, "style": true}

func tokenize(src string) []token {
	var out []token
	i := 0
	for i < len(src) {
		lt := strings.IndexByte(src[i:], '<')
		if lt < 0 {
			out = appendText(out, src[i:])
			break
		}
		if lt > 0 {
			out = appendText(out, src[i:i+lt])
		}
		i += lt
		rest := src[i:]
		switch {
		case strings.HasPrefix(rest, "<!--"):
			end := strings.Index(rest[4:], "-->")
			if end < 0 {
				return out
			}
			i += 4 + end + 3
		case strings.HasPrefix(rest, "<!") || strings.HasPrefix(rest, "<?"):
			end := strings.IndexByte(rest, '>')
			if end < 0 {
				return out
			}
			i += end + 1
		case len(rest) > 1 && (rest[1] == '/' || isLetter(rest[1])):
			tok, n := readTag(rest)
			if n == 0 {
				out = appendText(out, "<")
				i++
				continue
			}
			i += n
			out = append(out, tok)
			if tok.kind == startToken && rawTextTags[tok.name] {
				closer := "</" + tok.name
				end := indexFold(src[i:], closer)
				if end < 0 {
					return out
				}
				i += end
			}
		default:
			out = appendText(out, "<")
			i++
		}
	}
	return out
}

func appendText(out []token, s string) []token {
	if s == "" {
		return out
	}
	return append(out, token{kind: textToken, text: html.UnescapeString(s)})
}

func isLetter(b byte) bool { return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') }

func indexFold(s, sub string) int {
	return strings.Index(strings.ToLower(s), strings.ToLower(sub))
}

// readTag parses one tag starting at s[0] == '<'. It returns the token and the
// number of bytes consumed, or 0 when s holds no complete tag.
func readTag(s string) (token, int) {
	i := 1
	tok := token{kind: startToken}
	if s[i] == '/' {
		tok.kind = endToken
		i++
	}
	start := i
	for i < len(s) && !isSpace(s[i]) && s[i] != '>' && s[i] != '/' {
		i++
	}
	tok.name = strings.ToLower(s[start:i])
	for i < len(s) {
		for i < len(s) && (isSpace(s[i]) || s[i] == '/') {
			i++
		}
		if i >= len(s) {
			return token{}, 0
		}
		if s[i] == '>' {
			return tok, i + 1
		}
		ns := i
		for i < len(s) && !isSpace(s[i]) && s[i] != '=' && s[i] != '>' && s[i] != '/' {
			i++
		}
		name := strings.ToLower(s[ns:i])
		for i < len(s) && isSpace(s[i]) {
			i++
		}
		val := ""
		if i < len(s) && s[i] == '=' {
			i++
			for i < len(s) && isSpace(s[i]) {
				i++
			}
			if i < len(s) && (s[i] == '"' || s[i] == '\'') {
				q := s[i]
				end := strings.IndexByte(s[i+1:], q)
				if end < 0 {
					return token{}, 0
				}
				val = s[i+1 : i+1+end]
				i += end + 2
			} else {
				vs := i
				for i < len(s) && !isSpace(s[i]) && s[i] != '>' {
					i++
				}
				val = s[vs:i]
			}
		}
		if name != "" && tok.kind == startToken {
			if tok.attrs == nil {
				tok.attrs = map[string]string{}
			}
			if _, dup := tok.attrs[name]; !dup {
				tok.attrs[name] = html.UnescapeString(val)
			}
		}
	}
	return token{}, 0
}

func isSpace(b byte) bool { return b == ' ' || b == '\t' || b == '\n' || b == '\r' || b == '\f' }

// textUntilClose returns the collapsed text from toks[i+1] up to the end tag
// that closes toks[i], and the index of that end tag.
func textUntilClose(toks []token, i int) (string, int) {
	name := toks[i].name
	depth := 0
	var b strings.Builder
	for j := i + 1; j < len(toks); j++ {
		t := toks[j]
		switch t.kind {
		case textToken:
			b.WriteString(t.text)
		case startToken:
			if t.name == name {
				depth++
			}
		case endToken:
			if t.name == name {
				if depth == 0 {
					return collapse(b.String()), j
				}
				depth--
			}
		}
	}
	return collapse(b.String()), len(toks)
}

func collapse(s string) string { return strings.Join(strings.Fields(s), " ") }

// pageTitle returns the text of the first <title>.
func pageTitle(toks []token) string {
	for i, t := range toks {
		if t.kind == startToken && t.name == "title" {
			s, _ := textUntilClose(toks, i)
			return s
		}
	}
	return ""
}

// skippedTags hold content that is not readable page text.
var skippedTags = map[string]bool{
	"head": true, "script": true, "style": true, "noscript": true, "svg": true,
	"template": true, "iframe": true, "canvas": true, "select": true, "button": true,
}

// blockTags end a line of readable text.
var blockTags = map[string]bool{
	"p": true, "div": true, "br": true, "li": true, "tr": true, "h1": true, "h2": true,
	"h3": true, "h4": true, "h5": true, "h6": true, "pre": true, "blockquote": true,
	"section": true, "article": true, "header": true, "footer": true, "table": true,
	"ul": true, "ol": true, "dd": true, "dt": true, "hr": true, "nav": true, "main": true,
	"td": true, "th": true, "figcaption": true, "summary": true, "details": true,
}

// readableText turns an HTML page into its title and plain text: scripts,
// styles and other non-text elements dropped, one line per block element,
// whitespace collapsed inside lines, empty lines removed.
func readableText(src string) (string, string) {
	toks := tokenize(src)
	title := pageTitle(toks)
	var lines []string
	var cur strings.Builder
	flush := func() {
		if s := collapse(cur.String()); s != "" {
			lines = append(lines, s)
		}
		cur.Reset()
	}
	skip := 0
	for _, t := range toks {
		switch t.kind {
		case startToken:
			if skippedTags[t.name] {
				if t.name != "br" {
					skip++
				}
				continue
			}
			if blockTags[t.name] {
				flush()
			}
			if t.name == "li" && skip == 0 {
				cur.WriteString("- ")
			}
		case endToken:
			if skippedTags[t.name] {
				if skip > 0 {
					skip--
				}
				continue
			}
			if blockTags[t.name] {
				flush()
			}
		case textToken:
			if skip == 0 {
				cur.WriteString(t.text)
				cur.WriteByte(' ')
			}
		}
	}
	flush()
	return title, strings.Join(lines, "\n")
}
