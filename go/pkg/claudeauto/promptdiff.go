package claudeauto

import (
	"bytes"
	"container/list"
	"strconv"
	"strings"
	"sync"
)

// A long request that matches only a fraction of the backend's cached prompt
// is re-read from the first changed byte on. PromptDiff says where that byte
// is: a byte offset into the request body plus a JSON field path. It carries
// positions and schema field names only, never request content.

const (
	// promptBaseMaxEntries and promptBaseMaxBytes bound the memory held for
	// comparison: the last body per conversation (and per route), least
	// recently used first out.
	promptBaseMaxEntries = 16
	promptBaseMaxBytes   = 64 << 20
	pathMaxDepth         = 6
)

// PromptDiff compares a request with the previous one on the same base.
// Base is "conversation" when the previous request had the same conversation
// key, "route" when that key is new (a changed system prompt makes a new key,
// so the previous request on the same route and kind is used instead), and
// "none" for the first request. Offset is the first differing byte of the body
// and Path the field holding it in the current request (the array or object
// itself when the current request ends or has a gap there). PromptOffset and
// PromptPath are the same for the first difference taken in the order system,
// tools, messages, then the other fields: the usual template order, a hint
// only, because the real order depends on the template.
type PromptDiff struct {
	Base         string `json:"base"`
	PrevBytes    int64  `json:"prev_bytes,omitempty"`
	Identical    bool   `json:"identical,omitempty"`
	Offset       *int64 `json:"offset,omitempty"`
	Path         string `json:"path,omitempty"`
	PromptOffset *int64 `json:"prompt_offset,omitempty"`
	PromptPath   string `json:"prompt_path,omitempty"`
}

// applyDiff copies d into the record's flat fields.
func (rec *RequestRecord) applyDiff(d *PromptDiff) {
	rec.DiffOffset, rec.DiffOrderOffset = -1, -1
	if d == nil {
		return
	}
	rec.DiffBase, rec.DiffPrevBytes, rec.DiffIdentical = d.Base, d.PrevBytes, d.Identical
	if d.Offset != nil {
		rec.DiffOffset, rec.DiffPath = *d.Offset, d.Path
	}
	if d.PromptOffset != nil {
		rec.DiffOrderOffset, rec.DiffOrderPath = *d.PromptOffset, d.PromptPath
	}
}

type promptBase struct {
	key  string
	body []byte
}

// promptTracker keeps the last body per key under a count and byte cap.
type promptTracker struct {
	mu    sync.Mutex
	lru   *list.List // of *promptBase, front = most recent
	index map[string]*list.Element
	bytes int
}

func newPromptTracker() *promptTracker {
	return &promptTracker{lru: list.New(), index: map[string]*list.Element{}}
}

func (t *promptTracker) get(key string) []byte {
	if e, ok := t.index[key]; ok {
		t.lru.MoveToFront(e)
		return e.Value.(*promptBase).body
	}
	return nil
}

func (t *promptTracker) put(key string, body []byte) {
	if e, ok := t.index[key]; ok {
		t.bytes -= len(e.Value.(*promptBase).body)
		t.lru.Remove(e)
		delete(t.index, key)
	}
	if len(body) > promptBaseMaxBytes {
		return
	}
	t.index[key] = t.lru.PushFront(&promptBase{key: key, body: body})
	t.bytes += len(body)
	for t.lru.Len() > promptBaseMaxEntries || t.bytes > promptBaseMaxBytes {
		last := t.lru.Back()
		pb := last.Value.(*promptBase)
		t.bytes -= len(pb.body)
		delete(t.index, pb.key)
		t.lru.Remove(last)
	}
}

// observe compares body with the previous request and remembers it.
func (t *promptTracker) observe(conversation, route, kind string, body []byte) *PromptDiff {
	if t == nil {
		return nil
	}
	routeKey := "route:" + route + "/" + kind
	convKey := "conv:" + route + "/" + conversation
	t.mu.Lock()
	prev, base := t.get(convKey), "conversation"
	if prev == nil {
		prev, base = t.get(routeKey), "route"
	}
	t.put(convKey, body)
	t.put(routeKey, body)
	t.mu.Unlock()
	if prev == nil {
		return &PromptDiff{Base: "none"}
	}
	return diffPrompt(prev, body, base)
}

func diffPrompt(prev, cur []byte, base string) *PromptDiff {
	d := &PromptDiff{Base: base, PrevBytes: int64(len(prev))}
	if bytes.Equal(prev, cur) {
		d.Identical = true
		return d
	}
	off := commonPrefix(prev, cur)
	o := int64(off)
	d.Offset = &o
	// Past the end of the shorter body the longer one decides the path.
	longer := cur
	if off >= len(cur) {
		longer = prev
	}
	d.Path = locatePath(longer, off)
	if po, pp, ok := promptOrderDiff(prev, cur); ok {
		d.PromptPath = pp
		if po >= 0 {
			d.PromptOffset = &po
		}
	}
	return d
}

func commonPrefix(a, b []byte) int {
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	i := 0
	for i < n && a[i] == b[i] {
		i++
	}
	return i
}

type member struct {
	key        string
	start, end int // value range
}

// promptOrder is the usual order chat templates render a request in. The
// true order depends on the template, so this is a hint, not a guarantee.
var promptOrder = []string{"system", "tools", "messages"}

func promptOrderDiff(prev, cur []byte) (int64, string, bool) {
	pm, ok1 := objectMembers(prev, 0)
	cm, ok2 := objectMembers(cur, 0)
	if !ok1 || !ok2 {
		return 0, "", false
	}
	find := func(ms []member, k string) (member, bool) {
		for _, m := range ms {
			if m.key == k {
				return m, true
			}
		}
		return member{}, false
	}
	order := append([]string{}, promptOrder...)
	seen := map[string]bool{}
	for _, k := range promptOrder {
		seen[k] = true
	}
	for _, ms := range [][]member{cm, pm} {
		for _, m := range ms {
			if !seen[m.key] {
				seen[m.key] = true
				order = append(order, m.key)
			}
		}
	}
	for _, k := range order {
		a, okA := find(pm, k)
		b, okB := find(cm, k)
		switch {
		case !okA && !okB:
			continue
		case okA != okB:
			start := -1 // key only in the previous request: no offset in this body
			if okB {
				start = b.start
			}
			return int64(start), pathKey(k), true
		}
		av, bv := prev[a.start:a.end], cur[b.start:b.end]
		if bytes.Equal(av, bv) {
			continue
		}
		sub := commonPrefix(av, bv)
		longer := bv
		if sub >= len(bv) {
			longer = av
		}
		return int64(b.start + sub), pathKey(k) + descend(longer, sub, 2, k), true
	}
	return 0, "", false
}

// knownKeys are the Anthropic request schema's field names. Any other key
// (tool input, tool schema properties) may carry user content and is never
// printed; "input" and "input_schema" values are never entered.
var knownKeys = map[string]bool{
	"model": true, "messages": true, "system": true, "tools": true, "metadata": true,
	"max_tokens": true, "stream": true, "temperature": true, "top_p": true, "top_k": true,
	"tool_choice": true, "thinking": true, "stop_sequences": true, "output_config": true,
	"role": true, "content": true, "type": true, "text": true, "name": true, "id": true,
	"tool_use_id": true, "cache_control": true, "source": true, "description": true,
	"input": true, "input_schema": true, "is_error": true, "signature": true,
	"media_type": true, "data": true, "effort": true, "budget_tokens": true,
}

func pathKey(k string) string {
	if knownKeys[k] {
		return k
	}
	return "*"
}

// locatePath returns the path of the field holding byte off of a request body.
func locatePath(b []byte, off int) string {
	return strings.TrimPrefix(descend(b, off, 1, ""), ".")
}

// descend returns the path suffix (".key" or "[i]" steps) from value v, the
// value of field key, to the field holding byte off of v.
func descend(v []byte, off, depth int, key string) string {
	if depth > pathMaxDepth || len(v) == 0 || key == "input" || key == "input_schema" || (key != "" && !knownKeys[key]) {
		return ""
	}
	switch v[0] {
	case '{':
		ms, ok := objectMembers(v, 0)
		if !ok {
			return ""
		}
		for _, m := range ms {
			if off >= m.start && off < m.end {
				return "." + pathKey(m.key) + descend(v[m.start:m.end], off-m.start, depth+1, m.key)
			}
			if off < m.start {
				break
			}
		}
	case '[':
		els, ok := arrayElements(v)
		if !ok {
			return ""
		}
		for i, e := range els {
			if off < e.end {
				// A gap before element i counts as element i.
				if off < e.start {
					return "[" + strconv.Itoa(i) + "]"
				}
				return "[" + strconv.Itoa(i) + "]" + descend(v[e.start:e.end], off-e.start, depth+1, "")
			}
		}
	}
	return ""
}

func skipWS(b []byte, i int) int {
	for i < len(b) && (b[i] == ' ' || b[i] == '\n' || b[i] == '\t' || b[i] == '\r') {
		i++
	}
	return i
}

// valueEnd returns the index after the JSON value starting at i, or -1.
func valueEnd(b []byte, i int) int {
	if i >= len(b) {
		return -1
	}
	switch b[i] {
	case '"':
		return stringEnd(b, i)
	case '{', '[':
		depth := 0
		for j := i; j < len(b); j++ {
			switch b[j] {
			case '"':
				e := stringEnd(b, j)
				if e < 0 {
					return -1
				}
				j = e - 1
			case '{', '[':
				depth++
			case '}', ']':
				depth--
				if depth == 0 {
					return j + 1
				}
			}
		}
		return -1
	}
	j := i
	for j < len(b) && b[j] != ',' && b[j] != '}' && b[j] != ']' && b[j] != ' ' && b[j] != '\n' && b[j] != '\t' && b[j] != '\r' {
		j++
	}
	return j
}

func stringEnd(b []byte, i int) int {
	for j := i + 1; j < len(b); j++ {
		switch b[j] {
		case '\\':
			j++
		case '"':
			return j + 1
		}
	}
	return -1
}

// objectMembers lists the members of the JSON object at b[i:].
func objectMembers(b []byte, i int) ([]member, bool) {
	i = skipWS(b, i)
	if i >= len(b) || b[i] != '{' {
		return nil, false
	}
	i++
	var out []member
	for {
		i = skipWS(b, i)
		if i >= len(b) {
			return nil, false
		}
		if b[i] == '}' {
			return out, true
		}
		if b[i] == ',' {
			i++
			continue
		}
		if b[i] != '"' {
			return nil, false
		}
		ke := stringEnd(b, i)
		if ke < 0 {
			return nil, false
		}
		key := string(b[i+1 : ke-1])
		i = skipWS(b, ke)
		if i >= len(b) || b[i] != ':' {
			return nil, false
		}
		i = skipWS(b, i+1)
		ve := valueEnd(b, i)
		if ve <= i {
			return nil, false
		}
		out = append(out, member{key: key, start: i, end: ve})
		i = ve
	}
}

func arrayElements(b []byte) ([]member, bool) {
	i := skipWS(b, 0)
	if i >= len(b) || b[i] != '[' {
		return nil, false
	}
	i++
	var out []member
	for {
		i = skipWS(b, i)
		if i >= len(b) {
			return nil, false
		}
		if b[i] == ']' {
			return out, true
		}
		if b[i] == ',' {
			i++
			continue
		}
		ve := valueEnd(b, i)
		if ve <= i {
			return nil, false
		}
		out = append(out, member{start: i, end: ve})
		i = ve
	}
}
