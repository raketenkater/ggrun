package claudeauto

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"regexp"
	"strings"
	"sync"
	"testing"
	"time"
)

func pdBody(sys string, tools []string, msgs []string) []byte {
	var tb, mb []string
	for _, t := range tools {
		tb = append(tb, fmt.Sprintf(`{"name":%q,"description":"d","input_schema":{"type":"object"}}`, t))
	}
	for _, m := range msgs {
		mb = append(mb, fmt.Sprintf(`{"role":"user","content":[{"type":"text","text":%q}]}`, m))
	}
	return []byte(fmt.Sprintf(`{"model":"m","messages":[%s],"system":[{"type":"text","text":%q}],"tools":[%s],"max_tokens":9}`,
		strings.Join(mb, ","), sys, strings.Join(tb, ",")))
}

func TestPromptDiffOffsetAndPath(t *testing.T) {
	base := pdBody("sys", []string{"a", "b"}, []string{"one", "two"})
	cases := []struct {
		name       string
		cur        []byte
		path       string
		promptPath string
	}{
		{"system", pdBody("SYS", []string{"a", "b"}, []string{"one", "two"}), "system[0].text", "system[0].text"},
		{"tool", pdBody("sys", []string{"a", "X"}, []string{"one", "two"}), "tools[1].name", "tools[1].name"},
		{"message", pdBody("sys", []string{"a", "b"}, []string{"one", "TWO"}), "messages[1].content[0].text", "messages[1].content[0].text"},
		{"appended", pdBody("sys", []string{"a", "b"}, []string{"one", "two", "three"}), "messages[2]", "messages[2]"},
		{"tools reordered", pdBody("sys", []string{"b", "a"}, []string{"one", "two"}), "tools[0].name", "tools[0].name"},
		{"shorter", pdBody("sys", []string{"a", "b"}, []string{"one"}), "messages", "messages"}, // the array ended early
	}
	for _, c := range cases {
		d := diffPrompt(base, c.cur, "conversation")
		if d.Offset == nil || d.Identical {
			t.Fatalf("%s: no diff: %+v", c.name, d)
		}
		if want := int64(commonPrefix(base, c.cur)); *d.Offset != want {
			t.Errorf("%s: offset %d want %d", c.name, *d.Offset, want)
		}
		if d.Path != c.path {
			t.Errorf("%s: path %q want %q", c.name, d.Path, c.path)
		}
		if d.PromptPath != c.promptPath {
			t.Errorf("%s: prompt path %q want %q", c.name, d.PromptPath, c.promptPath)
		}
		t.Logf("%s: %+v", c.name, *d.Offset)
	}
}

// The JSON key order differs from prompt order: messages come first in the
// body, but a tool change is what the backend sees first.
func TestPromptDiffPromptOrder(t *testing.T) {
	a := pdBody("sys", []string{"a"}, []string{"one"})
	b := pdBody("sys", []string{"A"}, []string{"ONE"})
	d := diffPrompt(a, b, "route")
	if d.Path != "messages[0].content[0].text" || d.PromptPath != "tools[0].name" || d.PromptOffset == nil {
		t.Fatalf("path %q prompt path %q", d.Path, d.PromptPath)
	}
}

func TestPromptDiffIdenticalAndFirst(t *testing.T) {
	tr := newPromptTracker()
	b := pdBody("s", []string{"a"}, []string{"m"})
	if d := tr.observe("c1", "main", "", b); d.Base != "none" {
		t.Fatalf("first: %+v", d)
	}
	if d := tr.observe("c1", "main", "", b); d.Base != "conversation" || !d.Identical || d.Offset != nil {
		t.Fatalf("identical: %+v", d)
	}
	// New conversation key (system changed) falls back to the route's last body.
	d := tr.observe("c2", "main", "", pdBody("S", []string{"a"}, []string{"m"}))
	if d.Base != "route" || d.Path != "system[0].text" {
		t.Fatalf("route fallback: %+v", d)
	}
}

func TestPromptDiffNoContentAndNoSchemaLeak(t *testing.T) {
	secret := "SECRET-PROMPT-TEXT"
	toolKey := "secretToolPropName"
	mk := func(msg string) []byte {
		return []byte(fmt.Sprintf(`{"messages":[{"role":"user","content":[{"type":"tool_use","name":"x","input":{%q:%q}}]}],"tools":[{"name":"t","input_schema":{"properties":{%q:{}}}}]}`, toolKey, msg, toolKey))
	}
	d := diffPrompt(mk(secret+"1"), mk(secret+"2"), "conversation")
	rec := RequestRecord{}
	rec.applyDiff(d)
	line, _ := json.Marshal(rec)
	for _, bad := range []string{secret, toolKey} {
		if bytes.Contains(line, []byte(bad)) {
			t.Fatalf("log line leaks %q: %s", bad, line)
		}
	}
	if d.Path != "messages[0].content[0].input" {
		t.Fatalf("path %q", d.Path)
	}
	t.Logf("line: %s", line)
}

func TestPromptTrackerBounded(t *testing.T) {
	tr := newPromptTracker()
	for i := 0; i < 100; i++ {
		tr.observe(fmt.Sprint("c", i), "main", "", pdBody("s", []string{"a"}, []string{fmt.Sprint(i)}))
	}
	if tr.lru.Len() > promptBaseMaxEntries || len(tr.index) != tr.lru.Len() {
		t.Fatalf("entries %d index %d", tr.lru.Len(), len(tr.index))
	}
	big := bytes.Repeat([]byte("x"), promptBaseMaxBytes+1)
	tr.observe("big", "main", "", big)
	if tr.bytes > promptBaseMaxBytes {
		t.Fatalf("bytes %d", tr.bytes)
	}
}

func TestPromptTrackerConcurrent(t *testing.T) {
	tr := newPromptTracker()
	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func(g int) {
			defer wg.Done()
			for i := 0; i < 200; i++ {
				tr.observe(fmt.Sprint("c", g), "main", "", pdBody("s", []string{"a"}, []string{fmt.Sprint(i)}))
			}
		}(g)
	}
	wg.Wait()
}

func TestPromptDiffInRecordLine(t *testing.T) {
	r := &Router{}
	path := t.TempDir() + "/m.jsonl"
	if err := r.EnableMetrics(path); err != nil {
		t.Fatal(err)
	}
	r.record(routeMain, pdBody("s", nil, []string{"a"}), time.Now(), 0, nil, recordMeta{})
	r.record(routeMain, pdBody("s", nil, []string{"b"}), time.Now(), 0, nil, recordMeta{})
	_ = r.metrics.close()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	data := string(raw)
	lines := strings.Split(strings.TrimSpace(data), "\n")
	if len(lines) != 2 || !strings.Contains(lines[0], `"diff_base":"none"`) || !strings.Contains(lines[1], `"diff_path":"messages[0].content[0].text"`) {
		t.Fatalf("lines: %v", lines)
	}
	t.Log(lines[1])
}

func TestPromptDiffMalformedBodiesReturn(t *testing.T) {
	good := pdBody("s", []string{"a"}, []string{"m"})
	bad := []string{`{"messages":[}}`, `{"messages":[1,}`, `{"messages":[`, `{"a":}`, `{"messages":[{"content":[}]}`, `[[[[`, `{"x":"unterminated`, ``, `}}}}`, `{"messages":[1]]]}`}
	for _, b := range bad {
		for _, pair := range [][2][]byte{{good, []byte(b)}, {[]byte(b), good}, {[]byte(`{"messages":[1]}`), []byte(b)}} {
			done := make(chan struct{})
			go func() { diffPrompt(pair[0], pair[1], "conversation"); close(done) }()
			select {
			case <-done:
			case <-time.After(3 * time.Second):
				t.Fatalf("diffPrompt hangs on %q", b)
			}
		}
	}
}

func FuzzDiffPrompt(f *testing.F) {
	f.Add([]byte(`{"messages":[1]}`), []byte(`{"messages":[}}`))
	f.Add(pdBody("s", []string{"a"}, []string{"m"}), pdBody("S", []string{"a"}, []string{"m", "n"}))
	pathOK := regexp.MustCompile(`^([a-z_]+|\*)?((\.([a-z_]+|\*))|(\[[0-9]+\]))*$`)
	f.Fuzz(func(t *testing.T, a, b []byte) {
		d := diffPrompt(a, b, "conversation")
		for _, p := range []string{d.Path, d.PromptPath} {
			if !pathOK.MatchString(p) {
				t.Fatalf("path %q is not schema names and indexes only", p)
			}
		}
		for _, o := range []*int64{d.Offset, d.PromptOffset} {
			if o != nil && (*o < 0 || *o > int64(len(a)+len(b))) {
				t.Fatalf("offset %d outside the bodies", *o)
			}
		}
	})
}

// system comes before tools in the order used for the second path.
func TestPromptDiffOrderSystemBeforeTools(t *testing.T) {
	d := diffPrompt(pdBody("a", []string{"x"}, []string{"m"}), pdBody("b", []string{"y"}, []string{"m"}), "conversation")
	if d.PromptPath != "system[0].text" {
		t.Fatalf("prompt path %q", d.PromptPath)
	}
}

// A key present only in the previous request has no offset in this body.
func TestPromptDiffKeyOnlyInPrevious(t *testing.T) {
	d := diffPrompt([]byte(`{"system":"s","messages":[]}`), []byte(`{"messages":[]}`), "conversation")
	if d.PromptPath != "system" || d.PromptOffset != nil {
		t.Fatalf("%+v", d)
	}
}
