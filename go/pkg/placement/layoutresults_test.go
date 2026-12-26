package placement

import (
	"encoding/json"
	"os"
	"strings"
	"testing"
)

func layoutTestRecord(change func(map[string]any)) []byte {
	card := map[string]any{"name": "AMD Test Card", "total_mb": 32752, "link_gen": 3, "link_width": 8}
	record := map[string]any{
		"model": "m", "engine": "e", "split_mode": "layer", "cards": []any{card, card}, "layer_split": []float64{24.5, 24.5},
		"kv_type": "q8_0", "batch_size": 2048, "ubatch_size": 512, "context": 204800, "workload": "chat",
		"rows": []any{
			map[string]any{"depth": 30000, "prompt_tps": 400, "decode_tps": 25, "repeats": 3},
			map[string]any{"depth": 98000, "prompt_tps": 200, "decode_tps": 12.5, "repeats": 3},
		},
		"peak_mb": []int{30000, 31000}, "date": "2026-01-02T10:00:00Z", "note": "kept",
	}
	if change != nil {
		change(record)
	}
	data, _ := json.Marshal(record)
	return data
}

func TestLayoutResultsKeepWhatTheyDoNotKnow(t *testing.T) {
	dir := t.TempDir()
	if results, err := LoadLayoutResults(dir); err != nil || len(results) != 0 {
		t.Fatalf("no file: %v %v", results, err)
	}
	if _, err := AddLayoutResult(dir, layoutTestRecord(nil)); err != nil {
		t.Fatal(err)
	}
	path := LayoutResultsPath(dir)
	data, _ := os.ReadFile(path)
	if err := os.WriteFile(path, []byte(strings.Replace(string(data), `"schema"`, `"owner": "bench", "schema"`, 1)), 0o600); err != nil {
		t.Fatal(err)
	}
	// Another context is another layout; the same one is replaced.
	for _, change := range []func(map[string]any){
		func(r map[string]any) { r["context"] = 262144 },
		func(r map[string]any) { r["date"] = "2026-02-03"; r["note"] = "newer" },
	} {
		if _, err := AddLayoutResult(dir, layoutTestRecord(change)); err != nil {
			t.Fatal(err)
		}
	}
	results, err := LoadLayoutResults(dir)
	if err != nil || len(results) != 2 || results[1].day() != "2026-02-03" {
		t.Fatalf("results %+v: %v", results, err)
	}
	// 2000/400 + 500/25 + 2000/200 + 500/12.5
	if got := results[0].turnSeconds(); got != 75 {
		t.Fatalf("turn time %v", got)
	}
	data, _ = os.ReadFile(path)
	for _, want := range []string{`"owner": "bench"`, `"note": "kept"`, `"note": "newer"`} {
		if !strings.Contains(string(data), want) {
			t.Errorf("%s is gone:\n%s", want, data)
		}
	}
}

func TestLayoutResultsRefuseBadRecordsAndFiles(t *testing.T) {
	dir := t.TempDir()
	for name, change := range map[string]func(map[string]any){
		"no model":          func(r map[string]any) { delete(r, "model") },
		"no engine":         func(r map[string]any) { r["engine"] = "" },
		"split mode":        func(r map[string]any) { r["split_mode"] = "graph" },
		"split length":      func(r map[string]any) { r["layer_split"] = []float64{1} },
		"split value":       func(r map[string]any) { r["layer_split"] = []float64{1, 0} },
		"peak length":       func(r map[string]any) { r["peak_mb"] = []int{1} },
		"KV type":           func(r map[string]any) { r["kv_type"] = "q9" },
		"batch pair":        func(r map[string]any) { r["batch_size"] = 256 },
		"speed":             func(r map[string]any) { r["rows"].([]any)[0].(map[string]any)["decode_tps"] = 0 },
		"depth named twice": func(r map[string]any) { r["rows"].([]any)[1].(map[string]any)["depth"] = 30000 },
		"date":              func(r map[string]any) { r["date"] = "yesterday" },
		"wrong type":        func(r map[string]any) { r["context"] = "big" },
	} {
		if _, err := AddLayoutResult(dir, layoutTestRecord(change)); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	if _, err := os.Stat(LayoutResultsPath(dir)); !os.IsNotExist(err) {
		t.Fatalf("a refused record made a file: %v", err)
	}
	for name, content := range map[string]string{
		"not JSON": "{", "newer schema": `{"schema": 2, "results": []}`, "bad record": `{"schema": 1, "results": [{"model": "m"}]}`, "no results": `{"schema": 1}`,
	} {
		if err := os.WriteFile(LayoutResultsPath(dir), []byte(content), 0o600); err != nil {
			t.Fatal(err)
		}
		if _, err := LoadLayoutResults(dir); err == nil || strings.Contains(err.Error(), "\n") || !strings.Contains(err.Error(), "layout-results.json") {
			t.Errorf("%s: %v", name, err)
		}
		if _, err := AddLayoutResult(dir, layoutTestRecord(nil)); err == nil {
			t.Errorf("%s: written over", name)
		}
		if data, _ := os.ReadFile(LayoutResultsPath(dir)); string(data) != content {
			t.Errorf("%s: changed to %s", name, data)
		}
	}
}

// A record without both depths, for another model, build or kind of card never
// competes; the fastest of the rest that still fits wins, or the one on the
// fewest cards among those at most 3 % slower than it.
func TestCardSubsetChoosesTheFastestResultThatFits(t *testing.T) {
	model, caps := subsetTestModel(48, 1200), subsetTestCaps(8, 8, 8, 4, 16)
	result := func(split []float64, decodeTPS float64, widths ...int) LayoutResult {
		r := LayoutResult{Model: SpecTargetIdentity(model), Engine: "engine-a", SplitMode: "layer", LayerSplit: split, KVType: "q8_0",
			BatchSize: 2048, UBatchSize: 512, Context: 204800, Workload: "chat", Date: "2026-01-02",
			Rows: []LayoutRow{{Depth: 30000, PromptTPS: 400, DecodeTPS: decodeTPS, Repeats: 1}, {Depth: 100000, PromptTPS: 200, DecodeTPS: decodeTPS, Repeats: 1}}}
		for _, width := range widths {
			r.Cards = append(r.Cards, LayoutCard{Name: "AMD Test Card", TotalMB: 32752, LinkGen: 3, LinkWidth: width})
			r.PeakMB = append(r.PeakMB, 30000)
		}
		return r
	}
	three := result([]float64{16.5, 16, 16.5}, 20, 8, 8, 4)
	four := result([]float64{12.5, 12, 12, 12.5}, 25, 16, 8, 8, 8)
	with := func(r LayoutResult, change func(*LayoutResult)) LayoutResult { change(&r); return r }
	// The same layout with another turn time: 15 s of prompt, the rest decode.
	in := func(seconds float64, r LayoutResult) LayoutResult {
		r.Rows = result(nil, 1000/(seconds-15)).Rows
		return r
	}
	two := result([]float64{24.5, 24.5}, 20, 16, 8) // does not fit
	otherThree := result([]float64{16.5, 16, 16.5}, 20, 16, 8, 8)
	five := result([]float64{10.5, 10, 10, 10, 8.5}, 20, 16, 8, 8, 8, 4)
	const plain, tie = " s for a turn at 30k plus one at 100k depth; ", "depth, within 3% of the fastest that fits, on fewer cards; "
	for name, c := range map[string]struct {
		results []LayoutResult
		change  func(*Options)
		want    string // the devices
		note    string
	}{
		"fastest":             {results: []LayoutResult{three, four}, want: "[4 0 1 2]", note: "saved result of 2026-01-02"},
		"the other order":     {results: []LayoutResult{four, three}, want: "[4 0 1 2]", note: "saved result"},
		"only the slower":     {results: []LayoutResult{three}, want: "[0 1 3]", note: "saved result"},
		"fastest unfit":       {results: []LayoutResult{three, result([]float64{24.5, 24.5}, 90, 16, 8)}, want: "[0 1 3]", note: "saved result"},
		"cut unfit":           {results: []LayoutResult{with(three, func(r *LayoutResult) { r.LayerSplit = []float64{30.5, 9, 9.5} })}, want: "[0 1 4]", note: "fewest cards"},
		"one depth":           {results: []LayoutResult{with(four, func(r *LayoutResult) { r.Rows = r.Rows[:1] })}, want: "[0 1 4]", note: "fewest cards"},
		"another model":       {results: []LayoutResult{with(four, func(r *LayoutResult) { r.Model = "x" })}, want: "[0 1 4]", note: "fewest cards"},
		"another build":       {results: []LayoutResult{with(four, func(r *LayoutResult) { r.Engine = "engine-b" })}, want: "[0 1 4]", note: "fewest cards"},
		"another link":        {results: []LayoutResult{result([]float64{16.5, 16, 16.5}, 20, 16, 16, 8)}, want: "[0 1 4]", note: "fewest cards"},
		"another KV type":     {results: []LayoutResult{with(four, func(r *LayoutResult) { r.KVType = "f16" })}, want: "[0 1 4]", note: "best links first; the saved result of 2026-01-02 does not count, it was measured with -b 2048 -ub 512 and cache type f16; "},
		"tensor":              {results: []LayoutResult{with(four, func(r *LayoutResult) { r.SplitMode = "tensor" })}, want: "[0 1 4]", note: "tensor-split result of 2026-01-02 is not usable yet"},
		"restricted":          {results: []LayoutResult{three, four}, change: func(o *Options) { o.CardSubset.Mode, o.CardSubset.Cards = "layer", 3 }, want: "[0 1 3]", note: "saved result"},
		"typed microbatch":    {results: []LayoutResult{four}, change: func(o *Options) { o.UBatchSize, o.UBatchSizeExplicit = 256, true }, want: "[0 1 4]", note: "best links first; the saved result of 2026-01-02 does not count, it was measured with -b 2048 -ub 512 and cache type q8_0; "},
		"measurements unread": {results: []LayoutResult{four}, change: func(o *Options) { o.SkipCachedConfig = true }, want: "[0 1 4]", note: "fewest cards"},
		"tie":                 {results: []LayoutResult{in(100, four), in(100.1, three)}, want: "[0 1 3]", note: "100 s for a turn at 30k plus one at 100k " + tie},
		"just inside":         {results: []LayoutResult{in(102.9, three), in(100, four)}, want: "[0 1 3]", note: tie},
		"just outside":        {results: []LayoutResult{in(103.1, three), in(100, four)}, want: "[4 0 1 2]", note: plain},
		"fewer cards faster":  {results: []LayoutResult{in(101, four), in(100, three)}, want: "[0 1 3]", note: plain},
		"no drift in a chain": {results: []LayoutResult{in(100, five), in(102, four), in(104, three)}, want: "[4 0 1 2]", note: tie},
		"unfit is no measure": {results: []LayoutResult{in(98, two), in(100, four), in(102, three)}, want: "[0 1 3]", note: tie},
		"mismatch no measure": {results: []LayoutResult{with(in(96, four), func(r *LayoutResult) { r.KVType = "f16" }), in(100, three)}, want: "[0 1 3]", note: plain},
		"unfit in the margin": {results: []LayoutResult{in(100, four), in(101, two)}, want: "[4 0 1 2]", note: plain},
		"equal card counts":   {results: []LayoutResult{in(102, three), in(101, otherThree), in(100, four)}, want: "[4 0 1]", note: "101 s for a turn at 30k plus one at 100k " + tie},
		"restricted tie":      {results: []LayoutResult{in(100, four), in(101, three)}, change: func(o *Options) { o.CardSubset.Mode, o.CardSubset.Cards = "layer", 4 }, want: "[4 0 1 2]", note: plain},
	} {
		t.Run(name, func(t *testing.T) {
			opts := subsetTestOptions(t)
			opts.CardSubset.Results = c.results
			if c.change != nil {
				c.change(&opts)
			}
			s := mustCompute(t, caps, model, opts)
			got, _ := json.Marshal(s.Devices)
			if strings.ReplaceAll(string(got), ",", " ") != c.want || !strings.Contains(s.LayoutNote, c.note) {
				t.Fatalf("devices %s, want %s; note %q", got, c.want, s.LayoutNote)
			}
		})
	}

	// The template of a plan, once measured, is matched on the next launch.
	opts := subsetTestOptions(t)
	s := mustCompute(t, caps, model, opts)
	template := LayoutResultFor(model, s, "engine-a", caps.GPUs)
	template.Workload, template.Rows, template.PeakMB, template.Date = "chat", three.Rows, []int{1, 1, 1}, "2026-01-02"
	record, _ := json.Marshal(template)
	if _, err := AddLayoutResult(opts.CacheDir, record); err != nil {
		t.Fatal(err)
	}
	opts.CardSubset.Results, _ = LoadLayoutResults(opts.CacheDir)
	if again := mustCompute(t, caps, model, opts); !strings.Contains(again.LayoutNote, "saved result") || strings.Join(again.SplitArgs(), " ") != strings.Join(s.SplitArgs(), " ") {
		t.Fatalf("%q: %v, planned %v", again.LayoutNote, again.SplitArgs(), s.SplitArgs())
	}
}
