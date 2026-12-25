package placement

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/raketenkater/ggrun/pkg/detect"
)

// Saved layout measurements for the card-subset planner: one JSON file in the
// cache directory. A script outside ggrun measures a layout and adds a record
// with `ggrun layout-result add`; of the records of the same model file, engine
// build and kind of cards that still fit, the planner takes the fastest, or one
// on fewer cards that is about as fast (layoutTieMargin).

// LayoutResultsSchemaVersion is the file's schema. Another version is ignored
// and never overwritten.
const LayoutResultsSchemaVersion = 1

const layoutSplitLayer = "layer"

// layoutSplitModes are the split modes a record may carry. Only the layer split
// can be planned: the memory check has no figure per card for the others.
var layoutSplitModes = []string{layoutSplitLayer, "tensor", "row"}

// The depths a turn is priced at, and that turn: prompt tokens read and tokens
// written.
var layoutTurnDepths = [...]int{30000, 100000}

const (
	layoutTurnPromptTokens = 2000
	layoutTurnDecodeTokens = 500
)

// LayoutCard is one card of a measured layout. Cards match by these properties,
// not by their address: slots change.
type LayoutCard struct {
	Name      string `json:"name"`
	TotalMB   int    `json:"total_mb"`
	LinkGen   int    `json:"link_gen"`
	LinkWidth int    `json:"link_width"`
}

// LayoutRow is the speed at one conversation depth.
type LayoutRow struct {
	Depth     int     `json:"depth"`
	PromptTPS float64 `json:"prompt_tps"`
	DecodeTPS float64 `json:"decode_tps"`
	Repeats   int     `json:"repeats"`
}

// LayoutResult is one measured layout.
type LayoutResult struct {
	Model      string       `json:"model"`  // SpecTargetIdentity of the model file
	Engine     string       `json:"engine"` // identity of the backend build
	SplitMode  string       `json:"split_mode"`
	Cards      []LayoutCard `json:"cards"`       // in split order
	LayerSplit []float64    `json:"layer_split"` // the --tensor-split values, one per card
	KVType     string       `json:"kv_type"`
	BatchSize  int          `json:"batch_size"`
	UBatchSize int          `json:"ubatch_size"`
	Context    int          `json:"context"`
	Workload   string       `json:"workload"`
	Rows       []LayoutRow  `json:"rows"`
	PeakMB     []int        `json:"peak_mb"` // peak memory per card
	Date       string       `json:"date"`    // YYYY-MM-DD or RFC 3339
}

func (r *LayoutResult) validate() error {
	switch {
	case r.Model == "" || r.Engine == "":
		return fmt.Errorf("model and engine identity are required")
	case !slices.Contains(layoutSplitModes, r.SplitMode):
		return fmt.Errorf("split_mode %q is not one of %s", r.SplitMode, strings.Join(layoutSplitModes, ", "))
	case len(r.Cards) == 0:
		return fmt.Errorf("cards are required")
	case len(r.LayerSplit) != len(r.Cards):
		return fmt.Errorf("layer_split has %d values for %d cards", len(r.LayerSplit), len(r.Cards))
	case len(r.PeakMB) != len(r.Cards):
		return fmt.Errorf("peak_mb has %d values for %d cards", len(r.PeakMB), len(r.Cards))
	case r.UBatchSize <= 0 || r.BatchSize < r.UBatchSize:
		return fmt.Errorf("batch_size %d and ubatch_size %d are not a legal pair", r.BatchSize, r.UBatchSize)
	case r.Context <= 0:
		return fmt.Errorf("context is required")
	case strings.TrimSpace(r.Workload) == "":
		return fmt.Errorf("workload is required")
	case len(r.Rows) == 0:
		return fmt.Errorf("rows are required")
	}
	for i, c := range r.Cards {
		if c.Name == "" || c.TotalMB <= 0 || c.LinkGen < 0 || c.LinkWidth < 0 {
			return fmt.Errorf("card %d needs a name, its total_mb and its link", i)
		}
		if share := r.LayerSplit[i]; !(share > 0) || math.IsInf(share, 0) {
			return fmt.Errorf("layer_split value %d must be positive", i)
		}
		if r.PeakMB[i] <= 0 {
			return fmt.Errorf("peak_mb value %d must be positive", i)
		}
	}
	if kv, err := NormalizeKVType(r.KVType); err != nil || kv != r.KVType {
		return fmt.Errorf("kv_type %q is not a cache type", r.KVType)
	}
	seen := map[int]bool{}
	for _, row := range r.Rows {
		if row.Depth <= 0 || row.Repeats <= 0 || !(row.PromptTPS > 0) || !(row.DecodeTPS > 0) || seen[row.Depth] {
			return fmt.Errorf("row at depth %d needs its own positive depth, speeds and repeats", row.Depth)
		}
		seen[row.Depth] = true
	}
	if _, err := time.Parse(time.DateOnly, r.day()); err != nil {
		return fmt.Errorf("date %q is not YYYY-MM-DD or RFC 3339", r.Date)
	}
	return nil
}

// day is the record's calendar date.
func (r *LayoutResult) day() string {
	day, _, _ := strings.Cut(r.Date, "T")
	return day
}

// usable reports whether the planner can choose the record's split mode.
func (r *LayoutResult) usable() bool { return r.SplitMode == layoutSplitLayer }

// turnSeconds is the time of one turn at each reference depth, summed, or 0
// when a depth was not measured. A row counts for a depth within 10 %.
func (r *LayoutResult) turnSeconds() float64 {
	total := 0.0
	for _, depth := range layoutTurnDepths {
		var at *LayoutRow
		for i := range r.Rows {
			off := absInt(r.Rows[i].Depth - depth)
			if off <= depth/10 && (at == nil || off < absInt(at.Depth-depth)) {
				at = &r.Rows[i]
			}
		}
		if at == nil {
			return 0
		}
		total += layoutTurnPromptTokens/at.PromptTPS + layoutTurnDecodeTokens/at.DecodeTPS
	}
	return total
}

// Summary is the record in one line.
func (r *LayoutResult) Summary() string {
	speed := "no turn time: 30k and 100k depth are not both measured"
	if t := r.turnSeconds(); t > 0 {
		speed = fmt.Sprintf("%.0f s for a turn at 30k plus one at 100k", t)
	}
	line := fmt.Sprintf("%s  %s:%d  %s  ctx %d  b %d/%d  %s  model %.12s  engine %.24s",
		r.day(), r.SplitMode, len(r.Cards), r.KVType, r.Context, r.BatchSize, r.UBatchSize, speed, r.Model, r.Engine)
	if !r.usable() {
		line += "  (not usable yet)"
	}
	return line
}

// key tells whether two records measured the same thing.
func (r *LayoutResult) key() string {
	return specHash(r.Model, r.Engine, r.SplitMode, fmt.Sprint(r.Cards), splitCompactKey(r.LayerSplit), r.KVType,
		fmt.Sprint(r.BatchSize, r.UBatchSize, r.Context), r.Workload)
}

// LayoutResultsPath is the results file of a cache directory.
func LayoutResultsPath(cacheDir string) string {
	return filepath.Join(cacheDir, "layout-results.json")
}

// layoutResultsFile keeps every field of the file and of its records, known or
// not.
type layoutResultsFile struct {
	fields  map[string]json.RawMessage
	records []json.RawMessage
	results []LayoutResult
}

func readLayoutResults(path string) (*layoutResultsFile, error) {
	data, err := os.ReadFile(path)
	if errors.Is(err, fs.ErrNotExist) {
		return &layoutResultsFile{fields: map[string]json.RawMessage{}}, nil
	}
	if err != nil {
		return nil, err
	}
	f := &layoutResultsFile{}
	if err := json.Unmarshal(data, &f.fields); err != nil {
		return nil, err
	}
	schema := 0
	if err := json.Unmarshal(f.fields["schema"], &schema); err != nil || schema != LayoutResultsSchemaVersion {
		return nil, fmt.Errorf("schema is not %d", LayoutResultsSchemaVersion)
	}
	if err := json.Unmarshal(f.fields["results"], &f.records); err != nil {
		return nil, fmt.Errorf("results: %w", err)
	}
	f.results = make([]LayoutResult, len(f.records))
	for i, raw := range f.records {
		if err := json.Unmarshal(raw, &f.results[i]); err != nil {
			return nil, fmt.Errorf("record %d: %w", i, err)
		}
		if err := f.results[i].validate(); err != nil {
			return nil, fmt.Errorf("record %d: %w", i, err)
		}
	}
	return f, nil
}

// LoadLayoutResults reads the saved results. A missing file has none; a
// malformed one is an error that names it.
func LoadLayoutResults(cacheDir string) ([]LayoutResult, error) {
	path := LayoutResultsPath(cacheDir)
	f, err := readLayoutResults(path)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return f.results, nil
}

// AddLayoutResult validates one JSON record and stores it with every field it
// has, in place of an earlier record of the same layout.
func AddLayoutResult(cacheDir string, record []byte) (LayoutResult, error) {
	var r LayoutResult
	if err := json.Unmarshal(record, &r); err != nil {
		return r, fmt.Errorf("record: %w", err)
	}
	if err := r.validate(); err != nil {
		return r, fmt.Errorf("record: %w", err)
	}
	path := LayoutResultsPath(cacheDir)
	if err := os.MkdirAll(cacheDir, 0o700); err != nil {
		return r, err
	}
	release, err := acquirePlacementLock(path+".lock", 5*time.Second)
	if err != nil {
		return r, err
	}
	defer release()
	f, err := readLayoutResults(path)
	if err != nil {
		return r, fmt.Errorf("%s is not changed: %w", path, err)
	}
	records := []json.RawMessage{}
	for i := range f.results {
		if f.results[i].key() != r.key() {
			records = append(records, f.records[i])
		}
	}
	records = append(records, bytes.TrimSpace(record))
	if f.fields["results"], err = json.Marshal(records); err != nil {
		return r, err
	}
	f.fields["schema"], _ = json.Marshal(LayoutResultsSchemaVersion)
	data, err := json.MarshalIndent(f.fields, "", "  ")
	if err != nil {
		return r, err
	}
	return r, atomicWriteFile(path, append(data, '\n'), 0o600)
}

func layoutCardOf(g detect.GPU) LayoutCard {
	gen, width := cardLink(g)
	return LayoutCard{Name: g.Name, TotalMB: g.VRAMTotalMB + g.VRAMHeldBackMB, LinkGen: gen, LinkWidth: width}
}

// matchLayoutCards finds a selected card for every measured one, by its
// properties; among equal cards the planner's ranking decides.
func matchLayoutCards(want []LayoutCard, gpus []detect.GPU) ([]int, bool) {
	order := rankCards(gpus)
	devices := make([]int, 0, len(want))
	for _, card := range want {
		i := slices.IndexFunc(order, func(dev int) bool { return layoutCardOf(gpus[dev]) == card })
		if i < 0 {
			return nil, false
		}
		devices = append(devices, order[i])
		order = slices.Delete(order, i, i+1)
	}
	return devices, true
}

// LayoutResultFor is the record of a card-subset plan without its measurements:
// what a measuring script has to fill in are workload, rows, peak_mb and date.
// It is nil for any other plan and for one with experts in RAM, which a record
// cannot state.
func LayoutResultFor(model *ModelProfile, s *Strategy, engine string, gpus []detect.GPU) *LayoutResult {
	if model == nil || s == nil || len(s.Devices) == 0 || s.NCPUMoE > 0 {
		return nil
	}
	view, used := deviceView(s, gpus)
	r := &LayoutResult{
		Model: SpecTargetIdentity(model), Engine: strings.TrimSpace(engine), SplitMode: s.SplitMode,
		LayerSplit: view.TensorSplit, KVType: s.KVType, BatchSize: s.BatchSize, UBatchSize: s.UBatchSize, Context: s.ContextSize,
	}
	for _, g := range used {
		r.Cards = append(r.Cards, layoutCardOf(g))
	}
	return r
}
