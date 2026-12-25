package placement

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/raketenkater/ggrun/pkg/detect"
)

// A chosen mode that is never tried has a reason in words; one without a reason
// is tried.
func TestSpecLeftOutNamesWhatIsNeverTried(t *testing.T) {
	cards, none := &detect.Capabilities{GPUs: []detect.GPU{{VRAMTotalMB: 24576}}}, &detect.Capabilities{}
	const noGPU, forced, noNgram = "it needs a GPU", "for a MoE model --force-spec-moe must allow it", "this backend has no n-gram drafting"
	for _, c := range []struct {
		mode, help string
		caps       *detect.Capabilities
		moe, force bool
		want       string
	}{
		{"off", "", none, true, false, ""},
		{"auto", "", none, true, false, ""},
		{"ngram", "ngram-map-k", none, false, false, noGPU},
		{"mtp", "draft-mtp", none, false, false, noGPU},
		{"mtp", "draft-mtp", cards, true, false, ""},
		{"dflash", "draft-dflash", cards, true, false, ""},
		{"draft", "", cards, true, false, forced},
		{"eagle3", "eagle3", cards, true, false, forced},
		{"ngram", "ngram-map-k", cards, true, false, forced},
		{"ngram", "ngram-map-k", cards, true, true, ""},
		{"ngram", "ngram-map-k", cards, false, false, ""},
		{"ngram-k4v", "ngram-map-k4v", cards, false, false, ""},
		{"ngram", "ngram-mod", cards, false, false, ""},
		{"ngram-mod", "draft-mtp", cards, false, false, noNgram},
		{"ngram", "", cards, false, false, ""},
	} {
		target := &ModelProfile{Path: filepath.Join(t.TempDir(), "m.gguf"), IsMoE: c.moe}
		opts := Options{SpecMode: c.mode, BackendTag: "llama", BackendHelp: c.help, ForceSpecMoE: c.force}
		if got := SpecLeftOut(target, c.caps, opts); got != c.want {
			t.Errorf("%+v: %q", c, got)
		}
		if c.want == "" && !isNgramMode(c.mode) {
			continue // a try looks for files
		}
		if tried := ComputeDraft(target, c.caps, opts).Type != DraftNone; tried != (c.want == "") {
			t.Errorf("%+v: tried %v", c, tried)
		}
	}
}

func TestSpecPerformanceProfileRoundTripAndExactScope(t *testing.T) {
	dir := t.TempDir()
	companion := filepath.Join(dir, "mtp.gguf")
	if err := os.WriteFile(companion, []byte("GGUF-test"), 0o600); err != nil {
		t.Fatal(err)
	}
	target := &ModelProfile{
		Path: "model.gguf", SizeBytes: 1234, TotalSizeMB: 1, ModelArch: "qwen35",
		NumLayers: 33, EmbeddingLength: 2560, VocabSize: 248320,
		TokenizerHash: "abc", NextNPredictLayers: 1, ContextSize: 262144,
	}
	caps := &detect.Capabilities{GPUs: []detect.GPU{{Index: 0, Name: "RTX", VRAMTotalMB: 24576}}}
	opts := Options{CacheDir: dir, ContextSize: 262144, Parallel: 4, BackendIdentity: "llama-commit-a", SamplingProfile: "default"}
	scope := NewSpecProfileScope(target, caps, opts, "mtp", companion)
	profile := SpecPerformanceProfile{
		Scope: scope, LaunchIdentity: "test-launch", DraftMax: 2, BaselineTPS: 100, SpeculativeTPS: 112, ImprovementPct: 12, WallImprovementPct: 9,
		PromptCases: 9, RepeatedRounds: 3, MaxPromptTokens: 60000,
		CorrectnessPassed: true, StabilityPassed: true, ParallelLoadPassed: true, Complete: true,
	}
	path, err := SaveSpecPerformanceProfile(dir, profile)
	if err != nil {
		t.Fatal(err)
	}
	loaded, err := LoadSpecPerformanceProfile(dir, scope)
	if err != nil {
		t.Fatal(err)
	}
	if ok, reason := loaded.AutoEligible(); !ok {
		t.Fatalf("eligible profile rejected: %s", reason)
	}
	if path != SpecProfilePath(dir, scope) || loaded.ScopeKey != scope.Key() {
		t.Fatalf("profile key/path mismatch: path=%s key=%s", path, loaded.ScopeKey)
	}

	changed := scope
	changed.BackendIdentity = "llama-commit-b"
	if _, err := LoadSpecPerformanceProfile(dir, changed); err == nil {
		t.Fatal("backend change must invalidate the performance profile")
	}
}

func TestSpecPerformanceProfileEligibilityGates(t *testing.T) {
	base := SpecPerformanceProfile{
		Scope: SpecProfileScope{ContextSize: 1048576, Parallel: 4}, LaunchIdentity: "test-launch", DraftMax: 2,
		BaselineTPS: 100, SpeculativeTPS: 103, ImprovementPct: 3, WallImprovementPct: 3,
		PromptCases: 9, RepeatedRounds: 2, MaxPromptTokens: 60000,
		CorrectnessPassed: true, StabilityPassed: true, ParallelLoadPassed: true, Complete: true,
	}
	if ok, reason := base.AutoEligible(); !ok {
		t.Fatalf("valid profile rejected: %s", reason)
	}
	short := base
	short.MaxPromptTokens = 4096
	if ok, _ := short.AutoEligible(); ok {
		t.Fatal("1M profile without a 60k request must be rejected")
	}
	noisy := base
	noisy.ImprovementPct = 1
	if ok, _ := noisy.AutoEligible(); ok {
		t.Fatal("gain below the noise floor must be rejected")
	}
	serialOnly := base
	serialOnly.ParallelLoadPassed = false
	if ok, _ := serialOnly.AutoEligible(); ok {
		t.Fatal("parallel profile without load validation must be rejected")
	}
}

func TestSpecPerformanceProfileLongContextGateUsesPerSlotCapacity(t *testing.T) {
	profile := SpecPerformanceProfile{
		Scope: SpecProfileScope{ContextSize: 131072, Parallel: 4}, LaunchIdentity: "test-launch", DraftMax: 2,
		BaselineTPS: 100, SpeculativeTPS: 103, ImprovementPct: 3, WallImprovementPct: 3,
		PromptCases: 9, RepeatedRounds: 2, MaxPromptTokens: 32000,
		CorrectnessPassed: true, StabilityPassed: true, ParallelLoadPassed: true, Complete: true,
	}
	if ok, reason := profile.AutoEligible(); !ok {
		t.Fatalf("unexpected per-slot long-context rejection: %s", reason)
	}

	profile.Scope.ContextSize = 262144 // 65k per slot, so a 60k proof is required.
	if ok, _ := profile.AutoEligible(); ok {
		t.Fatal("missing 60k proof accepted when a slot has enough capacity")
	}
}

func TestSpecProfileScopeTracksGPUSetAndEveryShard(t *testing.T) {
	dir := t.TempDir()
	first := filepath.Join(dir, "model-00001-of-00002.gguf")
	second := filepath.Join(dir, "model-00002-of-00002.gguf")
	if err := os.WriteFile(first, []byte("one"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(second, []byte("two"), 0o600); err != nil {
		t.Fatal(err)
	}
	model := &ModelProfile{Path: first, SizeBytes: 6, ModelArch: "test"}
	caps := &detect.Capabilities{GPUs: []detect.GPU{{Index: 0, Name: "A", VRAMTotalMB: 100}, {Index: 1, Name: "B", VRAMTotalMB: 200}}}
	a := NewSpecProfileScope(model, caps, Options{GPUs: []int{1, 0}}, "mtp", "")
	b := NewSpecProfileScope(model, caps, Options{GPUs: []int{0, 1}}, "mtp", "")
	if a.GPUSet != "0,1" || a.Key() != b.Key() {
		t.Fatalf("GPU set is not canonical: %#v / %#v", a, b)
	}
	if err := os.WriteFile(second, []byte("changed-size"), 0o600); err != nil {
		t.Fatal(err)
	}
	c := NewSpecProfileScope(model, caps, Options{GPUs: []int{0, 1}}, "mtp", "")
	if c.TargetIdentity == a.TargetIdentity || c.Key() == a.Key() {
		t.Fatal("changing a non-primary shard did not invalidate the profile")
	}
}

func TestSpecProfileScopeTracksThreadsCacheRAMAndSpecKnobs(t *testing.T) {
	target := &ModelProfile{
		Path: "model.gguf", SizeBytes: 1234, TotalSizeMB: 1, ModelArch: "qwen35",
		NumLayers: 33, EmbeddingLength: 2560, VocabSize: 248320,
		TokenizerHash: "abc", NextNPredictLayers: 1, ContextSize: 262144,
	}
	caps := &detect.Capabilities{GPUs: []detect.GPU{{Index: 0, Name: "RTX", VRAMTotalMB: 24576}}}
	base := NewSpecProfileScope(target, caps, Options{SpecMode: "auto", ContextSize: 262144}, "mtp", "")
	flip := func(mut func(*Options)) SpecProfileScope {
		opts := Options{SpecMode: "auto", ContextSize: 262144}
		mut(&opts)
		return NewSpecProfileScope(target, caps, opts, "mtp", "")
	}
	if got := flip(func(o *Options) { o.Threads = 8 }); got.Key() == base.Key() {
		t.Fatal("changing --threads did not invalidate the spec profile scope")
	}
	if got := flip(func(o *Options) { o.CacheRAMMB = 16384 }); got.Key() == base.Key() {
		t.Fatal("changing --cache-ram did not invalidate the spec profile scope")
	}
	if got := flip(func(o *Options) { o.ForceSpecMoE = true }); got.Key() == base.Key() {
		t.Fatal("changing --force-spec-moe did not invalidate the spec profile scope")
	}
	if got := NewSpecProfileScope(target, caps, Options{SpecMode: "auto", ContextSize: 262144}, "dflash", ""); got.Key() == base.Key() {
		t.Fatal("changing the tested kind did not invalidate the scope")
	}

	// The reconciliation property: a profile saved by spec-test (kind "mtp",
	// SpecMode normalized from kind) and one validated by Auto (opts.SpecMode
	// "auto", kind "mtp") must share a key, or Auto could never consume a
	// profile saved by spec-test.
	a := NewSpecProfileScope(target, caps, Options{SpecMode: "auto", ContextSize: 262144, Threads: 8}, "mtp", "")
	b := NewSpecProfileScope(target, caps, Options{SpecMode: "mtp", ContextSize: 262144, Threads: 8}, "mtp", "")
	if a.Key() != b.Key() {
		t.Fatal("spec-test-saved and Auto-validated scopes for the same launch differ")
	}
	if a.SpecMode != b.SpecMode {
		t.Fatalf("SpecMode normalized inconsistently: %q vs %q", a.SpecMode, b.SpecMode)
	}
}

// The hardware identity scopes BOTH the speculative profile and the calibration
// decision key, so it gates reuse of a whole admission-shaping argv.
//
// Two stability properties, both of which this key got wrong before:
//
//  1. It hashed gpu.BandwidthMBps — a measured value that drifts by single-digit
//     MB/s between two `ggrun detect` runs on unchanged hardware — so a
//     re-measurement orphaned records that were still correct. Covered by
//     TestHardwareIdentitySurvivesABandwidthRemeasurement.
//  2. It hashed g.Index, a slot ordinal assigned by sorting on PCIBusID
//     (detect.go:185-189), so a reseat or a driver reload re-orphaned the same
//     records for no information gained. Covered below.
//
// The identity must survive both while still separating genuinely different
// machines.
// the same two things gpuIdentityHash does: a re-measured link, and a card moving
// to a different slot. The bandwidth half is covered above; this is the slot half.
//
// g.Index is assigned by sorting on PCIBusID, so it is a function of a field the
// identity already keeps. Including it meant a reseat, a driver reload, or a
// machine that enumerates in another order re-orphaned the record.
func TestHardwareIdentitySurvivesACardMovingSlots(t *testing.T) {
	mk := func() *detect.Capabilities {
		return &detect.Capabilities{
			OS: "linux", Arch: "amd64",
			GPUs: []detect.GPU{
				{Index: 0, Name: "NVIDIA GeForce RTX 4070", VRAMTotalMB: 12282, Driver: "580",
					ComputeCap: "8.9", PCIBusID: "00000000:17:00.0", PCIGen: 3, PCILanes: 16},
				{Index: 1, Name: "NVIDIA GeForce RTX 3090 Ti", VRAMTotalMB: 24564, Driver: "580",
					ComputeCap: "8.6", PCIBusID: "00000000:65:00.0", PCIGen: 3, PCILanes: 16},
			},
			CPU: detect.CPUInfo{Model: "i9-10940X", Cores: 14, Threads: 28},
			RAM: detect.RAMInfo{TotalMB: 217096},
		}
	}
	base := mk()
	// Same two cards, detected in the opposite order, renumbered as detect would.
	reordered := mk()
	reordered.GPUs[0], reordered.GPUs[1] = reordered.GPUs[1], reordered.GPUs[0]
	for i := range reordered.GPUs {
		reordered.GPUs[i].Index = i
	}

	if SpecHardwareIdentity(base) != SpecHardwareIdentity(reordered) {
		t.Error("rescanning the same cards in a different order changed the " +
			"hardware identity: a calibration decision or spec profile would be " +
			"orphaned by a reseat")
	}
	// A genuinely different machine must still separate.
	other := mk()
	other.GPUs[0].VRAMTotalMB = 8192
	if SpecHardwareIdentity(base) == SpecHardwareIdentity(other) {
		t.Error("a capacity change did not change the hardware identity")
	}
}

func TestHardwareIdentitySurvivesABandwidthRemeasurement(t *testing.T) {
	caps := func(bw int) *detect.Capabilities {
		return &detect.Capabilities{
			OS: "linux", Arch: "amd64",
			GPUs: []detect.GPU{{
				Index: 0, Name: "NVIDIA GeForce RTX 4070", VRAMTotalMB: 12282,
				Driver: "580", ComputeCap: "8.9", PCIBusID: "00000000:17:00.0",
				PCIGen: 3, PCILanes: 16, BandwidthMBps: bw,
			}},
			CPU: detect.CPUInfo{Model: "i9-10940X", Cores: 14, Threads: 28},
			RAM: detect.RAMInfo{TotalMB: 217096},
		}
	}
	// Observed spread between two detect runs on this rig.
	if a, b := SpecHardwareIdentity(caps(12190)), SpecHardwareIdentity(caps(12192)); a != b {
		t.Error("re-measuring the link changed the hardware identity: " +
			"a cached profile and calibration decision would be orphaned")
	}
	// A genuine machine difference must still separate. Note that link SPEED alone
	// deliberately does not: two cards agreeing on bus id, capacity and PCIe width
	// are the same machine whether the link measures 12192 or 6269, because a
	// measured rate is not an identity. Topology and capacity are what separate.
	other := caps(12192)
	other.GPUs[0].VRAMTotalMB = 24564
	if SpecHardwareIdentity(caps(12192)) == SpecHardwareIdentity(other) {
		t.Error("a VRAM capacity change did not change the hardware identity")
	}
	other2 := caps(12192)
	other2.GPUs[0].PCILanes = 4
	if SpecHardwareIdentity(caps(12192)) == SpecHardwareIdentity(other2) {
		t.Error("a PCIe width change did not change the hardware identity")
	}
	other3 := caps(12192)
	other3.GPUs[0].Name = "NVIDIA GeForce RTX 3060"
	other3.GPUs[0].PCIBusID = "00000000:B3:00.0"
	if SpecHardwareIdentity(caps(12192)) == SpecHardwareIdentity(other3) {
		t.Error("a different card did not change the hardware identity")
	}
}
