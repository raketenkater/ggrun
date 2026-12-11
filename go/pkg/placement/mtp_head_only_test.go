package placement

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/raketenkater/ggrun/pkg/detect"
	"github.com/raketenkater/ggrun/pkg/gguf"
)

// writeMTPCompanionGGUF writes an MTP companion with a real tensor table:
// block_count blocks of which the last nextN are NextN blocks. A head-only
// file carries tensors of the NextN blocks only (plus token_embd and
// output); withTrunk adds a tensor of block 0, as a full model would have.
func writeMTPCompanionGGUF(t *testing.T, path, arch string, blockCount, nextN int, withTrunk bool) {
	t.Helper()
	type kv struct {
		key    string
		typeID uint32
		str    string
		u32    uint32
		array  int
	}
	kvs := []kv{
		{key: "general.architecture", typeID: 8, str: arch},
		{key: "general.alignment", typeID: 4, u32: 32},
		{key: arch + ".block_count", typeID: 4, u32: uint32(blockCount)},
		{key: arch + ".embedding_length", typeID: 4, u32: 64},
		{key: arch + ".context_length", typeID: 4, u32: 4096},
		{key: arch + ".attention.head_count", typeID: 4, u32: 4},
		{key: arch + ".attention.head_count_kv", typeID: 4, u32: 2},
		{key: arch + ".attention.key_length", typeID: 4, u32: 16},
		{key: arch + ".attention.value_length", typeID: 4, u32: 16},
		{key: arch + ".nextn_predict_layers", typeID: 4, u32: uint32(nextN)},
		{key: "tokenizer.ggml.model", typeID: 8, str: "gpt2"},
		{key: "tokenizer.ggml.pre", typeID: 8, str: "qwen35"},
		{key: "tokenizer.ggml.tokens", typeID: 9, array: 64},
	}
	head := blockCount - nextN
	tensors := []string{"token_embd.weight"}
	if withTrunk {
		tensors = append(tensors, "blk.0.attn_q.weight")
	}
	for il := head; il < blockCount; il++ {
		tensors = append(tensors, fmt.Sprintf("blk.%d.attn_q.weight", il), fmt.Sprintf("blk.%d.nextn.eh_proj.weight", il))
	}
	tensors = append(tensors, "output.weight")
	const elems, tensorBytes = 64, 256 // f32
	buf := new(bytes.Buffer)
	buf.WriteString("GGUF")
	_ = binary.Write(buf, binary.LittleEndian, uint32(3))
	_ = binary.Write(buf, binary.LittleEndian, uint64(len(tensors)))
	_ = binary.Write(buf, binary.LittleEndian, uint64(len(kvs)))
	writeString := func(s string) {
		_ = binary.Write(buf, binary.LittleEndian, uint64(len(s)))
		buf.WriteString(s)
	}
	for _, item := range kvs {
		writeString(item.key)
		_ = binary.Write(buf, binary.LittleEndian, item.typeID)
		switch item.typeID {
		case 4:
			_ = binary.Write(buf, binary.LittleEndian, item.u32)
		case 8:
			writeString(item.str)
		case 9:
			_ = binary.Write(buf, binary.LittleEndian, uint32(0)) // array<uint8>
			_ = binary.Write(buf, binary.LittleEndian, uint64(item.array))
			buf.Write(make([]byte, item.array))
		}
	}
	for i, name := range tensors {
		writeString(name)
		_ = binary.Write(buf, binary.LittleEndian, uint32(1))
		_ = binary.Write(buf, binary.LittleEndian, uint64(elems))
		_ = binary.Write(buf, binary.LittleEndian, uint32(0)) // f32
		_ = binary.Write(buf, binary.LittleEndian, uint64(i*tensorBytes))
	}
	pad := (32 - buf.Len()%32) % 32
	buf.Write(make([]byte, pad+len(tensors)*tensorBytes))
	if err := os.WriteFile(path, buf.Bytes(), 0644); err != nil {
		t.Fatalf("write MTP companion GGUF: %v", err)
	}
}

func headOnlyMTPFixture(t *testing.T, withTrunk bool) (*ModelProfile, *detect.Capabilities, string) {
	t.Helper()
	t.Setenv("LLM_SERVER_SKIP_DRAFT_DOWNLOAD", "1")
	dir := t.TempDir()
	companion := filepath.Join(dir, "Target-MTP-Q8_0.gguf")
	writeMTPCompanionGGUF(t, companion, "qwen35", 5, 1, withTrunk)
	target := &ModelProfile{
		Path: filepath.Join(dir, "Target-Q4_K_M.gguf"), TotalSizeMB: 6000,
		ModelArch: "qwen35", NumLayers: 4, EmbeddingLength: 64, ContextSize: 4096,
		HeadCountKV: 2, KeyLength: 16, ValueLength: 16,
		VocabSize: 64, TokenizerModel: "gpt2", TokenizerPre: "qwen35",
	}
	caps := &detect.Capabilities{
		GPUs: []detect.GPU{{Index: 0, VRAMTotalMB: 24576, Name: "GPU"}},
		RAM:  detect.RAMInfo{TotalMB: 65536, FreeMB: 65536},
		CPU:  detect.CPUInfo{Cores: 16},
	}
	return target, caps, companion
}

// The backend's no-allocation loader cannot load a file that holds only the
// NextN blocks (it marks the trunk optional and skips NextN without
// --spec-type), so for an explicit --spec mtp a head-only companion is
// accepted on GGUF metadata alone and the loader probe is never started.
func TestExplicitMTPAcceptsHeadOnlyCompanionWithoutLoaderProbe(t *testing.T) {
	target, caps, companion := headOnlyMTPFixture(t, false)
	calls := 0
	opts := Options{
		SpecMode: "mtp", BackendTag: "vulkan", BackendHelp: "--spec-type draft-mtp --spec-draft-model",
		SpecCandidateValidator: func(string) error { calls++; return fmt.Errorf("probe crashed: signal: segmentation fault") },
	}
	draft := ComputeDraft(target, caps, opts)
	if calls != 0 {
		t.Fatalf("the loader probe was started %d times for a head-only MTP companion", calls)
	}
	if draft.Type != DraftMTP || draft.SpecType != "draft-mtp" || draft.Path != companion {
		t.Fatalf("expected the head-only companion as draft-mtp, got %#v", draft)
	}
	if draft.HeadOnlyMTP == nil || draft.HeadOnlyMTP.NextNPredictLayers != 1 || draft.HeadOnlyMTP.WeightsBytes <= 0 {
		t.Fatalf("the plan must carry the head's GGUF facts for admission, got %#v", draft.HeadOnlyMTP)
	}
}

// A companion that carries trunk tensors is not head-only: the loader probe
// still decides, and a failing probe still rejects it.
func TestExplicitMTPStillProbesCompanionWithTrunk(t *testing.T) {
	target, caps, _ := headOnlyMTPFixture(t, true)
	calls := 0
	draft := ComputeDraft(target, caps, Options{
		SpecMode: "mtp", BackendTag: "vulkan", BackendHelp: "--spec-type draft-mtp --spec-draft-model",
		SpecCandidateValidator: func(string) error { calls++; return fmt.Errorf("invalid ggml type 101") },
	})
	if calls == 0 || draft.Type != DraftNone {
		t.Fatalf("a companion with trunk tensors must still be probed and rejected: calls=%d draft=%#v", calls, draft)
	}
}

// --spec auto is unchanged: it requires loader verification, so a head-only
// companion still goes through the probe and a failing probe rejects it.
func TestAutoMTPStillRequiresLoaderVerificationForHeadOnly(t *testing.T) {
	target, caps, _ := headOnlyMTPFixture(t, false)
	target.IsMoE = true // keeps auto from falling through to the generic draft-model path
	calls := 0
	draft := ComputeDraft(target, caps, Options{
		SpecMode: "auto", BackendTag: "vulkan", BackendHelp: "--spec-type draft-mtp --spec-draft-model", CacheDir: t.TempDir(),
		SpecCandidateValidator: func(string) error { calls++; return fmt.Errorf("probe crashed") },
	})
	if calls == 0 || draft.Type != DraftNone {
		t.Fatalf("auto must keep requiring the loader probe: calls=%d draft=%#v", calls, draft)
	}
	if none := ComputeDraft(target, caps, Options{SpecMode: "auto", BackendTag: "vulkan", BackendHelp: "--spec-type draft-mtp", CacheDir: t.TempDir()}); none.Type != DraftNone {
		t.Fatalf("auto without a loader must stay off, got %#v", none)
	}
}

// A head whose trunk depth is not the target's block count, or whose
// architecture differs, is rejected from metadata, without the probe.
func TestHeadOnlyMTPCompanionMustMatchTargetTrunk(t *testing.T) {
	target, caps, _ := headOnlyMTPFixture(t, false)
	for name, mutate := range map[string]func(*ModelProfile){
		"trunk depth":  func(m *ModelProfile) { m.NumLayers = 6 },
		"architecture": func(m *ModelProfile) { m.ModelArch = "qwen35moe" },
	} {
		tgt := *target
		mutate(&tgt)
		calls := 0
		draft := ComputeDraft(&tgt, caps, Options{
			SpecMode: "mtp", BackendTag: "vulkan", BackendHelp: "--spec-type draft-mtp --spec-draft-model",
			SpecCandidateValidator: func(string) error { calls++; return nil },
		})
		if draft.Type != DraftNone || calls != 0 {
			t.Errorf("%s: a mismatched head-only companion must be rejected without the probe: calls=%d draft=%#v", name, calls, draft)
		}
	}
}

func TestMTPHeadOnlyKeysOnTensorTable(t *testing.T) {
	dir := t.TempDir()
	head, full := filepath.Join(dir, "a.gguf"), filepath.Join(dir, "b.gguf")
	writeMTPCompanionGGUF(t, head, "qwen35", 5, 1, false)
	writeMTPCompanionGGUF(t, full, "qwen35", 5, 1, true)
	for path, want := range map[string]bool{head: true, full: false} {
		info, err := gguf.Parse(path)
		if err != nil {
			t.Fatal(err)
		}
		if got := MTPHeadOnly(info); got != want {
			t.Errorf("%s: MTPHeadOnly = %v, want %v", filepath.Base(path), got, want)
		}
	}
	if MTPHeadOnly(&gguf.Info{BlockCount: 5, NextNPredictLayers: 1}) {
		t.Error("without a per-block tensor table the file cannot be proven head-only")
	}
	if MTPHeadOnly(&gguf.Info{BlockCount: 5, NextNPredictLayers: 0, NonExpertLayerBytes: []int64{0, 0, 0, 0, 1}}) {
		t.Error("a file without NextN blocks is not an MTP head")
	}
}

// The head-only charge reuses the embedded-MTP terms: NextN KV at the draft
// cache type over the target's context, h_nextn over the plan's batch, the
// rollback snapshots of the target's recurrent state.
func TestHeadOnlyMTPDraftReservationTerms(t *testing.T) {
	s := &Strategy{ContextSize: 32768, BatchSize: 8192, Parallel: 1, Draft: &DraftConfig{
		Type: DraftMTP, KVTypeDraft: "q4_0", DraftMax: 2, CTXSizeDraft: 4096,
		HeadOnlyMTP: &MTPHead{WeightsBytes: 3*1024*1024 + 1, NextNPredictLayers: 1, HeadCountKV: 2, KeyLength: 256, ValueLength: 256, EmbeddingLength: 2560},
	}}
	got, err := HeadOnlyMTPDraftReservation(&ModelProfile{ModelArch: "llama", NumLayers: 48}, s)
	if err != nil {
		t.Fatal(err)
	}
	// q4_0 is 18 bytes per 32 elements: 1 layer x 32768 x 2 x 512 x 0.5625 B = 18 MiB.
	want := HeadOnlyMTPDraft{WeightsMB: 4, ContextMB: 18, HNextnMB: 81}
	if got != want {
		t.Fatalf("terms: got %+v want %+v", got, want)
	}
	if _, err := HeadOnlyMTPDraftReservation(&ModelProfile{ModelArch: "x", RecurrentState: 1}, s); err == nil {
		t.Fatal("recurrent state that cannot be sized must refuse, never charge zero")
	}
}
