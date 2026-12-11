package placement

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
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

// qwen4expPairTarget is shaped like a released hybrid target whose MTP head
// ships as a separate file: 48 blocks, a delta-net block everywhere but every
// fourth, four hyper-connections, no NextN block of its own.
func qwen4expPairTarget() *ModelProfile {
	return &ModelProfile{
		ModelArch: "qwen4exp", NumLayers: 48, HasSSM: 1, RecurrentState: 1, FullAttnInterval: 4,
		SSMConvKernel: 4, SSMStateSize: 128, SSMGroupCount: 16, SSMInnerSize: 6144, SSMTimeStepRank: 48,
		HeadCountKV: 2, KeyLength: 256, ValueLength: 256, EmbeddingLength: 2560, HyperConnectionCount: 4,
	}
}

// The head-only charge for a pair shaped like the real one: no term is
// unknown, and each equals its hand computation.
func TestHeadOnlyMTPDraftReservationTerms(t *testing.T) {
	s := &Strategy{ContextSize: 262144, BatchSize: 2048, UBatchSize: 2048, Parallel: 1, Draft: &DraftConfig{
		Type: DraftMTP, KVTypeDraft: "q4_0", DraftMax: 2, CTXSizeDraft: 262144,
		HeadOnlyMTP: &MTPHead{WeightsBytes: 4124946432, NextNPredictLayers: 1, HeadCountKV: 2, KeyLength: 256, ValueLength: 256, EmbeddingLength: 2560},
	}}
	got, err := HeadOnlyMTPDraftReservation(qwen4expPairTarget(), s)
	if err != nil {
		t.Fatal(err)
	}
	want := HeadOnlyMTPDraft{
		WeightsMB: 3934, // ceil(4124946432 B): every tensor of the file
		ContextMB: 144,  // 1 block x 262144 cells x 2 x 2 x 256 elements x 18/32 B (q4_0)
		HNextnMB:  81,   // ceil(4 B x (4 x 2560) x (2048 + 1)) = ceil(80.04 MiB)
		// replay, n_pend 3, 36 recurrent blocks: conv 10240 + k 2048 + v 6144 +
		// gate/beta 96 + PLE bound 4 x 2560 = 28768 f32 per column:
		// ceil(36 x 28768 x 3 x 4 B) = ceil(11.85 MiB)
		RSSnapshotMB: 12,
	}
	if got != want {
		t.Fatalf("terms: got %+v want %+v", got, want)
	}
	if _, err := HeadOnlyMTPDraftReservation(&ModelProfile{ModelArch: "x", RecurrentState: 1, EmbeddingLength: 64}, s); err == nil {
		t.Fatal("recurrent state that cannot be sized must refuse, never charge zero")
	}
	// Without the hyper-connection count (an older parse) the PLE term and
	// the output width are unknown: refuse rather than charge n_embd.
	plain := qwen4expPairTarget()
	plain.HyperConnectionCount = 0
	if _, err := HeadOnlyMTPDraftReservation(plain, s); err == nil {
		t.Fatal("a qwen4exp target without its hyper-connection count must refuse")
	}
	// Another architecture with hyper-connections still widens the hand-off.
	other := &ModelProfile{ModelArch: "llama", EmbeddingLength: 2560, HyperConnectionCount: 4}
	if got, err := HeadOnlyMTPDraftReservation(other, s); err != nil || got.HNextnMB != 81 || got.RSSnapshotMB != 0 {
		t.Fatalf("attention-only target: %+v %v", got, err)
	}
}

// The recurrent state read for qwen4exp is the backend's own buffer, and the
// rollback term covers what two rs_seq add to it. Two logs of this shape on
// one backend (src/llama-memory-recurrent.cpp), same plan with MTP off and on:
//
//	0 rs_seq:        R 4.22 MiB, S 108.00 MiB, P 0.35 MiB (112.57 MiB)
//	2 rs_seq replay: R 8.44 MiB, S 111.41 MiB, P 0.47 MiB (120.32 MiB)
//
// R and S are reproduced exactly from GGUF keys; P is the PLE history of the
// PLE blocks, whose list is not read: it is bounded by charging every
// recurrent block.
func TestQwen4expRecurrentStateMatchesBackendBuffers(t *testing.T) {
	m := qwen4expPairTarget()
	mib := func(b int64) float64 { return math.Round(float64(b)/(1<<20)*100) / 100 }
	const recr, dConv, dState, nGroup, dInner, dtRank, nPend = 36, 4, 128, 16, 6144, 48, 3
	r := int64(recr * (dConv - 1) * (dInner + 2*nGroup*dState) * 4)
	sState := int64(recr * dState * dInner * 4)
	if got := recurrentStateBytesPerSlot(m); got != r+sState {
		t.Fatalf("per-slot state %d B, want R %d + S %d", got, r, sState)
	}
	if mib(r) != 4.22 || mib(sState) != 108.00 {
		t.Fatalf("R %.2f S %.2f MiB, the backend reported 4.22 and 108.00", mib(r), mib(sState))
	}
	rReplay := int64(recr*(dInner+2*nGroup*dState)*(dConv-1+nPend)) * 4
	sReplay := int64(recr*(dState*dInner+nGroup*dState*nPend+dInner*nPend+dtRank*2*nPend)) * 4
	if mib(rReplay) != 8.44 || mib(sReplay) != 111.41 {
		t.Fatalf("replay R %.2f S %.2f MiB do not reproduce the 2-rs_seq buffer", mib(rReplay), mib(sReplay))
	}
	s := &Strategy{ContextSize: 262144, BatchSize: 2048, Parallel: 1, Draft: &DraftConfig{Type: DraftMTP, DraftMax: 2}}
	charged, err := rsSnapshotMB(m, s)
	if err != nil {
		t.Fatal(err)
	}
	const pleGrowth = (47 - 35 + 1) * (1 << 20) / 100 // 0.47 - 0.35 MiB, plus 0.01 for rounding
	growth := rReplay + sReplay - r - sState + pleGrowth
	if int64(charged)<<20 < growth || charged != 12 {
		t.Fatalf("charged %d MiB for a logged growth of %.2f MiB", charged, mib(growth))
	}
	// Other recurrent architectures keep the full-row charge.
	q35 := *m
	q35.ModelArch = "qwen35"
	if got, err := rsSnapshotMB(&q35, s); err != nil || got != bytesToMiBCeil(2*(r+sState)) {
		t.Fatalf("qwen35 full rows: %d %v", got, err)
	}
	// qwen4exp's attention cache is not priced from this layout.
	if _, ok := deltaNetHybridLayout(m); ok {
		t.Fatal("the KV layout must not take qwen4exp")
	}
	bad := *m
	bad.SSMTimeStepRank = 32 // value head width 192 != d_state
	if recurrentStateBytesPerSlot(&bad) != 0 {
		t.Fatal("a qwen4exp state the formula does not match must stay unknown")
	}
}
