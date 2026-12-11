package placement

import (
	"fmt"
	"strings"
)

// EmbeddedMTPExtra is the device memory an embedded MTP head adds to the
// target beyond its own KV context and graph, which the backend's no-alloc
// oracle cannot price: llama-fit-params has no --spec-type, runs without
// load_mtp and so skips the NextN blocks (llama.cpp common/fit.cpp), while
// llama-server loads them and widens the recurrent state for rollback. All
// values are MiB, rounded up.
//
// On a delta-net hybrid with one NextN block (ctx 32,768, -b 8192, one slot,
// draft n_max 2; MTP on against off) the backend logged exactly these three
// increases; the terms reproduce them from the GGUF and the plan.
type EmbeddedMTPExtra struct {
	// NextNWeightsMB is the tensor bytes of the last NextNPredictLayers
	// blocks.
	NextNWeightsMB int
	// RSSnapshotMB is the recurrent rollback memory (rsSnapshotMB): n_rs_seq
	// extra recurrent-state rows per slot, n_rs_seq being the draft n_max
	// (common_params_speculative::need_n_rs_seq). The backend clamps it to 0
	// for architectures without rollback, but which those are depends on the
	// build, so every model with recurrent state is charged: an over-reserve
	// on a build that clamps, never an under-reserve.
	RSSnapshotMB int
	// HNextnMB is the f32 n_embd_out x (n_batch + n_seq_max) hand-off tensor
	// the target context keeps on its output device (hNextnMB).
	HNextnMB int
}

// mainlineDraftNMax is llama.cpp's draft n_max when no --spec-draft-n-max is
// passed (common/common.h, common_params_speculative_draft).
const mainlineDraftNMax = 3

// mainlineBatch is llama.cpp's default n_batch.
const mainlineBatch = 2048

// EmbeddedMTPExtraReservation prices the three MTP terms the oracle misses.
// Any term it cannot derive from GGUF metadata is an error, never a guessed
// zero: the caller then treats embedded MTP as unproven.
func EmbeddedMTPExtraReservation(model *ModelProfile, s *Strategy) (EmbeddedMTPExtra, error) {
	var out EmbeddedMTPExtra
	if model == nil || s == nil || s.Draft == nil {
		return out, fmt.Errorf("embedded MTP terms need the model and its MTP plan")
	}
	n, nextn := model.NumLayers, model.NextNPredictLayers
	if nextn <= 0 || nextn >= n {
		return out, fmt.Errorf("the GGUF reports %d NextN blocks of %d", nextn, n)
	}
	if len(model.NonExpertLayerBytes) < n || (model.IsMoE && len(model.ExpertLayerBytes) < n) {
		return out, fmt.Errorf("the GGUF tensor table has no per-block bytes for the NextN blocks")
	}
	var weights int64
	for il := n - nextn; il < n; il++ {
		// Shared and routed expert bytes are subsets of ExpertLayerBytes;
		// routing tensors and the sparse lookup tier are kept apart.
		weights += layerByteValue(model.NonExpertLayerBytes, il) + layerByteValue(model.ExpertAuxLayerBytes, il) +
			layerByteValue(model.ExpertLayerBytes, il) + layerByteValue(model.SparseLookupLayerBytes, il)
	}
	if weights <= 0 {
		return out, fmt.Errorf("the GGUF tensor table has no bytes for the NextN blocks")
	}
	out.NextNWeightsMB = bytesToMiBCeil(weights)

	rs, err := rsSnapshotMB(model, s)
	if err != nil {
		return out, err
	}
	out.RSSnapshotMB = rs

	hNextn, err := hNextnMB(model, s)
	if err != nil {
		return out, err
	}
	out.HNextnMB = hNextn
	return out, nil
}

// hNextnMB is the f32 n_embd_out x (n_batch + n_seq_max) hand-off tensor
// that the target context allocates on its own output device when it hands
// its hidden state to an MTP context (src/llama-context.cpp,
// set_embeddings_nextn -> h_nextn_dev_alloc). n_embd_out is n_embd unless the
// architecture widens it; the ones with hyper-connections that do set it to
// hyper_connection.count x n_embd (src/models/qwen4exp.cpp, deepseek4.cpp),
// so the width is charged as max(1, count) x n_embd: never narrower than the
// backend's, wider for an architecture that keeps n_embd.
func hNextnMB(model *ModelProfile, s *Strategy) (int, error) {
	if model == nil || model.EmbeddingLength <= 0 {
		return 0, fmt.Errorf("the GGUF reports no embedding length")
	}
	embd := model.EmbeddingLength * max(1, model.HyperConnectionCount)
	slots := max(1, s.Parallel)
	batch := s.BatchSize
	if batch <= 0 {
		batch = mainlineBatch
	}
	if s.ContextSize > 0 && s.ContextSize < batch {
		batch = s.ContextSize // llama.cpp caps n_batch at n_ctx for causal models
	}
	return bytesToMiBCeil(4 * int64(embd) * int64(batch+slots)), nil
}

// HeadOnlyMTPDraft is the device memory of a separate head-only MTP
// companion (DraftConfig.HeadOnlyMTP), which the backend's no-allocation
// oracle cannot load. MiB, rounded up. The graph term needs the target's
// measured rows and is added by the caller.
type HeadOnlyMTPDraft struct {
	// WeightsMB is every tensor of the companion file, charged on the draft
	// device. It includes token_embd, which llama.cpp keeps in host memory:
	// an over-reserve, never an under-reserve.
	WeightsMB int
	// ContextMB is the KV of the NextN blocks at the draft cache type and the
	// target's context: the MTP draft context holds as many cells as the
	// target context (common/speculative.cpp, cparams.n_ctx =
	// llama_n_ctx(ctx_tgt)) and only the MTP blocks' attention
	// (src/llama-model.cpp, create_memory for LLAMA_CONTEXT_TYPE_MTP). It is
	// EmbeddedMTPContextMB of the head.
	ContextMB int
	// HNextnMB is the target's h_nextn hand-off tensor (hNextnMB), charged
	// on each target device: which of them is the output device is not
	// proven here.
	HNextnMB int
	// RSSnapshotMB is the target's recurrent rollback memory for any
	// draft-mtp launch (rsSnapshotMB), charged on each target device; 0 for
	// a target without recurrent state.
	RSSnapshotMB int
}

// HeadOnlyMTPDraftReservation prices a head-only MTP companion from its GGUF
// facts with the terms of the embedded-MTP rule (EmbeddedMTPContextMB,
// EmbeddedMTPExtraReservation). A term it cannot derive is an error, never
// a guessed zero.
func HeadOnlyMTPDraftReservation(target *ModelProfile, s *Strategy) (HeadOnlyMTPDraft, error) {
	var out HeadOnlyMTPDraft
	if target == nil || s == nil || s.Draft == nil || s.Draft.HeadOnlyMTP == nil {
		return out, fmt.Errorf("a head-only MTP reservation needs the target and the companion's GGUF facts")
	}
	head := s.Draft.HeadOnlyMTP
	if head.WeightsBytes <= 0 {
		return out, fmt.Errorf("the companion's tensor table has no bytes")
	}
	out.WeightsMB = bytesToMiBCeil(head.WeightsBytes)

	ctx := max(s.ContextSize, s.Draft.CTXSizeDraft)
	kvType := s.Draft.KVTypeDraft
	if kvType == "" {
		kvType = "f16" // llama.cpp's draft cache default
	}
	out.ContextMB = EmbeddedMTPContextMB(&ModelProfile{
		NumLayers: head.NextNPredictLayers, NextNPredictLayers: head.NextNPredictLayers,
		HeadCountKV: head.HeadCountKV, KeyLength: head.KeyLength, ValueLength: head.ValueLength,
		KVLoraRank: head.KVLoraRank, RopeDim: head.RopeDim,
	}, ctx, kvType)
	if out.ContextMB <= 0 {
		return out, fmt.Errorf("the NextN KV cannot be derived from the companion's GGUF metadata")
	}

	hNextn, err := hNextnMB(target, s)
	if err != nil {
		return out, err
	}
	out.HNextnMB = hNextn

	rs, err := rsSnapshotMB(target, s)
	if err != nil {
		return out, err
	}
	out.RSSnapshotMB = rs
	return out, nil
}

// rsSnapshotMB is what a draft-mtp launch adds to the target's recurrent
// memory: n_rs_seq = draft n_max (common/common.cpp need_n_rs_seq), per slot.
// It is 0 without recurrent state and an error when the state cannot be
// sized.
//
// llama.cpp (src/llama-memory-recurrent.cpp) keeps either 1 + n_rs_seq full
// state rows, or, in replay mode (llama-context.cpp: n_rs_seq > 0 on a
// delta-net or KDA architecture), one row whose conv history is widened by
// n_pend = n_rs_seq + 1 columns, plus the k, v, gate and beta of n_pend
// pending tokens (spk, spv, spgb). Replay is sized only for qwen4exp, from its
// default n_embd_r/n_embd_s branch; every other architecture keeps the full
// rows, an over-reserve where it replays. Its PLE convolution history (in
// PLE blocks, which the loader keeps to recurrent blocks) also widens by
// n_pend columns of hyper_connection.count x n_embd; which blocks are PLE
// blocks is not read, so every recurrent block is charged for it.
func rsSnapshotMB(model *ModelProfile, s *Strategy) (int, error) {
	if !hasSSMLayout(model) && model.RecurrentState == 0 {
		return 0, nil
	}
	nRS := s.Draft.DraftMax
	if nRS <= 0 {
		nRS = mainlineDraftNMax
	}
	slots := int64(max(1, s.Parallel))
	if strings.EqualFold(model.ModelArch, "qwen4exp") {
		recurrent := 0
		if layout, ok := deltaNetLayout(model, deltaNetRecurrentArchs); ok {
			for _, layer := range layout.Layers {
				if layer.RecurrentF32 > 0 {
					recurrent++
				}
			}
		}
		if recurrent == 0 || model.HyperConnectionCount < 2 || model.EmbeddingLength <= 0 {
			return 0, fmt.Errorf("the recurrent state of %s cannot be sized from GGUF metadata", model.ModelArch)
		}
		convCh := int64(model.SSMInnerSize + 2*model.SSMGroupCount*model.SSMStateSize)
		pending := int64(model.SSMStateSize*model.SSMGroupCount+model.SSMInnerSize+2*model.SSMTimeStepRank) +
			int64(model.HyperConnectionCount*model.EmbeddingLength)
		return bytesToMiBCeil(4 * int64(recurrent) * (convCh + pending) * int64(nRS+1) * slots), nil
	}
	perSlot := recurrentStateBytesPerSlot(model)
	if perSlot <= 0 {
		return 0, fmt.Errorf("the recurrent state of %s cannot be sized from GGUF metadata", model.ModelArch)
	}
	return bytesToMiBCeil(perSlot * int64(nRS) * slots), nil
}

// recurrentStateBytesPerSlot is recurrentStateMiBPerSlot in bytes; 0 when
// unknown.
func recurrentStateBytesPerSlot(model *ModelProfile) int64 {
	layout, ok := deltaNetLayout(model, deltaNetRecurrentArchs)
	if !ok {
		return 0
	}
	var f32 int64
	for _, layer := range layout.Layers {
		f32 += layer.RecurrentF32
	}
	return f32 * 4
}
