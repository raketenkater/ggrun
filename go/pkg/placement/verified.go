package placement

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/raketenkater/ggrun/pkg/detect"
)

// VerifiedConfigSchemaVersion bumps whenever the record shape or its semantics
// change, so a record saved under older semantics is never applied to a launch
// the new code would have planned differently.
const VerifiedConfigSchemaVersion = 7

// VerifiedConfig is a sibling of CacheEntry that stores the *whole* serving
// decision — placement identity, runtime knobs, and non-flag provenance — so
// the next launch of the exact same scope can start directly from the flags
// that already proved themselves, without re-estimating, re-probing, or
// re-calibrating.
//
// It is deliberately discriminated by StrategyType: for MoEOffload the
// GPUAssignments/OTString/NCPUMoE family is populated, for SingleGPU /
// MultiGPUDense the MainGPU / TensorSplit family, mirroring the existing JSON
// tags on Strategy so serialization is mechanical. Per-launch volatiles — the
// port, log/--log-file path, claudeRouterURL, and the tuned
// --chat-template-file temp path — are excluded; those are rebuilt at each
// launch.
type VerifiedConfig struct {
	SchemaVersion int          `json:"schema_version"`
	ScopeKey      string       `json:"scope_key"`                // opaque hash, filename basis
	ModelBasename string       `json:"model_basename,omitempty"` // cache-clear matching, like cache.go:34
	StrategyType  StrategyType `json:"strategy_type"`            // discriminator

	// Placement identity (per strategy type — one family is populated)
	GPUAssignments []GPUAssignment `json:"gpu_assignments,omitempty"` // MoEOffload
	OTString       string          `json:"ot_string,omitempty"`       // MoEOffload
	NCPUMoE        int             `json:"n_cpu_moe,omitempty"`       // MoEOffload
	TensorSplit    []float64       `json:"tensor_split,omitempty"`    // MultiGPUDense (+ MoE)
	Devices        []int           `json:"devices,omitempty"`         // card-subset plan
	SplitMode      string          `json:"split_mode,omitempty"`
	MainGPU        int             `json:"main_gpu,omitempty"` // SingleGPU/MultiGPUDense

	// Runtime knobs that change the emitted flags (buildLaunchServerArgs)
	ContextSize        int    `json:"context_size"`
	ContextAuto        bool   `json:"context_auto,omitempty"`
	ContextFitTier     string `json:"context_fit_tier,omitempty"`
	ContextFitRejected int    `json:"context_fit_rejected,omitempty"`
	ContextFitEvidence string `json:"context_fit_evidence,omitempty"`
	KVPlacement        string `json:"kv_placement"`
	KVType             string `json:"kv_type,omitempty"`
	KVTypeV            string `json:"kv_type_v,omitempty"`
	BatchSize          int    `json:"batch_size"`
	UBatchSize         int    `json:"ubatch_size"`
	BatchTuned         bool   `json:"batch_tuned,omitempty"`
	PerformanceTuned   bool   `json:"performance_tuned,omitempty"`
	// Fallback is Strategy.Fallback: a saved plan that stops working is
	// replaced like the plan it was saved from.
	Fallback *ContextFit `json:"fallback,omitempty"`
	// PerformanceEvidenceSchema binds PerformanceTuned to the calibration
	// semantics that produced it. Older verified placements remain reusable for
	// fit, but cannot suppress a newer optimizer after its evidence rules change.
	PerformanceEvidenceSchema int                     `json:"performance_evidence_schema,omitempty"`
	Parallel                  int                     `json:"parallel"`
	Threads                   int                     `json:"threads,omitempty"`
	ThreadsBatch              int                     `json:"threads_batch,omitempty"`
	MMap                      bool                    `json:"mmap"`
	MMapRequired              bool                    `json:"mmap_required,omitempty"`
	MLock                     bool                    `json:"mlock,omitempty"`
	CPUExpertMMapCapability   CPUExpertMMapCapability `json:"cpu_expert_mmap_capability,omitempty"`
	CPUExpertMMapEvidence     string                  `json:"cpu_expert_mmap_evidence,omitempty"`
	ReclaimableHostWeightsMB  int                     `json:"reclaimable_host_weights_mb,omitempty"`
	SparseLookupMB            int                     `json:"sparse_lookup_mb,omitempty"`
	SparseLookupBytes         int64                   `json:"sparse_lookup_bytes,omitempty"`
	SparseLookupPolicy        SparseLookupPolicy      `json:"sparse_lookup_policy,omitempty"`
	SparseLookupCapability    SparseLookupCapability  `json:"sparse_lookup_capability,omitempty"`
	SparseLookupFlag          string                  `json:"sparse_lookup_flag,omitempty"`
	FlashAttention            bool                    `json:"flash_attention"`
	SWAFull                   bool                    `json:"swa_full"`
	CRAM                      int                     `json:"cram,omitempty"`
	// CRAMSet marks a record whose CRAM is the served decision, including a
	// deliberate 0 (no host prompt cache). Records without it predate storing
	// CRAM, so a 0 there still means "derive it".
	CRAMSet              bool    `json:"cram_set,omitempty"`
	MaxCheckpoints       int     `json:"max_checkpoints,omitempty"`
	MeasuredCheckpointMB float64 `json:"measured_checkpoint_mb,omitempty"`
	CheckpointMinStep    int     `json:"checkpoint_min_step,omitempty"`
	UseCUDAGraphs        bool    `json:"use_cuda_graphs,omitempty"`
	Host                 string  `json:"host,omitempty"`
	NoJinja              bool    `json:"no_jinja,omitempty"`
	ReasoningOff         bool    `json:"reasoning_off"`
	// Model semantics are runtime behavior, not merely placement diagnostics:
	// HasSSM emits --no-context-shift and activates fair parallel-agent batching.
	// Persist them so the direct-start path cannot erase those policies.
	HasSSM     bool         `json:"has_ssm,omitempty"`
	IsMoE      bool         `json:"is_moe,omitempty"`
	MMProjPath string       `json:"mmproj_path,omitempty"`
	Draft      *DraftConfig `json:"draft,omitempty"`
	BackendTag string       `json:"backend_tag,omitempty"` // emitted dialect

	// Non-flag provenance (identity / evidence, not emitted)
	BackendIdentity        string      `json:"backend_identity"`         // be.Identity
	BackendPath            string      `json:"backend_path"`             // be.Path
	ChatTemplate           string      `json:"chat_template,omitempty"`  // catalog Entry.Name
	Reviewer               string      `json:"reviewer,omitempty"`       // claudeCompanionProfile.Name
	PlanFreeVRAM           map[int]int `json:"plan_free_vram,omitempty"` // stale-plan guard (cache.go:121-129)
	PlanFreeRAMMB          int         `json:"plan_free_ram_mb,omitempty"`
	PlannedHostFootprintMB int         `json:"planned_host_footprint_mb,omitempty"`
	MeasuredAt             string      `json:"measured_at"`
	// KVQuality is the strategy's own quality spelling (an exact type such as
	// "q8_0" or a tier such as "mid"). It is part of the calibration scope, so a
	// reuse that re-derived it from KVType missed the decision recorded for the
	// very same configuration and screened again. Empty on older records.
	KVQuality string `json:"kv_quality,omitempty"`
}

// VerifiedConfigPath returns the cache file for one verified-config scope.
func VerifiedConfigPath(cacheDir, scopeKey string) string {
	if cacheDir == "" {
		home, _ := os.UserHomeDir()
		cacheDir = filepath.Join(home, ".cache", "ggrun")
	}
	if len(scopeKey) >= 12 {
		scopeKey = scopeKey[:12]
	}
	return filepath.Join(cacheDir, "verified-configs", "verified-"+scopeKey+".json")
}

// SaveVerifiedConfig persists a verified serving config atomically. It is only
// called from the promotion boundary (verifyAndActivateLaunch) after the
// functional canary and StateActive, so the record is always evidence of a
// launch that actually served. Failures degrade to a stderr log — a save
// failure must never fail the launch.
func SaveVerifiedConfig(cacheDir string, vc VerifiedConfig) (string, error) {
	if vc.SchemaVersion == 0 {
		vc.SchemaVersion = VerifiedConfigSchemaVersion
	}
	if vc.MeasuredAt == "" {
		vc.MeasuredAt = time.Now().UTC().Format(time.RFC3339)
	}
	path := VerifiedConfigPath(cacheDir, vc.ScopeKey)
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return "", err
	}
	data, err := json.MarshalIndent(vc, "", "  ")
	if err != nil {
		return "", err
	}
	release, err := acquirePlacementLock(path+".lock", 5*time.Second)
	if err != nil {
		return "", err
	}
	defer release()
	if err := atomicWriteFile(path, append(data, '\n'), 0o600); err != nil {
		return "", err
	}
	return path, nil
}

// LoadVerifiedConfig reads a prior verified config for the scope, rejecting
// stale-schema or mismatched keys so a record for a different launch shape is
// never applied. A missing file is a clean miss (caller falls through to the
// estimate path).
func LoadVerifiedConfig(cacheDir, scopeKey string) (*VerifiedConfig, error) {
	path := VerifiedConfigPath(cacheDir, scopeKey)
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var vc VerifiedConfig
	if err := json.Unmarshal(data, &vc); err != nil {
		return nil, err
	}
	if vc.SchemaVersion != VerifiedConfigSchemaVersion || vc.ScopeKey != scopeKey {
		return nil, fmt.Errorf("verified config scope mismatch")
	}
	return &vc, nil
}

// DeleteVerifiedConfig removes a verified config record for one scope. A
// runtime OOM is evidence the saved config is unsafe at runtime, so the record
// must not be replayed on the next launch.
func DeleteVerifiedConfig(cacheDir, scopeKey string) error {
	path := VerifiedConfigPath(cacheDir, scopeKey)
	if err := os.Remove(path); err != nil && !os.IsNotExist(err) {
		return err
	}
	return nil
}

// VerifiedToStrategy applies every field of a VerifiedConfig to a fresh
// Strategy so the next launch can start directly from the saved flags. The
// caller's request values win for the knobs the MoE placement-cache path
// already treats as request-owned: Parallel, BatchSize, UBatchSize, and an
// explicit user --no-mmap / --no-cached-config. Runtime-only strategy fields
// (PlacementCacheHit, CompanionPlacements, Backend* dialect probes) are not
// restored — the caller sets what it needs.
func VerifiedToStrategy(vc *VerifiedConfig, opts Options, caps *detect.Capabilities) *Strategy {
	s := &Strategy{
		Type:                     vc.StrategyType,
		ContextSize:              vc.ContextSize,
		ContextAuto:              vc.ContextAuto,
		ContextFitTier:           vc.ContextFitTier,
		ContextFitRejected:       vc.ContextFitRejected,
		ContextFitEvidence:       vc.ContextFitEvidence,
		Fallback:                 vc.Fallback,
		KVPlacement:              vc.KVPlacement,
		KVQuality:                verifiedKVQuality(vc),
		KVType:                   vc.KVType,
		KVTypeV:                  vc.KVTypeV,
		NCPUMoE:                  vc.NCPUMoE,
		OTString:                 vc.OTString,
		MainGPU:                  vc.MainGPU,
		SplitMode:                vc.SplitMode,
		Threads:                  vc.Threads,
		ThreadsBatch:             vc.ThreadsBatch,
		BatchTuned:               vc.BatchTuned,
		PerformanceTuned:         vc.PerformanceTuned && vc.PerformanceEvidenceSchema == CalibrationSchemaVersion,
		MMap:                     vc.MMap,
		MMapRequired:             vc.MMapRequired,
		MLock:                    vc.MLock,
		CPUExpertMMapCapability:  vc.CPUExpertMMapCapability,
		CPUExpertMMapEvidence:    vc.CPUExpertMMapEvidence,
		ReclaimableHostWeightsMB: vc.ReclaimableHostWeightsMB,
		SparseLookupMB:           vc.SparseLookupMB,
		SparseLookupBytes:        vc.SparseLookupBytes,
		SparseLookupPolicy:       vc.SparseLookupPolicy,
		SparseLookupCapability:   vc.SparseLookupCapability,
		SparseLookupFlag:         vc.SparseLookupFlag,
		FlashAttention:           vc.FlashAttention,
		SWAFull:                  vc.SWAFull,
		CRAM:                     vc.CRAM,
		MaxCheckpoints:           vc.MaxCheckpoints,
		MeasuredCheckpointMB:     vc.MeasuredCheckpointMB,
		CheckpointMinStep:        vc.CheckpointMinStep,
		UseCUDAGraphs:            vc.UseCUDAGraphs,
		Host:                     vc.Host,
		NoJinja:                  vc.NoJinja,
		ReasoningOff:             vc.ReasoningOff,
		HasSSM:                   vc.HasSSM,
		IsMoE:                    vc.IsMoE,
		MMProjPath:               vc.MMProjPath,
		BackendTag:               vc.BackendTag,
		GPULayers:                999,
		ModelBasename:            vc.ModelBasename,
		PlanFreeVRAM:             vc.PlanFreeVRAM,
		PlanFreeRAMMB:            vc.PlanFreeRAMMB,
		ContextMinimum:           opts.ContextMinimum,
		PlannedHostFootprintMB:   vc.PlannedHostFootprintMB,
	}
	if vc.TensorSplit != nil {
		s.TensorSplit = append([]float64(nil), vc.TensorSplit...)
	}
	s.Devices = append([]int(nil), vc.Devices...)
	if vc.Draft != nil {
		d := *vc.Draft
		s.Draft = &d
	}
	// A record saved without a dialect takes the launch's, before any argv
	// builder reads it: an empty tag names CUDA devices (`--device`,
	// `--device-draft`) on a Vulkan backend and drops the ik_llama flags. A
	// recorded tag is kept; the scope key already pins the backend build.
	if strings.TrimSpace(s.BackendTag) == "" {
		s.BackendTag = opts.BackendTag
	}
	if s.Draft != nil && strings.TrimSpace(s.Draft.BackendTag) == "" {
		s.Draft.BackendTag = opts.BackendTag
	}
	// Request-owned knobs win (placement.go:1026-1034 generalized).
	if opts.AutoParallel && vc.Parallel > 0 {
		// opts.Parallel is the automatic ceiling in this mode, not a user-owned
		// final slot count. Reuse the slot count that actually passed canaries.
		s.Parallel = vc.Parallel
	} else if opts.Parallel > 0 {
		s.Parallel = opts.Parallel
	} else if vc.Parallel > 0 {
		s.Parallel = vc.Parallel
	}
	if opts.BatchSize > 0 {
		s.BatchSize = opts.BatchSize
	} else {
		s.BatchSize = vc.BatchSize
	}
	if opts.UBatchSize > 0 {
		s.UBatchSize = opts.UBatchSize
	} else {
		s.UBatchSize = vc.UBatchSize
	}
	if opts.Threads > 0 {
		s.Threads = opts.Threads
		s.ThreadsBatch = opts.Threads
	}
	if opts.Host != "" {
		s.Host = opts.Host
	}
	// Explicit user --no-mmap must still win.
	if opts.NoMMap {
		s.MMap = false
	}
	if opts.ForceMMap {
		s.MMap = true
	}
	// The currently probed exact-backend capability wins over old diagnostic
	// metadata even within a matching record. In normal operation a capability
	// change also changes the scope key and prevents the lookup entirely.
	if opts.CPUExpertMMapCapability != "" {
		s.CPUExpertMMapCapability = opts.CPUExpertMMapCapability
		s.CPUExpertMMapEvidence = opts.CPUExpertMMapEvidence
	}
	// Backend flag dialect is a property of the current backend, set by the
	// same probes Compute's base strategy uses. Without it a DenseCPUOffload
	// record rebuilt `-ngl 999` instead of the `--fit` that served, and the
	// unchanged relaunch of a 27B on a 12 GiB card ran out of memory.
	s.BackendSupportsFit = backendHelpSupports(opts.BackendHelp, "-fit")
	s.BackendFitTakesValue = backendFitTakesValue(opts.BackendHelp)
	s.BackendSupportsKVOffload = backendHelpSupports(opts.BackendHelp, "--kv-offload")
	s.BackendSupportsNoContextShift = backendHelpSupportsExactFlag(opts.BackendHelp, "--no-context-shift")
	s.BackendCheckpointMinStepFlag = backendCheckpointMinStepFlag(opts.BackendHelp, opts.BackendTag)
	if s.Host == "" {
		s.Host = "127.0.0.1"
	}
	if caps != nil {
		if s.Threads <= 0 {
			s.Threads = caps.CPU.Cores
		}
		if s.ThreadsBatch <= 0 {
			s.ThreadsBatch = caps.CPU.Cores
		}
	}
	// Affinity and exact flag support are current backend/hardware facts, not a
	// persisted placement claim. Re-derive them so a verified-config hit emits
	// the same safe flags as a freshly computed strategy.
	configureCPUAffinity(s, caps, opts.BackendHelp)
	return s
}

// VerifiedConfigToRecord builds a VerifiedConfig from a resolved, promoted
// Strategy plus the non-flag provenance the launcher holds (backend identity,
// chat template, reviewer). It is the inverse of VerifiedToStrategy and is used
// only on the save path — after verifyAndActivateLaunch reached StateActive.
// The strategy passed in is expected to be the final, post-applyCalibration
// strategy that actually served, so the record captures the full decision.
func VerifiedConfigToRecord(scopeKey, modelBasename string, s *Strategy, backendIdentity, backendPath, chatTemplate, reviewer string) VerifiedConfig {
	vc := VerifiedConfig{
		SchemaVersion:      VerifiedConfigSchemaVersion,
		ScopeKey:           scopeKey,
		ModelBasename:      modelBasename,
		StrategyType:       s.Type,
		OTString:           s.OTString,
		NCPUMoE:            s.NCPUMoE,
		SplitMode:          s.SplitMode,
		MainGPU:            s.MainGPU,
		ContextSize:        s.ContextSize,
		ContextAuto:        s.ContextAuto,
		ContextFitTier:     s.ContextFitTier,
		ContextFitRejected: s.ContextFitRejected,
		ContextFitEvidence: s.ContextFitEvidence,
		Fallback:           s.Fallback,
		KVPlacement:        s.KVPlacement,
		KVType:             s.KVType,
		KVTypeV:            s.KVTypeV,
		KVQuality:          s.KVQuality,
		BatchSize:          s.BatchSize,
		UBatchSize:         s.UBatchSize,
		BatchTuned:         s.BatchTuned,
		PerformanceTuned:   s.PerformanceTuned,
		PerformanceEvidenceSchema: func() int {
			if s.PerformanceTuned {
				return CalibrationSchemaVersion
			}
			return 0
		}(),
		Parallel:                 s.Parallel,
		Threads:                  s.Threads,
		ThreadsBatch:             s.ThreadsBatch,
		MMap:                     s.MMap,
		MMapRequired:             s.MMapRequired,
		MLock:                    s.MLock,
		CPUExpertMMapCapability:  s.CPUExpertMMapCapability,
		CPUExpertMMapEvidence:    s.CPUExpertMMapEvidence,
		ReclaimableHostWeightsMB: s.ReclaimableHostWeightsMB,
		SparseLookupMB:           s.SparseLookupMB,
		SparseLookupBytes:        s.SparseLookupBytes,
		SparseLookupPolicy:       s.SparseLookupPolicy,
		SparseLookupCapability:   s.SparseLookupCapability,
		SparseLookupFlag:         s.SparseLookupFlag,
		FlashAttention:           s.FlashAttention,
		SWAFull:                  s.SWAFull,
		CRAM:                     s.CRAM,
		CRAMSet:                  true,
		MaxCheckpoints:           s.MaxCheckpoints,
		MeasuredCheckpointMB:     s.MeasuredCheckpointMB,
		CheckpointMinStep:        s.CheckpointMinStep,
		UseCUDAGraphs:            s.UseCUDAGraphs,
		Host:                     s.Host,
		NoJinja:                  s.NoJinja,
		ReasoningOff:             s.ReasoningOff,
		HasSSM:                   s.HasSSM,
		IsMoE:                    s.IsMoE,
		MMProjPath:               s.MMProjPath,
		BackendTag:               s.BackendTag,
		BackendIdentity:          backendIdentity,
		BackendPath:              backendPath,
		ChatTemplate:             chatTemplate,
		Reviewer:                 reviewer,
		PlanFreeVRAM:             s.PlanFreeVRAM,
		PlanFreeRAMMB:            s.PlanFreeRAMMB,
		PlannedHostFootprintMB:   s.PlannedHostFootprintMB,
	}
	if s.TensorSplit != nil {
		vc.TensorSplit = append([]float64(nil), s.TensorSplit...)
	}
	vc.Devices = append([]int(nil), s.Devices...)
	if s.Draft != nil {
		d := *s.Draft
		vc.Draft = &d
	}
	return vc
}

// rebuildOTStringFromAssignments reconstructs the -ot flag from a saved
// GPU-assignment layout when the exact OTString was not persisted (legacy
// fallback; the modern save always writes OTString). The device names follow
// the record's dialect, or, for a record saved before it carried one, the
// launch's own dialect (launchTag, the value the primary placement uses). ok is
// false when neither is known: the names would default to CUDA, which is wrong
// on a Vulkan backend, so the caller re-plans instead.
func rebuildOTStringFromAssignments(vc *VerifiedConfig, caps *detect.Capabilities, numLayers int, launchTag string) (string, bool) {
	if vc == nil || len(vc.GPUAssignments) == 0 || numLayers <= 0 {
		return "", true
	}
	tag := strings.TrimSpace(vc.BackendTag)
	if tag == "" {
		tag = strings.TrimSpace(launchTag)
	}
	if tag == "" {
		return "", false
	}
	return buildOTStringFromAssignments(vc.GPUAssignments, caps.GPUs, numLayers, tag), true
}

// verifiedConfigFreeVRAMStale revalidates the stale-plan free-VRAM guard: a
// config computed under tighter VRAM than the machine now shows would replay
// its pessimism forever. Mirrors cache.go:121-129. It returns false (not
// stale) when the config carries no reading, mirroring the placement cache's
// grandfathering of entries without the field. PlanFreeRAMMB guards the RAM alike.
func verifiedConfigFreeVRAMStale(vc *VerifiedConfig, caps *detect.Capabilities) (string, bool) {
	if vc == nil || caps == nil {
		return "", false
	}
	if vc.PlanFreeRAMMB > 0 && caps.RAM.FreeMB > vc.PlanFreeRAMMB+planFreeVRAMSlackMB {
		return fmt.Sprintf("verified config is stale: %dMB of RAM are free now but the config was verified against %dMB", caps.RAM.FreeMB, vc.PlanFreeRAMMB), true
	}
	for idx, plannedFree := range vc.PlanFreeVRAM {
		// A card left free by choice does not count. With experts in RAM a plan
		// leaves one free only for lack of room.
		if len(vc.Devices) > 0 && vc.NCPUMoE == 0 && !slices.Contains(vc.Devices, idx) {
			continue
		}
		for _, g := range caps.GPUs {
			if g.Index == idx && g.VRAMFreeMB() > plannedFree+planFreeVRAMSlackMB {
				return fmt.Sprintf(
					"verified config is stale: GPU%d now has %dMB free but the config was verified against %dMB",
					idx, g.VRAMFreeMB(), plannedFree), true
			}
		}
	}
	return "", false
}

// kvTypeToQuality is the inverse of NormalizeKVType: it recovers a KVQuality
// string from the resolved KVType a config saved. Unknown/missing types map to
// an empty string; the caller's request KV quality still wins downstream.
func kvTypeToQuality(kvType string) string {
	switch kvType {
	case "f16":
		return "high"
	case "q8_0":
		return "mid"
	case "q4_0", "q4_1", "q5_0", "q5_1", "q6_k", "q8_1", "bf16":
		return kvType
	default:
		return ""
	}
}

func verifiedKVQuality(vc *VerifiedConfig) string {
	if vc.KVQuality != "" {
		return vc.KVQuality
	}
	return kvTypeToQuality(vc.KVType)
}
