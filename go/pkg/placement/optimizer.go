package placement

import (
	"fmt"
	"math"
	"sort"
	"strings"

	"github.com/raketenkater/ggrun/pkg/detect"
)

// ResidencyClass is an internal state of the one standard-launch controller.
// It deliberately does not expose separate product modes: every launch first
// proves fit, then spends only actionable headroom on measured performance.
type ResidencyClass string

const (
	ResidencyRoomy       ResidencyClass = "roomy-resident"
	ResidencyTight       ResidencyClass = "tight-resident"
	ResidencyNonResident ResidencyClass = "non-resident"
	// ResidencyCPUResident is a CPU-only plan held wholly in host RAM. It is
	// resident, but like non-resident it serves the stable baseline only.
	ResidencyCPUResident ResidencyClass = "cpu-resident"
)

// DeviceResourceLedger is one device's complete placement account. Estimated
// components are useful for screening; an Exact ledger is populated only when
// the backend reported the allocation for this exact runtime signature.
type DeviceResourceLedger struct {
	GPU           int    `json:"gpu"`
	Role          string `json:"role,omitempty"`
	FreeMB        int    `json:"free_mb"`
	ModelMB       int    `json:"model_mb,omitempty"`
	ContextMB     int    `json:"context_mb,omitempty"`
	GraphMB       int    `json:"graph_mb,omitempty"`
	RuntimeMB     int    `json:"runtime_growth_mb,omitempty"`
	RequiredMB    int    `json:"required_mb"`
	SlackMB       int    `json:"slack_mb"`
	Active        bool   `json:"active"`
	Evidence      string `json:"evidence,omitempty"`
	BandwidthMBps int    `json:"bandwidth_mbps,omitempty"`
}

// HostResourceLedger is the host half of the same placement account.
type HostResourceLedger struct {
	FreeMB      int    `json:"free_mb"`
	ModelMB     int    `json:"model_mb,omitempty"`
	ContextMB   int    `json:"context_mb,omitempty"`
	RuntimeMB   int    `json:"runtime_mb,omitempty"`
	RequiredMB  int    `json:"required_mb"`
	SlackMB     int    `json:"slack_mb"`
	Reclaimable int    `json:"reclaimable_mb,omitempty"`
	Evidence    string `json:"evidence,omitempty"`
}

// ResourceLedger keeps memory feasibility independent from the performance
// model. Exact means every active device was backed by observed backend
// allocation rows; otherwise the ledger is a conservative GGUF/probe estimate
// which still has to pass contained admission before launch.
type ResourceLedger struct {
	Devices  []DeviceResourceLedger `json:"devices,omitempty"`
	Host     HostResourceLedger     `json:"host"`
	Exact    bool                   `json:"exact"`
	Evidence string                 `json:"evidence"`
	Fits     bool                   `json:"fits"`
	// NeedsAdmission means the known components fit, but required compute rows
	// are missing. Fits is false: the residual numbers are upper bounds on
	// slack, not proof of room for a performance experiment.
	NeedsAdmission     bool  `json:"needs_admission,omitempty"`
	MissingComputeGPUs []int `json:"missing_compute_gpus,omitempty"`
}

// CandidateEstimate predicts only enough to order a bounded finalist set. It
// is intentionally not a benchmark result and cannot make a candidate eligible
// for automatic promotion.
type CandidateEstimate struct {
	AgentCost      float64 `json:"agent_cost"`
	DecodeCost     float64 `json:"decode_cost"`
	PrefillCost    float64 `json:"prefill_cost"`
	BackboneCost   float64 `json:"backbone_cost,omitempty"`
	GPUExpertCost  float64 `json:"gpu_expert_cost,omitempty"`
	CPUExpertCost  float64 `json:"cpu_expert_cost,omitempty"`
	TransferCost   float64 `json:"transfer_cost,omitempty"`
	ActiveGPUs     int     `json:"active_gpus"`
	Confidence     string  `json:"confidence"`
	Bottleneck     string  `json:"bottleneck"`
	Feasible       bool    `json:"feasible"`
	NeedsAdmission bool    `json:"needs_admission,omitempty"`
	ActionableGain bool    `json:"actionable_gain"`
	// HostExpert separates where host-resident experts are stored from where
	// the backend executes them. PrefillBottleneck names the dominant prefill
	// term when it differs from the decode bottleneck.
	HostExpert        *HostExpertEstimate `json:"host_expert,omitempty"`
	PrefillBottleneck string              `json:"prefill_bottleneck,omitempty"`
}

// OptimizationBoundary is the finite calculated region explored before one
// candidate is selected for a live comparison. Persisting it makes a
// baseline-won result meaningful: later launches can see what was ruled out
// instead of repeating an opaque search.
type OptimizationBoundary struct {
	CandidateCount  int         `json:"candidate_count"`
	FeasibleCount   int         `json:"feasible_count"`
	UnmeasuredCount int         `json:"unmeasured_count,omitempty"`
	ExactCount      int         `json:"exact_count,omitempty"`
	MinBatch        int         `json:"min_batch,omitempty"`
	MaxBatch        int         `json:"max_batch,omitempty"`
	MinUBatch       int         `json:"min_ubatch,omitempty"`
	MaxUBatch       int         `json:"max_ubatch,omitempty"`
	MinParallel     int         `json:"min_parallel,omitempty"`
	MaxParallel     int         `json:"max_parallel,omitempty"`
	Topologies      []string    `json:"topologies,omitempty"`
	DeviceSlackMB   map[int]int `json:"device_slack_mb,omitempty"`
	HostSlackMB     int         `json:"host_slack_mb"`
	Evidence        string      `json:"evidence,omitempty"`
}

// AnalyzeStrategy builds the common resource ledger and a topology-aware
// relative cost estimate for one complete strategy. It mutates only diagnostic
// fields on s; emitted backend arguments are unchanged.
func AnalyzeStrategy(caps *detect.Capabilities, model *ModelProfile, s *Strategy, opts Options) CandidateEstimate {
	if s == nil {
		return CandidateEstimate{Confidence: "unknown", Bottleneck: "no strategy"}
	}
	model, opts = strategyAccounting(model, s, opts)
	ledger := BuildResourceLedger(caps, model, s, opts)
	s.ResourceLedger = &ledger
	estimate := EstimateStrategyCost(caps, model, s, opts, ledger)
	s.EstimatedAgentCost = estimate.AgentCost
	s.EstimateConfidence = estimate.Confidence
	s.OptimizationBottleneck = estimate.Bottleneck
	return estimate
}

// BuildResourceLedger prices one exact resolved launch. When the backend has
// already reported model/context/unaccounted rows for this exact signature,
// those rows are authoritative. Missing rows fall back to GGUF tensor shares
// plus measured-or-planned graph reserves and remain explicitly non-exact.
func BuildResourceLedger(caps *detect.Capabilities, model *ModelProfile, s *Strategy, opts Options) ResourceLedger {
	ledger := ResourceLedger{Evidence: "gguf-and-probe-estimate", Fits: true}
	if caps == nil || model == nil || s == nil {
		ledger.Fits = false
		ledger.Evidence = "incomplete-input"
		return ledger
	}
	// A lookup-tier plan is priced on its policy's view with its scoped
	// evidence: paged or resident tables are not GPU weights.
	model, opts = strategyAccounting(model, s, opts)

	runtimeCaps, err := restrictGPUs(caps, opts.GPUs)
	if err != nil || runtimeCaps == nil {
		ledger.Fits = false
		ledger.Evidence = "invalid-device-set"
		return ledger
	}
	gpus := runtimeCaps.GPUs
	ledger.Devices = make([]DeviceResourceLedger, len(gpus))
	for i, gpu := range gpus {
		free := gpu.VRAMFreeMB()
		if planned, ok := s.PlanFreeVRAM[gpu.Index]; ok && planned >= 0 {
			free = planned
		}
		ledger.Devices[i] = DeviceResourceLedger{
			GPU: gpu.Index, FreeMB: free, SlackMB: free,
			BandwidthMBps: effectiveMemoryBandwidth(gpu), Evidence: ledger.Evidence,
		}
	}

	backendTag := backendCacheTag(opts)
	allocation, allocationOK := LoadMeasuredAllocation(
		opts.CacheDir, model, s.ContextSize, s.UBatchSize, s.KVQuality,
		s.KVPlacement, backendTag, gpus, s.Parallel,
	)
	if allocationOK && observedAllocationEvidence(allocation.Evidence) &&
		measuredAllocationMatchesStrategy(allocation, model, s, gpus) {
		complete := true
		for i, gpu := range gpus {
			modelMB := allocation.ModelByGPU[gpu.Index]
			contextMB := allocation.ContextByGPU[gpu.Index]
			graphMB := allocation.UnaccountedByGPU[gpu.Index]
			required := modelMB + contextMB + graphMB
			active := strategyUsesGPUAt(s, i, gpu.Index)
			if active && required <= 0 {
				complete = false
				break
			}
			ledger.Devices[i].ModelMB = modelMB
			ledger.Devices[i].ContextMB = contextMB
			ledger.Devices[i].GraphMB = graphMB
			ledger.Devices[i].RequiredMB = required
			ledger.Devices[i].SlackMB = ledger.Devices[i].FreeMB - required
			ledger.Devices[i].Active = active || required > 0
			ledger.Devices[i].Role = strategyGPURoleAt(s, i, gpu.Index)
			ledger.Devices[i].Evidence = allocation.Evidence
			if ledger.Devices[i].SlackMB < 0 {
				ledger.Fits = false
			}
		}
		if complete {
			ledger.Exact = true
			ledger.Evidence = allocation.Evidence
			ledger.Host = HostResourceLedger{
				FreeMB:  runtimeCaps.RAM.FreeMB,
				ModelMB: allocation.ModelHostMB, ContextMB: allocation.ContextHostMB,
				RuntimeMB:   allocation.UnaccountedHostMB,
				RequiredMB:  allocation.ModelHostMB + allocation.ContextHostMB + allocation.UnaccountedHostMB,
				Reclaimable: s.ReclaimableHostWeightsMB, Evidence: allocation.Evidence,
			}
			ledger.Host.SlackMB = ledger.Host.FreeMB - ledger.Host.RequiredMB
			if ledger.Host.SlackMB < 0 && !s.MMapRequired {
				ledger.Fits = false
			}
			return ledger
		}
	}

	totalSizeMB := model.TotalSizeMB
	if totalSizeMB <= 0 {
		totalSizeMB = int((model.SizeBytes + 1048575) / 1048576)
	}
	kvMB := computeKVTotalMBForStrategy(model, s)
	if s.ContextAllocationMB > 0 {
		kvMB = s.ContextAllocationMB
	}
	overhead := PlanningCUDAOverheadByGPU(opts.CacheDir, gpus)
	pc := opts.loadProbeCacheForStrategy(model, s, gpus)
	modelShares := estimatedModelShares(model, s, gpus, totalSizeMB)
	contextShares := estimatedModelContextShares(model, s, gpus, kvMB)
	order := orderGPUsByBandwidth(gpus)
	for i, gpu := range gpus {
		if len(s.Devices) > 0 && !strategyUsesGPUAt(s, i, gpu.Index) {
			ledger.Devices[i].Role = "unused"
			continue // the backend opens no context on it
		}
		computeMB := 0
		computeKnown := false
		runtimeMB := 0
		if pc != nil {
			computeMB, computeKnown = pc.ComputeBufByGPU[gpu.Index]
			computeKnown = computeKnown && computeMB >= 0
			// A row measured while the card owned no layers is a partial graph.
			// A plan that gives the card layers borrows the largest row for its
			// charge, but the card's own graph is still unmeasured.
			if role := strategyGPURoleAt(s, i, gpu.Index); computeKnown && pc.ComputeBufNonOwnerByGPU[gpu.Index] && role != "experts" && role != "unused" {
				computeMB, computeKnown = max(computeMB, pc.ComputeBufMB), false
			}
			// A legacy aggregate can conservatively price every device. Once
			// device rows exist, a missing row is not the largest peer's proof.
			if !computeKnown && len(pc.ComputeBufByGPU) == 0 && pc.ComputeBufMB > 0 {
				computeMB = pc.ComputeBufMB
				computeKnown = true
			}
			runtimeMB = pc.RuntimeGraphGrowthByGPU[gpu.Index]
		}
		if !computeKnown && strategyUsesGPUAt(s, i, gpu.Index) && !opts.RequireMeasuredBuffers {
			// A borrowed measured charge (above) can be larger than the estimate;
			// the card is priced by the larger of the two.
			computeMB = max(computeMB, firstLaunchComputeBufMBForGPUParallelAtContext(
				model, s.UBatchSize, max(1, s.Parallel), s.ContextSize, i, order,
			))
			computeKnown = computeMB > 0
		}
		if !computeKnown && strategyUsesGPUAt(s, i, gpu.Index) {
			ledger.MissingComputeGPUs = append(ledger.MissingComputeGPUs, gpu.Index)
			ledger.Devices[i].Evidence = "missing-compute-measurement"
		}
		modelMB := modelShares[i]
		contextMB := contextShares[i]
		graphMB := overhead[gpu.Index] + computeMB
		required := modelMB + contextMB + graphMB + runtimeMB
		ledger.Devices[i].ModelMB = modelMB
		ledger.Devices[i].ContextMB = contextMB
		ledger.Devices[i].GraphMB = graphMB
		ledger.Devices[i].RuntimeMB = runtimeMB
		ledger.Devices[i].RequiredMB = required
		ledger.Devices[i].SlackMB = ledger.Devices[i].FreeMB - required
		ledger.Devices[i].Active = strategyUsesGPUAt(s, i, gpu.Index) || required > 0
		ledger.Devices[i].Role = strategyGPURoleAt(s, i, gpu.Index)
		if ledger.Devices[i].SlackMB < 0 {
			ledger.Fits = false
		}
	}

	hostRequired := s.PlannedHostFootprintMB
	if hostRequired <= 0 {
		hostRequired = plannedRAMRuntimeOverheadMB(runtimeCaps, model, s.UBatchSize, totalSizeMB, opts)
		if s.Type == CPUOnly || s.Type == DenseCPUOffload {
			hostRequired += totalSizeMB
		}
		if s.SparseLookupPolicy == SparseLookupResident {
			// The view left the tables out of the model; a resident tier
			// still occupies host RAM.
			hostRequired += s.SparseLookupMB
		}
	}
	ledger.Host = HostResourceLedger{
		FreeMB: runtimeCaps.RAM.FreeMB, RequiredMB: hostRequired,
		RuntimeMB: hostRequired, Reclaimable: s.ReclaimableHostWeightsMB,
		Evidence: ledger.Evidence,
	}
	ledger.Host.SlackMB = ledger.Host.FreeMB - hostRequired
	if ledger.Host.SlackMB < 0 && !s.MMapRequired {
		ledger.Fits = false
	}
	if len(ledger.MissingComputeGPUs) > 0 {
		ledger.NeedsAdmission = ledger.Fits
		ledger.Fits = false
		ledger.Evidence = "incomplete-compute-evidence"
	}
	return ledger
}

// measuredAllocationMatchesStrategy prevents an allocation observed for one
// tensor placement from becoming "exact" evidence for a different topology.
// Probe-cache keys intentionally let logical batch share a physical graph, but
// older keys do not encode tensor split. Distribution matching closes that gap
// while preserving reuse for batch-only candidates.
func measuredAllocationMatchesStrategy(allocation MeasuredAllocation, model *ModelProfile, s *Strategy, gpus []detect.GPU) bool {
	if allocation.PlacementIdentity != "" {
		return allocation.PlacementIdentity == AllocationPlacementIdentity(s)
	}
	totalSizeMB := 0
	if model != nil {
		totalSizeMB = model.TotalSizeMB
		if totalSizeMB <= 0 {
			totalSizeMB = int((model.SizeBytes + 1048575) / 1048576)
		}
	}
	expectedModel := estimatedModelShares(model, s, gpus, totalSizeMB)
	if !allocationDistributionCompatible(expectedModel, allocation.ModelByGPU, gpus) {
		return false
	}

	expectedContextTotal := 0
	if s != nil && s.KVPlacement != "cpu" {
		expectedContextTotal = allocation.ContextTotalMB
		if expectedContextTotal <= 0 && model != nil {
			expectedContextTotal = computeKVTotalMBForStrategy(model, s)
		}
	}
	expectedContext := estimatedModelContextShares(model, s, gpus, expectedContextTotal)
	return allocationDistributionCompatible(expectedContext, allocation.ContextByGPU, gpus)
}

func allocationDistributionCompatible(expected []int, actual map[int]int, gpus []detect.GPU) bool {
	expectedTotal, actualTotal := 0, 0
	for _, value := range expected {
		expectedTotal += max(0, value)
	}
	for _, gpu := range gpus {
		actualTotal += max(0, actual[gpu.Index])
	}
	if expectedTotal <= 0 {
		return actualTotal <= 64
	}
	if actualTotal <= 0 {
		return false
	}
	// Layer quantization, duplicated output tensors, and backend bookkeeping can
	// legitimately skew the GGUF byte estimate. A quarter of the observed total
	// tolerates those effects but still rejects a materially different owner or
	// device subset (for example 80/20 evidence applied to 20/80).
	tolerance := max(128, actualTotal/4)
	for i, gpu := range gpus {
		scaledExpected := expected[i] * actualTotal / expectedTotal
		if absInt(actual[gpu.Index]-scaledExpected) > tolerance {
			return false
		}
	}
	return true
}

func estimatedModelShares(model *ModelProfile, s *Strategy, gpus []detect.GPU, totalMB int) []int {
	n := len(gpus)
	out := make([]int, n)
	if n == 0 || s == nil {
		return out
	}
	switch s.Type {
	case CPUOnly, DenseCPUOffload:
		return out
	case SingleGPU:
		if ordinal := gpuOrdinal(gpus, s.MainGPU); ordinal >= 0 {
			out[ordinal] = totalMB
		}
		return out
	}
	if len(s.Devices) > 0 {
		view, _ := deviceView(s, gpus)
		if mb, ok := residentDeviceWeightMB(model, kvShapeForStrategy(s, false), view.TensorSplit, s.NCPUMoE); ok {
			return onDevices(s, mb, n)
		}
	}
	shares := normalizedStrategySplit(s, n)
	if s.Type == MultiGPUDense && model != nil && model.ByteWeightedLayerSplit &&
		(s.SplitMode == "" || strings.EqualFold(s.SplitMode, "layer")) {
		// A byte-weighted backend places whole blocks by its own walk, and each
		// device's KV row already follows it (estimatedModelContextShares).
		shape := kvShapeForStrategy(s, false)
		if _, _, ok := ikLayerSizes(model, shape); ok {
			devices, outputDev := backendLayerDeviceAssignments(model, shape, shares)
			for i, b := range ikDeviceWeightBytes(model, shape, devices, outputDev, n, true) {
				out[i] = bytesToMiBCeil(b)
			}
			return out
		}
	}
	for i := range out {
		out[i] = int(math.Ceil(float64(totalMB) * shares[i]))
	}
	if s.Type == MoEOffload && model != nil && model.ExpertBytes > 0 {
		// TensorSplit owns the backbone, while explicit expert pins own only a
		// subset of routed experts.
		nonExpert := bytesToMiBCeil(model.NonExpertBytes - model.TokenEmbdBytes)
		if nonExpert < 0 {
			nonExpert = 0
		}
		for i := range out {
			out[i] = int(math.Ceil(float64(nonExpert) * shares[i]))
		}
		moeLayers := max(1, model.NumLayers-max(0, model.LeadingDense))
		perLayer := ceilDivInt(bytesToMiBCeil(model.ExpertBytes-model.ShexpBytes), moeLayers)
		for _, entry := range s.VRAMLedger {
			if ordinal := gpuOrdinal(gpus, entry.GPU); ordinal >= 0 && entry.ExpertLayers > 0 {
				out[ordinal] += entry.ExpertLayers * perLayer
			}
		}
	}
	return out
}

func estimatedContextShares(s *Strategy, gpus []detect.GPU, totalMB int) []int {
	n := len(gpus)
	out := make([]int, n)
	if s == nil || n == 0 || totalMB <= 0 || s.KVPlacement == "cpu" || s.Type == CPUOnly {
		return out
	}
	if s.Type == SingleGPU {
		if ordinal := gpuOrdinal(gpus, s.MainGPU); ordinal >= 0 {
			out[ordinal] = totalMB
		}
		return out
	}
	shares := normalizedStrategySplit(s, n)
	for i := range out {
		out[i] = int(math.Ceil(float64(totalMB) * shares[i]))
	}
	return out
}

// estimatedModelContextShares charges each device the KV of the layers it
// owns when the model states its per-layer geometry; otherwise it keeps the
// split-fraction estimate. Row and graph split modes do not place whole layers
// by the split, so they keep it too.
func estimatedModelContextShares(model *ModelProfile, s *Strategy, gpus []detect.GPU, totalMB int) []int {
	if s != nil && len(s.Devices) > 0 && model != nil {
		// Whole blocks, as the card-subset planner priced them.
		view, _ := deviceView(s, gpus)
		if bounds, ok := residentCutOfSplit(view.TensorSplit, model.NumLayers); ok {
			slotMB := residentSlotKVMB(model, kvShapeForStrategy(s, false), totalMB)
			shares := make([]int, len(s.Devices))
			for i := range shares {
				mb := 0.0
				for _, slot := range slotMB[bounds[i]:bounds[i+1]] {
					mb += slot
				}
				shares[i] = int(math.Ceil(mb))
			}
			return onDevices(s, shares, len(gpus))
		}
	}
	out := estimatedContextShares(s, gpus, totalMB)
	if s == nil || totalMB <= 0 || s.KVPlacement == "cpu" || s.Type == CPUOnly || s.Type == SingleGPU ||
		(s.SplitMode != "" && !strings.EqualFold(s.SplitMode, "layer")) {
		return out
	}
	fractions, ok := kvLayerDeviceFractions(model, kvShapeForStrategy(s, false), normalizedStrategySplit(s, len(gpus)))
	if !ok {
		return out
	}
	for i := range out {
		out[i] = int(math.Ceil(float64(totalMB) * fractions[i]))
	}
	return out
}

func normalizedStrategySplit(s *Strategy, n int) []float64 {
	out := make([]float64, n)
	if s == nil || n == 0 {
		return out
	}
	for i := 0; i < n && i < len(s.TensorSplit); i++ {
		if s.TensorSplit[i] > 0 {
			out[i] = s.TensorSplit[i]
		}
	}
	total := 0.0
	for _, value := range out {
		total += value
	}
	if total <= 0 {
		for i := range out {
			out[i] = 1 / float64(n)
		}
		return out
	}
	for i := range out {
		out[i] /= total
	}
	return out
}

func strategyUsesGPUAt(s *Strategy, ordinal, gpu int) bool {
	if s == nil || ordinal < 0 || gpu < 0 {
		return false
	}
	for _, entry := range s.VRAMLedger {
		if entry.GPU == gpu && entry.ExpertLayers > 0 {
			return true
		}
	}
	switch s.Type {
	case CPUOnly:
		return false
	case SingleGPU:
		return s.MainGPU == gpu
	default:
		if ordinal < len(s.TensorSplit) {
			return s.TensorSplit[ordinal] > 0
		}
		return true
	}
}

func strategyGPURoleAt(s *Strategy, ordinal, gpu int) string {
	if s == nil {
		return "unused"
	}
	if !strategyUsesGPUAt(s, ordinal, gpu) {
		for _, entry := range s.VRAMLedger {
			if entry.GPU == gpu && entry.ExpertLayers > 0 {
				return "experts"
			}
		}
		return "unused"
	}
	if s.Type == SingleGPU {
		return "model"
	}
	for _, entry := range s.VRAMLedger {
		if entry.GPU == gpu && entry.ExpertOnly {
			return "experts"
		}
	}
	if s.MainGPU == gpu {
		return "main/layers"
	}
	return "layers"
}

func gpuOrdinal(gpus []detect.GPU, gpu int) int {
	for i := range gpus {
		if gpus[i].Index == gpu {
			return i
		}
	}
	return -1
}

func effectiveMemoryBandwidth(gpu detect.GPU) int {
	if gpu.MemBandwidthMBps > 0 {
		return gpu.MemBandwidthMBps
	}
	return gpu.BandwidthMBps
}

// moeExpertTouchFraction estimates how much of a routed-expert tensor is read
// at least once by a batch. One token touches k/E experts; multiple tokens can
// reuse an expert's weights, so multiplying k/E by token count would overprice
// batching. The uniform-routing assumption is only an ordering prior. The live
// agent workload remains authoritative for skewed routing and kernel effects.
func moeExpertTouchFraction(model *ModelProfile, tokens int) float64 {
	if model == nil || model.NumExperts <= 0 || model.ExpertUsedCount <= 0 {
		return 1
	}
	used := min(model.ExpertUsedCount, model.NumExperts)
	perToken := float64(used) / float64(model.NumExperts)
	return 1 - math.Pow(1-perToken, float64(max(1, tokens)))
}

func moeRoutedExpertMBByGPU(model *ModelProfile, s *Strategy) (map[int]float64, bool) {
	out := map[int]float64{}
	if model == nil || s == nil || model.NumLayers <= 0 {
		return out, false
	}
	moeLayers := max(1, model.NumLayers-max(0, model.LeadingDense))
	routedMB := bytesToMiBCeil(model.ExpertBytes - model.ShexpBytes)
	if routedMB <= 0 {
		return out, false
	}
	perLayer := float64(routedMB) / float64(moeLayers)
	known := false
	for _, entry := range s.VRAMLedger {
		if entry.ExpertLayers <= 0 {
			continue
		}
		out[entry.GPU] += float64(entry.ExpertLayers) * perLayer
		known = true
	}
	return out, known
}

func minLinkBandwidth(left, right detect.GPU) int {
	l, r := left.BandwidthMBps, right.BandwidthMBps
	if l <= 0 {
		return r
	}
	if r <= 0 {
		return l
	}
	return min(l, r)
}

// topologyActivationTransferCost prices only transfers created by placement:
// layer-split boundaries, remote expert-only GPUs, and CPU expert execution.
// Weight service is priced separately at VRAM/host-memory bandwidth. This term
// is deliberately small on ordinary layer splits because activations, unlike
// model weights, cross a boundary once rather than being streamed in full.
func topologyActivationTransferCost(caps *detect.Capabilities, model *ModelProfile, s *Strategy, ledger ResourceLedger, tokens int) (float64, bool) {
	if caps == nil || model == nil || s == nil || tokens <= 0 {
		return 0, false
	}
	width := model.EmbeddingLength
	if width <= 0 {
		width = model.HiddenSize
	}
	if width <= 0 {
		return 0, false
	}
	activationMB := float64(width*2*max(1, tokens)) / (1024 * 1024)
	byGPU := make(map[int]detect.GPU, len(caps.GPUs))
	for _, gpu := range caps.GPUs {
		byGPU[gpu.Index] = gpu
	}

	split := normalizedStrategySplit(s, len(ledger.Devices))
	owners := make([]int, 0, len(split))
	primary := -1
	primaryShare := -1.0
	for i, share := range split {
		if share <= 0 || i >= len(ledger.Devices) {
			continue
		}
		gpu := ledger.Devices[i].GPU
		owners = append(owners, gpu)
		if share > primaryShare {
			primary, primaryShare = gpu, share
		}
	}
	if s.Type == SingleGPU {
		primary = s.MainGPU
		owners = []int{s.MainGPU}
	}
	if primary < 0 {
		return 0, false
	}

	cost := 0.0
	known := true
	for i := 1; i < len(owners); i++ {
		bw := minLinkBandwidth(byGPU[owners[i-1]], byGPU[owners[i]])
		if bw <= 0 {
			known = false
			continue
		}
		cost += activationMB / float64(bw)
	}
	for _, entry := range s.VRAMLedger {
		if !entry.ExpertOnly || entry.ExpertLayers <= 0 || entry.GPU == primary {
			continue
		}
		bw := minLinkBandwidth(byGPU[primary], byGPU[entry.GPU])
		if bw <= 0 {
			known = false
			continue
		}
		cost += 2 * activationMB * float64(entry.ExpertLayers) / float64(bw)
	}
	if s.Type == MoEOffload && s.NCPUMoE > 0 {
		bw := byGPU[primary].BandwidthMBps
		if bw <= 0 {
			known = false
		} else {
			cost += 2 * activationMB * float64(s.NCPUMoE) / float64(bw)
		}
	}
	return cost, known
}

// EstimateStrategyCost estimates the critical path from assigned bytes and the
// measured hardware ceilings. It chooses a finalist only; the live agent
// workload remains the sole performance authority.
func EstimateStrategyCost(caps *detect.Capabilities, model *ModelProfile, s *Strategy, opts Options, ledger ResourceLedger) CandidateEstimate {
	est := CandidateEstimate{Feasible: ledger.Fits, NeedsAdmission: ledger.NeedsAdmission, Confidence: "derived"}
	if caps == nil || model == nil || s == nil || (!ledger.Fits && !ledger.NeedsAdmission) {
		est.Confidence = "unknown"
		est.Bottleneck = "memory admission"
		est.AgentCost = math.Inf(1)
		return est
	}
	byGPU := make(map[int]detect.GPU, len(caps.GPUs))
	for _, gpu := range caps.GPUs {
		byGPU[gpu.Index] = gpu
	}
	targetConcurrency := max(1, opts.WorkloadConcurrency)
	if strings.Contains(strings.ToLower(opts.WorkloadProfile), "parallel") && targetConcurrency < 2 {
		targetConcurrency = max(2, opts.Parallel)
	}
	activeLanes := min(targetConcurrency, max(1, s.Parallel))
	decodeExpertTouch := moeExpertTouchFraction(model, activeLanes)
	prefillExpertTouch := moeExpertTouchFraction(model, max(1, s.UBatchSize))
	gpuExpertMB, gpuExpertPlacementKnown := moeRoutedExpertMBByGPU(model, s)
	backboneTotalMB := bytesToMiBCeil(model.NonExpertBytes - model.TokenEmbdBytes + model.ShexpBytes)
	if backboneTotalMB < 0 {
		backboneTotalMB = 0
	}
	prefillWeightCost := 0.0
	maxDeviceCost := 0.0
	for _, entry := range ledger.Devices {
		if !entry.Active || entry.RequiredMB <= 0 {
			continue
		}
		// A device holding no layers (only a CUDA context or graph reserve)
		// serves no layer; its 1 MiB floor named the slowest idle card.
		if s.Type != MoEOffload && entry.ModelMB <= 0 {
			continue
		}
		est.ActiveGPUs++
		bw := entry.BandwidthMBps
		if bw <= 0 {
			bw = effectiveMemoryBandwidth(byGPU[entry.GPU])
		}
		if bw <= 0 {
			bw = 1
			est.Confidence = "low"
		}
		if gpu := byGPU[entry.GPU]; gpu.MemBandwidthMBps <= 0 {
			// A PCIe rate is a useful last-resort ordering signal, not a measured
			// VRAM roof. Keep the estimate visibly low-confidence.
			est.Confidence = "low"
		}
		if s.Type == MoEOffload {
			frac := deviceBackboneFraction(s, entry.GPU)
			backboneMB := float64(backboneTotalMB) * frac
			backboneCost := backboneMB / float64(bw)
			expertMB := gpuExpertMB[entry.GPU]
			if !gpuExpertPlacementKnown {
				// Older/foreign strategies may lack the detailed MoE ledger. The
				// residual measured model bytes are the safest available proxy.
				expertMB = math.Max(0, float64(entry.ModelMB)-backboneMB)
			}
			decodeExpertCost := expertMB * decodeExpertTouch / float64(bw)
			prefillExpertCost := expertMB * prefillExpertTouch / float64(bw)
			deviceCost := backboneCost + decodeExpertCost
			est.BackboneCost += backboneCost
			est.GPUExpertCost += decodeExpertCost
			prefillWeightCost += backboneCost + prefillExpertCost
			est.DecodeCost += deviceCost
			if deviceCost > maxDeviceCost {
				maxDeviceCost = deviceCost
				if decodeExpertCost > backboneCost {
					est.Bottleneck = fmt.Sprintf("GPU %d routed-expert service", entry.GPU)
				} else {
					est.Bottleneck = fmt.Sprintf("GPU %d backbone service", entry.GPU)
				}
			}
			continue
		}
		deviceCost := float64(max(1, entry.ModelMB)) / float64(bw)
		est.DecodeCost += deviceCost
		est.BackboneCost += deviceCost
		prefillWeightCost += deviceCost
		if deviceCost > maxDeviceCost {
			maxDeviceCost = deviceCost
			est.Bottleneck = fmt.Sprintf("GPU %d layer service", entry.GPU)
		}
	}

	if s.Type == CPUOnly || s.Type == DenseCPUOffload {
		// Host-held layers are read at host memory bandwidth. A dense
		// offload's GPU layer count is the backend's choice, so only a
		// CPU-only plan's host share is known and priced.
		hostBW := caps.HostMemoryBandwidthMBps
		hostMB := model.TotalSizeMB
		if hostMB <= 0 {
			hostMB = bytesToMiBCeil(model.SizeBytes)
		}
		if s.Type == CPUOnly && hostBW > 0 && hostMB > 0 {
			hostCost := float64(hostMB) / float64(hostBW)
			est.DecodeCost += hostCost
			est.BackboneCost += hostCost
			prefillWeightCost += hostCost
		} else {
			est.Confidence = "low"
		}
		est.Bottleneck = "CPU layer service"
	}

	if s.Type == MoEOffload && s.NCPUMoE > 0 && model.NumLayers > 0 {
		moeLayers := max(1, model.NumLayers-max(0, model.LeadingDense))
		cpuExpertMB := float64(bytesToMiBCeil(model.ExpertBytes-model.ShexpBytes)) *
			float64(min(s.NCPUMoE, moeLayers)) / float64(moeLayers)
		hostBW := caps.HostMemoryBandwidthMBps
		if hostBW <= 0 {
			hostBW = 1
			est.Confidence = "low"
		}
		exec := ResolveHostExpertExecution(caps, opts)
		host := &HostExpertEstimate{Execution: exec, StoredMB: cpuExpertMB, TouchFraction: prefillExpertTouch}
		est.HostExpert = host
		if exec.Mode == HostExpertExecUnknown {
			est.Confidence = "low"
		}
		// Decode: one step of activeLanes tokens. It stays a per-step host read
		// unless that batch reaches the staging threshold.
		decodeHostCost := cpuExpertMB * decodeExpertTouch / float64(hostBW)
		if exec.StagedAt(activeLanes) {
			if perToken, _, ok := stagedExpertTransfer(caps, exec, cpuExpertMB, decodeExpertTouch, activeLanes); ok {
				decodeHostCost = perToken * float64(activeLanes)
			} else {
				est.Confidence = "low"
			}
		}
		est.CPUExpertCost = decodeHostCost
		est.DecodeCost += decodeHostCost
		if decodeHostCost > maxDeviceCost {
			est.Bottleneck = "CPU expert bandwidth"
		}
		// Prefill: a staged microbatch streams its touched experts over the
		// staging link. That per-token transfer replaces the host-read prior;
		// it is already amortised by the microbatch and is added after the
		// ubatchGain division below, never divided twice.
		staged := false
		if exec.StagedAt(max(1, s.UBatchSize)) {
			perToken, rate, ok := stagedExpertTransfer(caps, exec, cpuExpertMB, prefillExpertTouch, max(1, s.UBatchSize))
			if ok {
				staged = true
				host.PrefillStaged, host.TransferSecPerToken, host.CopyRateMBps = true, perToken, rate
			} else {
				est.Confidence = "low"
			}
		}
		if !staged {
			prefillWeightCost += cpuExpertMB * prefillExpertTouch / float64(hostBW)
		}
	}

	decodeTransfer, decodeTransferKnown := topologyActivationTransferCost(caps, model, s, ledger, activeLanes)
	prefillTransfer, prefillTransferKnown := topologyActivationTransferCost(caps, model, s, ledger, 1)
	est.TransferCost = decodeTransfer
	est.DecodeCost += decodeTransfer
	if !decodeTransferKnown || !prefillTransferKnown {
		est.Confidence = "low"
	}

	if est.DecodeCost <= 0 {
		est.DecodeCost = 1
		est.Confidence = "low"
	}
	ubatchGain := ubatchPrefillGain(s.UBatchSize)
	// Larger physical microbatches improve arithmetic intensity and amortize
	// weight reads, but the actual knee depends on kernels, quantization, and
	// model shape. This bounded prior orders one finalist; the identical live
	// prefill/decode workload determines whether the predicted gain is real.
	est.PrefillCost = prefillWeightCost/ubatchGain + prefillTransfer
	if est.HostExpert != nil && est.HostExpert.PrefillStaged {
		staging := est.HostExpert.TransferSecPerToken
		est.PrefillCost += staging
		if staging > prefillWeightCost/ubatchGain {
			est.PrefillBottleneck = fmt.Sprintf("GPU %d host-expert staging link", est.HostExpert.Execution.StagingGPU)
		}
	}
	if est.PrefillCost <= 0 {
		est.PrefillCost = est.DecodeCost / ubatchGain
	}

	waves := (targetConcurrency + activeLanes - 1) / activeLanes
	// Concurrent lanes share kernels and the weight stream, so they are not free;
	// nevertheless, serving N requested agents in fewer scheduler waves is the
	// central benefit of --parallel. The live workload measures the real curve.
	contention := 1 + 0.07*float64(activeLanes-1)
	est.AgentCost = (0.58*est.PrefillCost + 0.42*est.DecodeCost) * float64(waves) * contention
	if waves > 1 {
		est.Bottleneck = "agent admission queue"
	}
	if est.ActiveGPUs > 1 && s.Type != MoEOffload {
		est.AgentCost *= 1 + 0.015*float64(est.ActiveGPUs-1)
	}
	if ledger.Exact && est.Confidence != "low" {
		est.Confidence = "allocation-measured"
	}
	if ledger.NeedsAdmission {
		est.Confidence = "unknown-memory"
	}
	if est.Bottleneck == "" {
		est.Bottleneck = "scheduler/graph"
	}
	return est
}

// ubatchPrefillGain is the bounded prefill prior for a physical microbatch.
func ubatchPrefillGain(ubatch int) float64 {
	gain := 1.0 + 0.28*math.Log2(float64(max(32, ubatch))/32.0)
	return math.Max(1, math.Min(3.5, gain))
}

// AnalyzeCandidateFrontier annotates every candidate, orders alternates by
// predicted agent cost, and derives the baseline residency state from whether a
// materially faster legal neighbor exists. Candidate zero remains the baseline.
func AnalyzeCandidateFrontier(caps *detect.Capabilities, model *ModelProfile, opts Options, candidates []CalibrationCandidate) []CalibrationCandidate {
	if len(candidates) == 0 {
		return candidates
	}
	for i := range candidates {
		if candidates[i].Strategy == nil {
			continue
		}
		candidates[i].Estimate = AnalyzeStrategy(caps, model, candidates[i].Strategy, opts)
	}
	if len(candidates) > 2 {
		baseCost := candidates[0].Estimate.AgentCost
		predictedGain := func(e CandidateEstimate) bool {
			return baseCost > 0 && !math.IsInf(baseCost, 0) && e.AgentCost < baseCost
		}
		sort.SliceStable(candidates[1:], func(i, j int) bool {
			a := candidates[1+i].Estimate
			b := candidates[1+j].Estimate
			if a.Feasible != b.Feasible {
				return a.Feasible
			}
			if a.NeedsAdmission != b.NeedsAdmission {
				return a.NeedsAdmission
			}
			if a.NeedsAdmission && b.NeedsAdmission {
				// The cost prior cannot establish a memory-safe rung. Retain
				// the generator's nearest-coordinate order until admission
				// supplies the missing evidence, rather than jumping to the
				// largest physical microbatch on a zero-cost graph assumption.
				// A candidate predicted slower than the baseline still never
				// precedes one predicted faster: testing a predicted loss
				// (MiniMax-M3 Claude mode picked a smaller context predicted
				// 5% slower) spends the one bounded experiment on nothing.
				if ga, gb := predictedGain(a), predictedGain(b); ga != gb {
					return ga
				}
				return false
			}
			if a.AgentCost != b.AgentCost {
				return a.AgentCost < b.AgentCost
			}
			// CalibrationCandidates already emits equal-cost coordinates nearest
			// the stable baseline first. Preserve that deterministic order; a name
			// sort silently promoted farther batch rungs when the cost model quite
			// correctly treated logical batch as a tie.
			return false
		})
	}
	base := candidates[0].Strategy
	if base == nil {
		return candidates
	}
	if base.MMapRequired || base.Type == DenseCPUOffload || base.Type == CPUOnly {
		base.Residency = ResidencyNonResident
		if base.Type == CPUOnly && !base.MMapRequired {
			base.Residency = ResidencyCPUResident
		}
		base.OptimizationBoundary = SummarizeCandidateFrontier(candidates)
		return candidates
	}
	base.Residency = ResidencyTight
	baseCost := candidates[0].Estimate.AgentCost
	exact := base.ResourceLedger != nil && base.ResourceLedger.Exact
	actionable := false
	for i := 1; i < len(candidates); i++ {
		candidate := &candidates[i]
		if !candidate.Estimate.Feasible || math.IsInf(candidate.Estimate.AgentCost, 1) {
			continue
		}
		costGain := baseCost > 0 && candidate.Estimate.AgentCost < baseCost*0.98
		headroom := materialHeadroomChange(base, candidate.Strategy)
		candidate.Estimate.ActionableGain = costGain || headroom
		if candidate.Estimate.ActionableGain {
			actionable = true
		}
	}
	if exact && moeTopologyExperimentHeadroom(model, base, candidates) {
		// A GPU being full because the planner packed it is not proof that the
		// system is a tight fit. For a CPU-expert MoE, one model-derived expert
		// layer of exact host fallback room plus a feasible same-workload topology
		// is enough to enter the performance lane. This distinguishes the current
		// roomy server from the same checkpoint on the older genuinely tight host
		// without a model-size or fixed-MiB threshold.
		actionable = true
	}
	// Roomy is an exact-ledger fact: residual VRAM/RAM admits at least one
	// materially larger runtime or faster legal placement. Predicted cost can
	// rank a finalist, but it cannot invent headroom that the ledger does not
	// show, and a larger batch that the cost model ignores still counts.
	if exact && actionable {
		base.Residency = ResidencyRoomy
	}
	base.OptimizationBoundary = SummarizeCandidateFrontier(candidates)
	return candidates
}

func moeTopologyExperimentHeadroom(model *ModelProfile, base *Strategy, candidates []CalibrationCandidate) bool {
	if model == nil || base == nil || base.Type != MoEOffload || base.MMapRequired ||
		base.ResourceLedger == nil || !base.ResourceLedger.Exact || base.NCPUMoE <= 0 {
		return false
	}
	moeLayers := max(1, model.NumLayers-max(0, model.LeadingDense))
	expertBytes := model.ExpertBytes - model.ShexpBytes
	if expertBytes <= 0 {
		expertBytes = model.ExpertBytes
	}
	perLayerMB := ceilDivInt(bytesToMiBCeil(expertBytes), moeLayers)
	if perLayerMB <= 0 || base.ResourceLedger.Host.SlackMB < perLayerMB {
		return false
	}
	for i := 1; i < len(candidates); i++ {
		candidate := &candidates[i]
		if candidate.Strategy == nil || !candidate.Estimate.Feasible ||
			!sameBalanceWorkload(base, candidate.Strategy) ||
			!materialTopologyChange(base, candidate.Strategy) {
			continue
		}
		extraCPU := max(0, candidate.Strategy.NCPUMoE-base.NCPUMoE)
		if extraCPU*perLayerMB > base.ResourceLedger.Host.SlackMB {
			continue
		}
		candidate.Estimate.ActionableGain = true
		return true
	}
	return false
}

func materialTopologyChange(base, candidate *Strategy) bool {
	if base == nil || candidate == nil {
		return false
	}
	return base.Type != candidate.Type || base.MainGPU != candidate.MainGPU ||
		base.NCPUMoE != candidate.NCPUMoE || base.OTString != candidate.OTString ||
		base.PlacementPolicy != candidate.PlacementPolicy ||
		splitCompactKey(base.TensorSplit) != splitCompactKey(candidate.TensorSplit)
}

// materialHeadroomChange reports whether the neighbor spends residual capacity
// on a different runtime or topology. Cost ranking is independent: logical
// batch is a fairness/throughput knob the relative cost model does not price.
func materialHeadroomChange(base, candidate *Strategy) bool {
	if base == nil || candidate == nil {
		return false
	}
	if candidate.UBatchSize > base.UBatchSize || candidate.BatchSize > base.BatchSize {
		return true
	}
	if candidate.Parallel > base.Parallel {
		return true
	}
	if base.KVPlacement == "cpu" && candidate.KVPlacement == "gpu" {
		return true
	}
	if denserGPUExpertPack(base, candidate) {
		return true
	}
	return false
}

// sameProvenShape is the tight-resident live-search gate: keep the allocation-
// proven topology and only admit monotonic batch/ubatch/slot experiments.
func sameProvenShape(base, candidate *Strategy) bool {
	if base == nil || candidate == nil {
		return false
	}
	return base.Type == candidate.Type &&
		base.ContextSize == candidate.ContextSize &&
		base.MainGPU == candidate.MainGPU &&
		base.KVPlacement == candidate.KVPlacement &&
		base.KVType == candidate.KVType &&
		base.SWAFull == candidate.SWAFull &&
		base.MMap == candidate.MMap &&
		base.MMapRequired == candidate.MMapRequired &&
		base.NCPUMoE == candidate.NCPUMoE &&
		base.SplitMode == candidate.SplitMode &&
		base.OTString == candidate.OTString &&
		splitCompactKey(base.TensorSplit) == splitCompactKey(candidate.TensorSplit)
}

// denserGPUExpertPack is a monotonic recovery from a too-conservative MoE
// baseline: fewer CPU expert layers, same residency class, no new mmap. A
// slightly different split or -ot is expected because those strings are the
// expert pin list, not a topology experiment.
func denserGPUExpertPack(base, candidate *Strategy) bool {
	if base == nil || candidate == nil {
		return false
	}
	if candidate.Type != base.Type || candidate.KVPlacement != base.KVPlacement {
		return false
	}
	if candidate.MMapRequired && !base.MMapRequired {
		return false
	}
	if base.NCPUMoE > 0 && candidate.NCPUMoE > 0 && candidate.NCPUMoE < base.NCPUMoE {
		return true
	}
	return gpuExpertLayers(candidate) > gpuExpertLayers(base)
}

func gpuExpertLayers(s *Strategy) int {
	if s == nil {
		return 0
	}
	n := 0
	for _, entry := range s.VRAMLedger {
		n += entry.ExpertLayers
	}
	return n
}

func tightLiveEligible(base, candidate *Strategy) bool {
	return sameProvenShape(base, candidate) || denserGPUExpertPack(base, candidate)
}

// TightLiveCandidates keeps the baseline plus same-shape neighbors and any
// denser GPU-expert pack. Inverting a split or changing KV/mmap stays in the
// calculated boundary and is not live-tested on a tight launch.
func TightLiveCandidates(candidates []CalibrationCandidate) []CalibrationCandidate {
	if len(candidates) < 2 || candidates[0].Strategy == nil ||
		candidates[0].Strategy.Residency != ResidencyTight ||
		candidates[0].Strategy.ResourceLedger == nil ||
		!candidates[0].Strategy.ResourceLedger.Exact {
		return candidates
	}
	out := []CalibrationCandidate{candidates[0]}
	base := candidates[0].Strategy
	for _, candidate := range candidates[1:] {
		if candidate.Estimate.Feasible && tightLiveEligible(base, candidate.Strategy) {
			out = append(out, candidate)
		} else if candidate.Estimate.NeedsAdmission && sameProvenShape(base, candidate.Strategy) {
			// Unknown same-shape neighbors may reach contained admission;
			// they do not establish roomy residency or authorize a reshuffle.
			out = append(out, candidate)
		}
	}
	return out
}

// GPUUtilSample is one observed device during a bounded agent workload.
type GPUUtilSample struct {
	GPU        int `json:"gpu"`
	SMPercent  int `json:"sm_percent"`
	MemPercent int `json:"mem_percent"`
}

// DeviceBalanceSignal is measured evidence that one device owns the critical
// compute stage while another active placement device waits. It does not prove
// that a different topology is faster; it only makes one topology challenger
// worth contained admission and a live workload comparison.
type DeviceBalanceSignal struct {
	Observed   bool `json:"observed"`
	Imbalanced bool `json:"imbalanced"`
	BusyGPU    int  `json:"busy_gpu"`
	IdleGPU    int  `json:"idle_gpu"`
	BusySM     int  `json:"busy_sm_percent"`
	IdleSM     int  `json:"idle_sm_percent"`
}

// AnalyzeDeviceBalance derives a typed signal from active-workload samples.
// For MoE, only ordinary-layer owners participate: an idle expert-storage GPU
// is expected when the router did not select its experts and is not by itself a
// defective topology. Missing samples and single-owner placements fail closed.
func AnalyzeDeviceBalance(s *Strategy, samples []GPUUtilSample) DeviceBalanceSignal {
	signal := DeviceBalanceSignal{BusyGPU: -1, IdleGPU: -1}
	if s == nil || len(samples) == 0 {
		return signal
	}
	maxSM, minSM := -1, 101
	activeDevices := 0
	for _, sample := range samples {
		if !deviceParticipatesInBalance(s, sample.GPU) {
			continue
		}
		activeDevices++
		if sample.SMPercent > maxSM {
			maxSM = sample.SMPercent
			signal.BusyGPU = sample.GPU
		}
		if sample.SMPercent < minSM {
			minSM = sample.SMPercent
			signal.IdleGPU = sample.GPU
		}
	}
	if activeDevices < 2 || signal.BusyGPU < 0 || signal.IdleGPU < 0 || signal.BusyGPU == signal.IdleGPU {
		return signal
	}
	signal.Observed = true
	signal.BusySM = maxSM
	signal.IdleSM = minSM
	signal.Imbalanced = maxSM >= 70 && minSM <= 10
	return signal
}

// DeviceBalanceBottleneck turns per-device SM samples into a topology signal.
// Missing samples fail closed: no observation is not evidence of balance.
func DeviceBalanceBottleneck(s *Strategy, samples []GPUUtilSample) string {
	signal := AnalyzeDeviceBalance(s, samples)
	if !signal.Imbalanced {
		return ""
	}
	return fmt.Sprintf("GPU %d saturated (%d%% SM) while GPU %d is idle (%d%% SM)",
		signal.BusyGPU, signal.BusySM, signal.IdleGPU, signal.IdleSM)
}

// SelectDeviceBalanceFinalist chooses one complete topology that removes a
// material share of model work from the measured busy device. All workload and
// quality coordinates stay fixed, and a tight MoE may not move more experts to
// CPU. The result is only a finalist: exact admission and the live agent screen
// remain the promotion authority.
func SelectDeviceBalanceFinalist(candidates []CalibrationCandidate, signal DeviceBalanceSignal) (CalibrationCandidate, bool) {
	if len(candidates) < 2 || !signal.Imbalanced || candidates[0].Strategy == nil {
		return CalibrationCandidate{}, false
	}
	base := candidates[0].Strategy
	baseBusy := deviceModelFraction(base, signal.BusyGPU)
	baseBackbone := deviceBackboneFraction(base, signal.BusyGPU)
	if baseBusy <= 0 && baseBackbone <= 0 {
		return CalibrationCandidate{}, false
	}
	baseIdle := deviceModelFraction(base, signal.IdleGPU)
	baseIdleBackbone := deviceBackboneFraction(base, signal.IdleGPU)
	baseCost := candidates[0].Estimate.AgentCost
	bestIndex := -1
	bestCost := math.Inf(1)
	bestRelief := 0.0
	for i := 1; i < len(candidates); i++ {
		candidate := candidates[i]
		if candidate.Strategy == nil || !candidate.Estimate.Feasible ||
			!balanceTopologyCompatible(base, candidate.Strategy) {
			continue
		}
		candidateCost := candidate.Estimate.AgentCost
		if candidateCost <= 0 || math.IsNaN(candidateCost) || math.IsInf(candidateCost, 1) {
			continue
		}
		// Utilization identifies why the baseline is worth challenging; it does
		// not make an otherwise slower topology useful. In particular, a fastest
		// sole backbone owner being busy while expert-storage cards wait is the
		// expected optimum, not a reason to move attention onto a slower GPU.
		if baseCost > 0 && !math.IsNaN(baseCost) && !math.IsInf(baseCost, 1) &&
			candidateCost >= baseCost*0.98 {
			continue
		}
		busy := deviceModelFraction(candidate.Strategy, signal.BusyGPU)
		modelRelief := baseBusy - busy
		backboneRelief := baseBackbone - deviceBackboneFraction(candidate.Strategy, signal.BusyGPU)
		// Two percentage points is large enough to cross an ordinary layer or
		// expert-placement boundary without reacting to ledger rounding. For MoE,
		// backbone ownership is the primary signal: stored expert bytes execute
		// only when routed, while every ordinary layer lies on the serial path.
		materialRelief := modelRelief >= 0.02
		if base.Type == MoEOffload {
			materialRelief = materialRelief || backboneRelief >= 0.02
		}
		if !materialRelief {
			continue
		}
		idleGain := deviceModelFraction(candidate.Strategy, signal.IdleGPU) - baseIdle
		idleBackboneGain := deviceBackboneFraction(candidate.Strategy, signal.IdleGPU) - baseIdleBackbone
		relief := math.Max(0, modelRelief) + 0.25*math.Max(0, idleGain)
		if base.Type == MoEOffload {
			relief += 2*math.Max(0, backboneRelief) + 0.5*math.Max(0, idleBackboneGain)
		}
		if bestIndex < 0 || candidateCost < bestCost-1e-9 ||
			(math.Abs(candidateCost-bestCost) <= 1e-9 && relief > bestRelief+1e-9) {
			bestIndex = i
			bestCost = candidateCost
			bestRelief = relief
		}
	}
	if bestIndex < 0 {
		return CalibrationCandidate{}, false
	}
	return candidates[bestIndex], true
}

// deviceBackboneFraction reports the share of ordinary layer slots owned by a
// physical GPU. ResourceLedger.Devices preserves capability order, which is
// also tensor-split order; using it avoids assuming physical indexes are dense.
// This is a better compute-role proxy for sparse MoE than resident model bytes,
// because routed experts may occupy most VRAM while executing only sparsely.
func deviceBackboneFraction(s *Strategy, gpu int) float64 {
	if s == nil || gpu < 0 || s.Type == CPUOnly || s.Type == DenseCPUOffload {
		return 0
	}
	if s.Type == SingleGPU {
		if s.MainGPU == gpu {
			return 1
		}
		return 0
	}
	n := len(s.TensorSplit)
	ordinal := -1
	if s.ResourceLedger != nil && len(s.ResourceLedger.Devices) > 0 {
		n = len(s.ResourceLedger.Devices)
		for i, entry := range s.ResourceLedger.Devices {
			if entry.GPU == gpu {
				ordinal = i
				break
			}
		}
	}
	if ordinal < 0 && gpu < len(s.TensorSplit) {
		ordinal = gpu
	}
	if ordinal < 0 || ordinal >= n {
		return 0
	}
	return normalizedStrategySplit(s, n)[ordinal]
}

func balanceTopologyCompatible(base, candidate *Strategy) bool {
	if !sameBalanceWorkload(base, candidate) {
		return false
	}
	if base.Type == MoEOffload {
		if candidate.NCPUMoE <= base.NCPUMoE {
			return true
		}
		// Only the roomy performance lane may trade a little more host expert
		// work for a much faster backbone owner. The candidate's complete ledger
		// and later exact admission remain the memory authorities.
		return base.Residency == ResidencyRoomy && candidate.ResourceLedger != nil &&
			candidate.ResourceLedger.Fits && !candidate.MMapRequired
	}
	return true
}

func sameBalanceWorkload(base, candidate *Strategy) bool {
	if base == nil || candidate == nil || candidate.Type == CPUOnly || candidate.Type == DenseCPUOffload {
		return false
	}
	if base.ContextSize != candidate.ContextSize || base.Parallel != candidate.Parallel ||
		base.BatchSize != candidate.BatchSize || base.UBatchSize != candidate.UBatchSize ||
		base.KVPlacement != candidate.KVPlacement || base.KVQuality != candidate.KVQuality ||
		base.KVType != candidate.KVType || base.SWAFull != candidate.SWAFull ||
		base.MMap != candidate.MMap || base.MMapRequired != candidate.MMapRequired {
		return false
	}
	if base.Type == MoEOffload {
		return candidate.Type == MoEOffload
	}
	return candidate.Type == base.Type || candidate.Type == SingleGPU || candidate.Type == MultiGPUDense
}

func deviceModelFraction(s *Strategy, gpu int) float64 {
	if s == nil || s.ResourceLedger == nil || gpu < 0 {
		return 0
	}
	total, selected := 0, 0
	for _, entry := range s.ResourceLedger.Devices {
		modelMB := max(0, entry.ModelMB)
		total += modelMB
		if entry.GPU == gpu {
			selected = modelMB
		}
	}
	if total <= 0 {
		return 0
	}
	return float64(selected) / float64(total)
}

func deviceHoldsWork(s *Strategy, gpu int) bool {
	if s == nil {
		return false
	}
	if s.Type == CPUOnly {
		return false
	}
	if s.Type == SingleGPU {
		return s.MainGPU == gpu
	}
	if s.ResourceLedger != nil {
		for _, entry := range s.ResourceLedger.Devices {
			if entry.GPU == gpu {
				return entry.Active
			}
		}
	}
	for _, entry := range s.VRAMLedger {
		if entry.GPU == gpu && entry.ExpertLayers > 0 {
			return true
		}
	}
	if gpu >= 0 && gpu < len(s.TensorSplit) {
		return s.TensorSplit[gpu] > 0
	}
	return false
}

func deviceParticipatesInBalance(s *Strategy, gpu int) bool {
	if s != nil && s.Type == MoEOffload {
		return deviceBackboneFraction(s, gpu) > 0
	}
	return deviceHoldsWork(s, gpu)
}

// SummarizeCandidateFrontier records the complete calculated search boundary,
// not merely the one alternate selected for live measurement.
func SummarizeCandidateFrontier(candidates []CalibrationCandidate) *OptimizationBoundary {
	if len(candidates) == 0 {
		return nil
	}
	boundary := &OptimizationBoundary{CandidateCount: len(candidates)}
	topologies := map[string]bool{}
	first := true
	for _, candidate := range candidates {
		s := candidate.Strategy
		if s == nil {
			continue
		}
		if candidate.Estimate.Feasible {
			boundary.FeasibleCount++
		}
		if candidate.Estimate.NeedsAdmission {
			boundary.UnmeasuredCount++
		}
		if s.ResourceLedger != nil && s.ResourceLedger.Exact {
			boundary.ExactCount++
		}
		parallel := max(1, s.Parallel)
		if first {
			boundary.MinBatch, boundary.MaxBatch = s.BatchSize, s.BatchSize
			boundary.MinUBatch, boundary.MaxUBatch = s.UBatchSize, s.UBatchSize
			boundary.MinParallel, boundary.MaxParallel = parallel, parallel
			first = false
		} else {
			boundary.MinBatch, boundary.MaxBatch = min(boundary.MinBatch, s.BatchSize), max(boundary.MaxBatch, s.BatchSize)
			boundary.MinUBatch, boundary.MaxUBatch = min(boundary.MinUBatch, s.UBatchSize), max(boundary.MaxUBatch, s.UBatchSize)
			boundary.MinParallel, boundary.MaxParallel = min(boundary.MinParallel, parallel), max(boundary.MaxParallel, parallel)
		}
		topology := string(s.Type)
		if s.PlacementPolicy != "" {
			topology += ":" + s.PlacementPolicy
		}
		if len(s.TensorSplit) > 0 {
			topology += ":gpu-" + splitGPUSet(s.TensorSplit)
		} else if s.Type == SingleGPU {
			topology += fmt.Sprintf(":gpu-%d", s.MainGPU)
		}
		topologies[topology] = true
	}
	for topology := range topologies {
		boundary.Topologies = append(boundary.Topologies, topology)
	}
	sort.Strings(boundary.Topologies)
	base := candidates[0].Strategy
	if base != nil && base.ResourceLedger != nil {
		boundary.DeviceSlackMB = make(map[int]int, len(base.ResourceLedger.Devices))
		for _, device := range base.ResourceLedger.Devices {
			boundary.DeviceSlackMB[device.GPU] = device.SlackMB
		}
		boundary.HostSlackMB = base.ResourceLedger.Host.SlackMB
		boundary.Evidence = base.ResourceLedger.Evidence
	}
	return boundary
}
