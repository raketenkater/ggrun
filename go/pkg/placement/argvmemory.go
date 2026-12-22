package placement

import (
	"fmt"
	"regexp"
	"strconv"
	"strings"
)

// ArgvDeviceMemory is what one backend device holds under a server argv.
type ArgvDeviceMemory struct {
	Layers       []int // blocks whose layer tensors the device holds
	Output       bool  // the output head and the remaining global tensors
	ExpertBlocks []int // blocks whose routed experts the device holds
	ModelMB      int
	KVMB         int
	// ComputeEstimateMB is the planner's cold compute estimate for the
	// device's role under this argv: the split-owner estimate when it holds
	// layers, the compute floor when it holds only expert tensors, 0 unused.
	ComputeEstimateMB int
}

// ArgvMemory is the memory a server argv places on each backend device (in
// -ts order) and in host memory.
type ArgvMemory struct {
	Devices          []ArgvDeviceMemory
	HostModelMB      int
	HostExpertBlocks []int
	// KVByLayer is set when each block's KV comes from the model's per-layer
	// cache layout; otherwise the KV total is shared by owned blocks.
	KVByLayer bool
}

// argvRule is one tensor override: a pattern the backend searches tensor
// names for, and its device (-1 for host memory).
type argvRule struct {
	re  *regexp.Regexp
	dev int
}

// ArgvMemoryLayout derives per-device memory from a server argv's own
// --tensor-split, -ot, --n-cpu-moe/--cpu-moe and --split-mode and the model's
// per-tensor sizes, as llama.cpp places them: blocks and the output slot by
// the split's slot rule (the backend's byte walk where the model carries it),
// -ot rules in order with the first match winning, the --n-cpu-moe rules
// after them, embeddings in host memory. It is a report of the argv, never a
// placement input. A split that does not place whole layers, an argv without
// --tensor-split, or a model without per-layer sizes has no layout here.
func ArgvMemoryLayout(model *ModelProfile, s *Strategy, argv []string, numDevices int) (ArgvMemory, error) {
	if model == nil || s == nil || numDevices <= 0 {
		return ArgvMemory{}, fmt.Errorf("no model, plan or device")
	}
	n := model.NumLayers
	if n <= 0 || len(model.NonExpertLayerBytes) < n || (model.ExpertBytes > 0 && len(model.ExpertLayerBytes) < n) {
		return ArgvMemory{}, fmt.Errorf("the model's per-layer tensor sizes are unknown")
	}
	if mode := strings.ToLower(argvValue(argv, "--split-mode", "-sm")); mode != "" && mode != "layer" {
		return ArgvMemory{}, fmt.Errorf("split mode %s does not place whole layers", mode)
	}
	if s.SparseLookupPolicy == "" {
		model, _ = strategyAccounting(model, s, Options{})
	}
	split := parseTensorSplit(argvValue(argv, "--tensor-split", "-ts"))
	if len(split) == 0 {
		return ArgvMemory{}, fmt.Errorf("the argv has no --tensor-split")
	}
	if len(split) < numDevices {
		split = append(split, make([]float64, numDevices-len(split))...)
	}
	split = split[:numDevices]
	rules, err := argvTensorRules(argv)
	if err != nil {
		return ArgvMemory{}, err
	}
	for _, r := range rules {
		if r.dev >= numDevices {
			return ArgvMemory{}, fmt.Errorf("-ot names device %d of %d", r.dev, numDevices)
		}
	}
	shape := kvShapeForStrategy(s, false)
	devices, outputDev := backendLayerDeviceAssignments(model, shape, split)
	if len(devices) != n {
		return ArgvMemory{}, fmt.Errorf("the split places no layers")
	}

	bytes := make([]int64, numDevices)
	var host int64 = model.TokenEmbdBytes
	out := ArgvMemory{Devices: make([]ArgvDeviceMemory, numDevices)}
	holdsExperts := make([]bool, numDevices)
	charge := func(dev int, b int64) int {
		if dev >= 0 && dev < numDevices {
			bytes[dev] += b
			return dev
		}
		host += b
		return -1
	}
	nextn := 0
	if model.NextNPredictLayers > 0 && model.NextNPredictLayers < n {
		nextn = model.NextNPredictLayers
	}
	fused := model.Fused > 0
	var layerSum int64
	for il := 0; il < n; il++ {
		layerSum += layerByteValue(model.NonExpertLayerBytes, il)
		if il >= n-nextn && !shape.MTP {
			continue // NextN blocks load only under MTP decoding
		}
		own := devices[il]
		if own >= 0 && own < numDevices {
			out.Devices[own].Layers = append(out.Devices[own].Layers, il)
		}
		charge(own, layerByteValue(model.NonExpertLayerBytes, il))
		place := func(name string) int { return argvTensorDevice(rules, fmt.Sprintf("blk.%d.%s.weight", il, name), own) }
		if aux := layerByteValue(model.ExpertAuxLayerBytes, il); aux > 0 {
			if d := charge(place("ffn_gate_inp"), aux); d >= 0 {
				holdsExperts[d] = true
			}
		}
		shexp := layerByteValue(model.ShexpLayerBytes, il)
		routed := layerByteValue(model.RoutedExpertLayerBytes, il)
		if len(model.RoutedExpertLayerBytes) == 0 {
			routed = max(0, layerByteValue(model.ExpertLayerBytes, il)-shexp)
		}
		if shexp > 0 {
			for k, name := range []string{"ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"} {
				if d := charge(place(name), argvShare(shexp, k, 3)); d >= 0 {
					holdsExperts[d] = true
				}
			}
		}
		if routed > 0 {
			names := []string{"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"}
			parts := 3
			if fused {
				// gate_up carries two of the three projections.
				names, parts = []string{"ffn_gate_up_exps", "ffn_gate_up_exps", "ffn_down_exps"}, 3
			}
			seen := map[int]bool{}
			for k, name := range names {
				d := charge(place(name), argvShare(routed, k, parts))
				if seen[d] {
					continue
				}
				seen[d] = true
				if d >= 0 {
					holdsExperts[d] = true
					out.Devices[d].ExpertBlocks = append(out.Devices[d].ExpertBlocks, il)
				} else {
					out.HostExpertBlocks = append(out.HostExpertBlocks, il)
				}
			}
		}
	}
	if outputDev >= 0 && outputDev < numDevices {
		out.Devices[outputDev].Output = true
		global := model.NonExpertBytes - model.TokenEmbdBytes - model.OutputBytes - model.ExpertAuxBytes - layerSum
		charge(outputDev, model.OutputBytes+max(0, global))
	}

	kvTotal := computeKVTotalMBForStrategy(model, s)
	if s.ContextAllocationMB > 0 {
		kvTotal = s.ContextAllocationMB
	}
	var kv []int
	if s.KVPlacement != "cpu" && kvTotal > 0 {
		kv = ikDeviceKVMB(model, shape, kvTotal, devices, numDevices)
		_, out.KVByLayer = kvLayerBytes(model, shape)
	}
	owner := firstLaunchComputeBufMBForGPUParallelAtContext(model, s.UBatchSize, max(1, s.Parallel), s.ContextSize, 0, nil)
	for i := range out.Devices {
		d := &out.Devices[i]
		d.ModelMB = bytesToMiBCeil(bytes[i])
		if i < len(kv) {
			d.KVMB = kv[i]
		}
		switch {
		case len(d.Layers) > 0 || d.Output:
			d.ComputeEstimateMB = owner
		case holdsExperts[i]:
			d.ComputeEstimateMB = computeFloorMB
		}
	}
	out.HostModelMB = bytesToMiBCeil(host)
	return out, nil
}

// argvShare is part k of parts of b, the remainder on the last part.
func argvShare(b int64, k, parts int) int64 {
	if k == parts-1 {
		return b - b/int64(parts)*int64(parts-1)
	}
	return b / int64(parts)
}

// argvValue is the value of the last occurrence of any of the flags.
func argvValue(argv []string, flags ...string) string {
	v := ""
	for i := 0; i+1 < len(argv); i++ {
		for _, f := range flags {
			if argv[i] == f {
				v = argv[i+1]
			}
		}
	}
	return v
}

// argvTensorRules are the argv's tensor overrides in the order the backend
// applies them: every -ot value's rules, then --cpu-moe and --n-cpu-moe.
func argvTensorRules(argv []string) ([]argvRule, error) {
	var rules []argvRule
	add := func(pattern, buft string) error {
		re, err := regexp.Compile(pattern)
		if err != nil {
			return fmt.Errorf("-ot pattern %q: %v", pattern, err)
		}
		dev, ok := argvBufferDevice(buft)
		if !ok {
			return fmt.Errorf("-ot buffer type %q is not a device ordinal or CPU", buft)
		}
		rules = append(rules, argvRule{re, dev})
		return nil
	}
	for i := 0; i+1 < len(argv); i++ {
		if argv[i] != "-ot" && argv[i] != "--override-tensor" {
			continue
		}
		for _, part := range strings.Split(argv[i+1], ",") {
			pattern, buft, ok := strings.Cut(part, "=")
			if !ok || pattern == "" {
				return nil, fmt.Errorf("-ot rule %q has no pattern=device form", part)
			}
			if err := add(pattern, buft); err != nil {
				return nil, err
			}
		}
	}
	for _, a := range argv {
		if a == "--cpu-moe" || a == "-cmoe" {
			if err := add(`\.ffn_(up|down|gate|gate_up)_(ch|)exps`, "CPU"); err != nil {
				return nil, err
			}
		}
	}
	if raw := argvValue(argv, "--n-cpu-moe", "-ncmoe"); raw != "" {
		k, err := strconv.Atoi(raw)
		if err != nil || k < 0 {
			return nil, fmt.Errorf("--n-cpu-moe %q is not a count", raw)
		}
		for il := 0; il < k; il++ {
			if err := add(fmt.Sprintf(`blk\.%d\.ffn_(up|down|gate|gate_up)_(ch|)exps`, il), "CPU"); err != nil {
				return nil, err
			}
		}
	}
	return rules, nil
}

// argvBufferDevice maps an -ot buffer type to a backend device ordinal, or
// -1 for host memory.
func argvBufferDevice(buft string) (int, bool) {
	if strings.HasPrefix(buft, "CPU") {
		return -1, true
	}
	i := len(buft)
	for i > 0 && buft[i-1] >= '0' && buft[i-1] <= '9' {
		i--
	}
	if i == 0 || i == len(buft) {
		return 0, false
	}
	switch buft[:i] {
	case "CUDA", "Vulkan", "ROCm", "SYCL", "Metal", "MUSA", "CANN":
	default:
		return 0, false
	}
	n, err := strconv.Atoi(buft[i:])
	return n, err == nil
}

// argvTensorDevice is the device the first matching rule names, or the
// block's own device when no rule matches.
func argvTensorDevice(rules []argvRule, name string, own int) int {
	for _, r := range rules {
		if r.re.MatchString(name) {
			return r.dev
		}
	}
	return own
}
