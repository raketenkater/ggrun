package placement

import "fmt"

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
}

// ArgvMemoryLayout derives per-device memory from a server argv's own
// --tensor-split, -ot, --n-cpu-moe and --split-mode and the model's
// per-tensor sizes.
func ArgvMemoryLayout(model *ModelProfile, s *Strategy, argv []string, numDevices int) (ArgvMemory, error) {
	return ArgvMemory{}, fmt.Errorf("not implemented")
}
