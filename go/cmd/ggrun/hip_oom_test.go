package main

import (
	"errors"
	"strings"
	"testing"

	"github.com/raketenkater/ggrun/pkg/detect"
)

// The three ways a HIP build says that a card is out of memory. The number is
// the engine's device index, whatever the order of --device.
var hipOOMLogs = []struct {
	name  string
	lines []string
	sized bool
}{
	{"sized allocation", []string{"ggml_backend_cuda_buffer_type_alloc_buffer: allocating 1500.00 MiB on device 4: cudaMalloc failed: out of memory"}, true},
	{"buffer", []string{"failed to allocate ROCm4 buffer of size 1572864000"}, true},
	{"warmup", []string{
		"sched_reserve:      ROCm4 compute buffer size =   900.00 MiB",
		"common_init_: warming up the model with an empty run - please wait ... (--no-warmup to disable)",
		"ROCm error: out of memory",
		"  current device: 4, in function ggml_cuda_op_mul_mat at ggml-cuda.cu:2200",
	}, false},
}

func TestHIPOutOfMemoryLines(t *testing.T) {
	for _, c := range hipOOMLogs {
		log := strings.Join(c.lines, "\n")
		device, mb, _, sized := startupLogCUDAOOMDetailed(log)
		if sized != c.sized || sized && (device != 4 || mb != 1500) {
			t.Errorf("%s: start-up device %d, %d MiB, %v", c.name, device, mb, sized)
		}
		if device, ok := warmupCUDAOOM(log); ok == c.sized || ok && device != 4 {
			t.Errorf("%s: warmup device %d, %v", c.name, device, ok)
		}
	}
	// While serving: a labelled estimate for the named card, and the watch sees
	// the abort that follows.
	abort := "ROCm error: out of memory\n  current device: 4, in function ggml_cuda_op_mul_mat at ggml-cuda.cu:2200\nggml-cuda.cu:114: ROCm error"
	caps := &detect.Capabilities{}
	for i := range 5 {
		caps.GPUs = append(caps.GPUs, detect.GPU{Index: i, Name: "AMD Test Card", Driver: "amdgpu", VRAMTotalMB: amdPlanCardMB})
	}
	device, mb, estimated, _, ok := runtimeLogCUDAOOM("main: model loaded\n"+abort, caps, nil, nil, nil)
	if !ok || device != 4 || mb <= 0 || !estimated {
		t.Errorf("serving: device %d, %d MiB, estimated %v, %v", device, mb, estimated, ok)
	}
	if fatalBackendLine(abort) == "" || servingFatalLine(abort) == "" {
		t.Error("the abort is not a fatal line")
	}
	if got := classifyAdvisorFailure(errors.New("server not ready: ROCm error: out of memory")); got != "cuda_oom_after_deterministic_recovery" {
		t.Errorf("classified as %q", got)
	}
}
