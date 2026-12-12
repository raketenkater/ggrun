package placement

import (
	"reflect"
	"strings"
	"testing"
)

// A backend that names its devices "Vulkan<n>" or "ROCm<n>" has its compute
// buffers read by its own ordinal; host rows are not devices, and the CUDA
// reader neither reads nor changes for them.
func TestParseComputeBuffersByDevice(t *testing.T) {
	log := strings.Join([]string{
		"sched_reserve:    Vulkan0 compute buffer size =  2554.99 MiB",
		"sched_reserve:    Vulkan1 compute buffer size =   404.01 MiB",
		"sched_reserve:   Vulkan10 compute buffer size =    12.00 MiB",
		"sched_reserve: Vulkan_Host compute buffer size =   360.26 MiB",
		"llama_kv_cache:    Vulkan0 KV buffer size =  2304.00 MiB",
		"common_memory_breakdown_print: |   - Vulkan2 (Test GPU) | 32768 = 9000 + ( 23000 =  22291 +      0 +     404) +       0 |",
	}, "\n")
	want := map[int]int{0: 2555, 1: 404, 2: 404, 10: 12}
	if got := ParseComputeBuffersByDevice(log, "Vulkan"); !reflect.DeepEqual(got, want) {
		t.Fatalf("Vulkan rows = %v, want %v", got, want)
	}
	if got := ParseComputeBuffersByGPU(log); len(got) != 0 {
		t.Fatalf("the CUDA reader read Vulkan rows: %v", got)
	}
	rocm := strings.ReplaceAll(log, "Vulkan", "ROCm")
	if got := ParseComputeBuffersByDevice(rocm, "ROCm"); !reflect.DeepEqual(got, want) {
		t.Fatalf("ROCm rows = %v, want %v", got, want)
	}
	if got := ParseComputeBuffersByDevice(log, ""); len(got) != 0 {
		t.Fatalf("an empty prefix read rows: %v", got)
	}
}

// The CUDA reader is the prefix reader at "CUDA", with the breakdown pattern
// it always had.
func TestCUDAComputeBufferReaderUnchanged(t *testing.T) {
	const before = `CUDA([0-9]+).*?\(\s*-?[0-9]+\s*=\s*-?[0-9]+\s*\+\s*-?[0-9]+\s*\+\s*([0-9]+)\s*\)`
	if got := memoryBreakdownComputePattern.String(); got != before {
		t.Fatalf("CUDA breakdown pattern %q, want %q", got, before)
	}
	log := strings.Join([]string{
		"llama: CUDA0 compute buffer size = 800.40 MiB",
		"llama: CUDA_Host compute buffer size = 99.00 MiB",
		"common_memory_breakdown_print: |   - CUDA1 (Test GPU) | 11909 = 11790 + (  5244 =   5032 +      13 +     197) +       -5125 |",
	}, "\n")
	if got, want := ParseComputeBuffersByGPU(log), ParseComputeBuffersByDevice(log, "CUDA"); !reflect.DeepEqual(got, want) || got[0] != 800 || got[1] != 197 || len(got) != 2 {
		t.Fatalf("CUDA reader %v, prefix reader %v", got, want)
	}
}
