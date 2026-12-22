package main

import (
	"strconv"
	"strings"
	"testing"
)

// Numeric --gpus on a Vulkan backend (with the opt-in) is found among the
// raw Vulkan devices by PCI address, and GGML_VK_VISIBLE_DEVICES is set to
// the raw index, also when the CPU renderer or an AMD card comes first.
func TestVulkanOrderByPCINumericGPUs(t *testing.T) {
	t.Setenv("GGRUN_EXPERIMENTAL_AMD", "1")
	var seen []string
	l := mxListers(&seen)
	// The NVIDIA card is raw 2 here: llvmpipe and an AMD card come first.
	l.VulkanInfo = func() (string, error) {
		head, rest, _ := strings.Cut(mxSummary, "GPU0:")
		blocks := strings.Split("GPU0:"+rest, "\nGPU")
		for i := 1; i < len(blocks); i++ {
			blocks[i] = "GPU" + blocks[i]
		}
		body := func(b string) string { _, after, _ := strings.Cut(b, ":"); return after }
		order := []int{1, 2, 0, 3}
		out := head
		for k, i := range order {
			out += "GPU" + strconv.Itoa(k) + ":" + strings.TrimSuffix(body(blocks[i]), "\n") + "\n"
		}
		return out, nil
	}
	rawName := map[string]string{"0": mxRawName["1"], "1": mxRawName["2"], "2": mxRawName["0"]}
	l.ListVulkanUnder = func(_, visible string) (string, error) {
		seen = append(seen, visible)
		out := ""
		for k, raw := range strings.Split(visible, ",") {
			out += "  Vulkan" + strconv.Itoa(k) + ": " + rawName[raw] + "\n"
		}
		return out, nil
	}
	req := &launchRequest{GPUsFlag: "0"}
	be := &backendInfo{Path: "/x/build-vk/bin/llama-server", Dialect: "vulkan"}
	if !vulkanPCIOrderApplies(req, be, mxCaps()) {
		t.Fatal("numeric --gpus on Vulkan with the opt-in must take the PCI order")
	}
	key, value, note, err := vulkanOrderByPCI(req, be, mxCaps(), l)
	if err != nil || key != "GGML_VK_VISIBLE_DEVICES" || value != "2" {
		t.Fatalf("%s=%s %v", key, value, err)
	}
	if !strings.Contains(note, "GPU 0 at "+mxNV) || len(seen) != 1 || seen[0] != "2" {
		t.Fatalf("note %q listings %v", note, seen)
	}
	// The listing shows another card under the value: refused (the caller
	// keeps the name-and-memory match).
	l.ListVulkanUnder = func(_, visible string) (string, error) { return "  Vulkan0: " + mxRawName["1"] + "\n", nil }
	if _, _, _, err := vulkanOrderByPCI(req, be, mxCaps(), l); err == nil {
		t.Fatal("mismatched listing accepted")
	}
	// Not for a CUDA build, a selector, or without the opt-in.
	if vulkanPCIOrderApplies(req, &backendInfo{Dialect: "llama"}, mxCaps()) || vulkanPCIOrderApplies(&launchRequest{GPUsFlag: "pci:" + mxNV}, be, mxCaps()) {
		t.Fatal("PCI order applied outside numeric Vulkan --gpus")
	}
}

// A mainline build whose path does not say Vulkan ("build-vk") is the Vulkan
// dialect when its own listing shows only Vulkan devices, so numeric --gpus
// sets GGML_VK_VISIBLE_DEVICES and not CUDA_VISIBLE_DEVICES.
func TestRefineVulkanDialect(t *testing.T) {
	t.Setenv("GGRUN_EXPERIMENTAL_AMD", "1")
	listing := "Available devices:\n  Vulkan0: NVIDIA Test GPU 24G (24810 MiB, 24000 MiB free)\n  Vulkan1: AMD Test GPU B (RADV TEST) (32768 MiB, 32700 MiB free)\n"
	be := &backendInfo{Path: "/x/build-vk/bin/llama-server", Tag: "llama", Identity: "id", Dialect: "llama"}
	if note := refineVulkanDialect(be, func(string) (string, error) { return listing, nil }); note == "" || be.Dialect != "vulkan" || be.Tag != "llama" || be.Identity != "id" {
		t.Fatalf("dialect %s tag %s id %s note %q", be.Dialect, be.Tag, be.Identity, note)
	}
	req := &launchRequest{GPUsFlag: "0"}
	if key, value := gpuVisibilityEnv(req, backendDialect(be)); key != "GGML_VK_VISIBLE_DEVICES" || value != "0" {
		t.Fatalf("visibility %s=%s", key, value)
	}
	// A CUDA build (or one with CUDA and Vulkan) keeps its dialect.
	for _, out := range []string{
		"Available devices:\n  CUDA0: NVIDIA Test GPU 24G (24124 MiB, 23000 MiB free)\n",
		listing + "  CUDA0: NVIDIA Test GPU 24G (24124 MiB, 23000 MiB free)\n",
	} {
		be := &backendInfo{Path: "/x/build/bin/llama-server", Dialect: "llama"}
		if note := refineVulkanDialect(be, func(string) (string, error) { return out, nil }); note != "" || be.Dialect != "llama" {
			t.Fatalf("CUDA build became %s", be.Dialect)
		}
	}
	ik := &backendInfo{Path: "/x/ik/llama-server", Dialect: "llama", IsIK: true}
	if refineVulkanDialect(ik, func(string) (string, error) { return listing, nil }); ik.Dialect != "llama" {
		t.Fatal("ik build changed")
	}
}
