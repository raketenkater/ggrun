package main

import (
	"fmt"
	"os"
	"strings"

	"github.com/raketenkater/ggrun/pkg/detect"
	"github.com/raketenkater/ggrun/pkg/devicelist"
)

// Numeric --gpus on a Vulkan backend, with GGRUN_EXPERIMENTAL_AMD=1 (or the
// mixed-vendor mode): the detected GPUs the indexes name are found among the
// Vulkan loader's raw devices by their PCI address (vulkanRawByPCI), not by
// name and total, and GGML_VK_VISIBLE_DEVICES is set to those raw indexes.
// Without the opt-in nothing here runs.

// vulkanPCIOrderApplies reports a launch this selection is for: the opt-in,
// a Vulkan backend, numeric --gpus, no inventory selection.
func vulkanPCIOrderApplies(req *launchRequest, be *backendInfo, caps *detect.Capabilities) bool {
	if req == nil || req.vendorSelection != nil || req.vulkanVisible != "" || strings.TrimSpace(req.GPUsFlag) == "" || !detect.ExperimentalAMD() {
		return false
	}
	if _, err := parseGPUIndices(req.GPUsFlag); err != nil {
		return false
	}
	return vulkanDeviceOrderApplies(be, caps)
}

// vulkanOrderByPCI is the GGML_VK_VISIBLE_DEVICES value that shows the
// backend exactly the --gpus cards, in --gpus order, found by PCI address and
// checked against the backend's listing under it (count, order, names and
// totals). An error means it could not prove that; the caller keeps the
// name-and-total match.
func vulkanOrderByPCI(req *launchRequest, be *backendInfo, caps *detect.Capabilities, in mixedListers) (key, value, note string, err error) {
	indices, err := parseGPUIndices(req.GPUsFlag)
	if err != nil {
		return "", "", "", err
	}
	byIndex := map[int]detect.GPU{}
	for _, g := range caps.GPUs {
		byIndex[g.Index] = g
	}
	gpus := make([]detect.GPU, 0, len(indices))
	addresses := make([]string, 0, len(indices))
	for _, idx := range indices {
		g, ok := byIndex[idx]
		if !ok {
			return "", "", "", fmt.Errorf("--gpus index %d is not a detected GPU", idx)
		}
		address, ok := detect.CanonicalPCIAddress(g.PCIBusID)
		if !ok {
			return "", "", "", fmt.Errorf("GPU %d (%s) has no PCI address", idx, g.Name)
		}
		gpus = append(gpus, g)
		addresses = append(addresses, address)
	}
	raws, value, listed, err := vulkanRawByPCI(addresses, true, be.Path, in)
	if err != nil {
		return "", "", "", err
	}
	parts := make([]string, len(gpus))
	for k, g := range gpus {
		l := listed[k]
		if l.Index != k || !strings.EqualFold(strings.TrimSpace(l.Name), strings.TrimSpace(raws[k].Name)) || !admissionTotalMatches(l.TotalMB, g.VRAMTotalMB) {
			return "", "", "", fmt.Errorf("under %s=%s the backend's Vulkan%d is %s (%d MiB); GPU %d is %s at %s (%d MiB)",
				vulkanVisibleDevicesKey, value, l.Index, l.Name, l.TotalMB, g.Index, raws[k].Name, addresses[k], g.VRAMTotalMB)
		}
		parts[k] = fmt.Sprintf("Vulkan%d = GPU %d at %s (raw Vulkan %d by %s)", k, g.Index, addresses[k], raws[k].Raw, raws[k].How)
	}
	return vulkanVisibleDevicesKey, value, "Vulkan devices selected by PCI address: " + strings.Join(parts, ", "), nil
}

// refineVulkanDialect, with the opt-in, asks a mainline build whose path does
// not say Vulkan for its devices: Vulkan rows and no CUDA or ROCm rows make it
// the Vulkan dialect, so numeric --gpus sets GGML_VK_VISIBLE_DEVICES instead of
// a CUDA variable the build never reads. Only the dialect changes; the tag
// and the build identity stay. It returns a note when it changed anything.
func refineVulkanDialect(be *backendInfo, list func(path string) (string, error)) string {
	if be == nil || list == nil || !detect.ExperimentalAMD() || be.IsIK || !strings.EqualFold(backendDialect(be), "llama") {
		return ""
	}
	out, err := list(be.Path)
	if err != nil && out == "" {
		return ""
	}
	vulkan, other := countListedDevices(out)
	if vulkan == 0 || other > 0 {
		return ""
	}
	be.Dialect = "vulkan"
	return fmt.Sprintf("%s lists %d Vulkan device(s) and no other GPU backend; using the Vulkan device selection", be.Path, vulkan)
}

// countListedDevices counts a listing's Vulkan devices and those of other GPU
// backends.
func countListedDevices(out string) (vulkan, other int) {
	for _, line := range strings.Split(out, "\n") {
		t := strings.TrimSpace(line)
		switch {
		case vulkanListedDevice.MatchString(line):
			vulkan++
		case strings.HasPrefix(t, "CUDA") || strings.HasPrefix(t, "ROCm") || strings.HasPrefix(t, "HIP") || strings.HasPrefix(t, "SYCL") || strings.HasPrefix(t, "Metal"):
			if _, rest, ok := strings.Cut(t, ":"); ok && strings.Contains(rest, "MiB") {
				other++
			}
		}
	}
	return vulkan, other
}

// listBackendDevices is the backend's whole default listing.
func listBackendDevices(path string) (string, error) {
	res := devicelist.Run(devicelist.Probe{Binary: path, Env: vulkanListingEnv("", false), Timeout: devicelist.DefaultTimeout})
	if res.Output == "" && res.Err != nil {
		return "", fmt.Errorf("%s --list-devices: %w", path, res.Err)
	}
	return res.Output, nil
}

// applyVulkanPCIOrder is the launch's step: it exports the PCI selection and
// reports whether it did; on failure it says why and the caller keeps the
// name-and-total match.
func applyVulkanPCIOrder(req *launchRequest, be *backendInfo, caps *detect.Capabilities, in mixedListers) bool {
	if !vulkanPCIOrderApplies(req, be, caps) {
		return false
	}
	key, value, note, err := vulkanOrderByPCI(req, be, caps, in)
	if err != nil {
		fmt.Fprintf(os.Stderr, "[launch] the --gpus cards could not be found among the Vulkan devices by PCI address (%v); matching them by name and memory\n", err)
		return false
	}
	if err := os.Setenv(key, value); err != nil {
		return false
	}
	fmt.Fprintf(os.Stderr, "[launch] %s\n", note)
	fmt.Printf("[launch] Vulkan device order: %s=%s (by PCI address)\n", key, value)
	return true
}
