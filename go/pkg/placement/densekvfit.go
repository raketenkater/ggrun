package placement

import (
	"fmt"
	"strings"

	"github.com/raketenkater/ggrun/pkg/detect"
)

// Dense CPU offload is admitted by a pooled check (all free VRAM plus free RAM
// against the whole plan), so KV the plan assigns to a GPU was never compared
// with that GPU. The per-device ledger is the account that does: a device that
// carries KV and has negative slack cannot hold its share, whatever the pool
// says. The automatic context search treats such a candidate as not fitting,
// so it lowers the context or moves KV to the host; dry run refuses it.

// DenseOffloadKVOverflow lists the devices of a dense CPU-offload plan whose
// ledger carries KV and has negative slack. Other plan types return nil.
func DenseOffloadKVOverflow(s *Strategy, ledger *ResourceLedger) []DeviceResourceLedger {
	if s == nil || ledger == nil || s.Type != DenseCPUOffload {
		return nil
	}
	var over []DeviceResourceLedger
	for _, device := range ledger.Devices {
		if device.ContextMB > 0 && device.SlackMB < 0 {
			over = append(over, device)
		}
	}
	return over
}

// FormatKVOverflow names each overflowing device with its KV and slack.
func FormatKVOverflow(over []DeviceResourceLedger) string {
	parts := make([]string, 0, len(over))
	for _, device := range over {
		parts = append(parts, fmt.Sprintf("CUDA%d KV %d MiB, slack %d MiB", device.GPU, device.ContextMB, device.SlackMB))
	}
	return strings.Join(parts, "; ")
}

// denseOffloadKVFitError prices one resolved dense CPU-offload candidate on
// the per-device ledger and refuses it when KV on a GPU does not fit there.
func denseOffloadKVFitError(caps *detect.Capabilities, model *ModelProfile, s *Strategy, opts Options) error {
	if s == nil || s.Type != DenseCPUOffload || s.KVPlacement == "cpu" {
		return nil
	}
	ledger := BuildResourceLedger(caps, model, s, opts)
	if over := DenseOffloadKVOverflow(s, &ledger); len(over) > 0 {
		return fmt.Errorf("dense CPU offload KV does not fit its GPU at ctx %d (%s)", s.ContextSize, FormatKVOverflow(over))
	}
	return nil
}

// backendFitMarginMB is what llama.cpp's --fit leaves free on each GPU.
const backendFitMarginMB = 1024

// raisedContextReserveMB is the host RAM a raised plan leaves free when the
// launcher names no reserve of its own (its default --cgroup-headroom).
const raisedContextReserveMB = 4096

// raisedContextHostFitError refuses a plan raised to the minimum context per
// agent when the RAM it relies on is not there. The pooled check of a dense
// CPU offload counts free VRAM and free RAM together, so a cache placed in RAM
// was never compared with the RAM itself. It also records the host footprint
// of such a plan, which sizes the prompt cache and the containment check.
func raisedContextHostFitError(caps *detect.Capabilities, model *ModelProfile, s *Strategy, totalSizeMB, kvTotalMB int, opts Options) error {
	switch s.Type {
	case CPUOnly, MoEOffload:
	case DenseCPUOffload:
		cudaOverheadMB, computeBufMB := perGPUOverheadMB(caps, model, s, opts)
		roomMB := 0
		for _, g := range caps.GPUs {
			roomMB += max(0, g.VRAMFreeMB()-cudaOverheadMB-computeBufMB-backendFitMarginMB)
		}
		onGPUsMB, cpuKVMB := totalSizeMB+kvTotalMB, 0
		if s.KVPlacement == "cpu" {
			onGPUsMB, cpuKVMB = totalSizeMB, kvTotalMB
		}
		spillMB := max(0, onGPUsMB-roomMB)
		if spillMB > 0 && !s.BackendSupportsFit {
			return fmt.Errorf("%d MiB do not fit on the GPUs and the backend cannot fit layers itself", spillMB)
		}
		s.PlannedHostFootprintMB = residentHostFootprintMB(model, s.UBatchSize, totalSizeMB, cpuKVMB,
			s.MaxCheckpoints, s.Parallel, s.ContextSize, s.MeasuredCheckpointMB) + spillMB
	default:
		return nil
	}
	reserveMB := opts.HostGrowthReserveMB
	if reserveMB <= 0 && opts.RAMHeadroomMB <= 0 {
		reserveMB = raisedContextReserveMB
	}
	if needMB := s.PlannedHostFootprintMB + reserveMB; needMB > caps.RAM.FreeMB {
		return fmt.Errorf("ctx %d needs %d MiB of host RAM with the reserve; %d MiB is available", s.ContextSize, needMB, caps.RAM.FreeMB)
	}
	return nil
}
