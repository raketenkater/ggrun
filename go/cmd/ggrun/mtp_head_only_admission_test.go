package main

import (
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/raketenkater/ggrun/pkg/detect"
	"github.com/raketenkater/ggrun/pkg/placement"
)

// headOnlyTarget is the yardstick hybrid without its embedded NextN block:
// a 64-block target whose MTP head ships as a separate file.
func headOnlyTarget(t *testing.T) *placement.ModelProfile {
	model := placementMTPYardstick()
	model.NumLayers, model.NextNPredictLayers = 64, 0
	model.NonExpertLayerBytes = model.NonExpertLayerBytes[:64]
	model.Path = filepath.Join(t.TempDir(), "m.gguf")
	return model
}

func headOnlyPlan(sidecar string) *placement.Strategy {
	return &placement.Strategy{ContextSize: 32768, BatchSize: 8192, Parallel: 1, KVPlacement: "gpu", BackendTag: "vulkan",
		Draft: &placement.DraftConfig{Type: placement.DraftMTP, SpecType: "draft-mtp", Path: sidecar, DraftGPU: 0,
			KVTypeDraft: "q4_0", DraftMax: 2,
			HeadOnlyMTP: &placement.MTPHead{WeightsBytes: 4000 * testMiB, NextNPredictLayers: 1,
				HeadCountKV: 4, KeyLength: 256, ValueLength: 256, EmbeddingLength: 5120}}}
}

// The head-only charge is derived from GGUF terms only: weights, NextN KV at
// the draft cache type and the target context, and the larger of the
// target's compute rows and 1 GiB on the draft device; the recurrent
// snapshots and the h_nextn hand-off on each target device that holds memory.
func TestHeadOnlyMTPReservationRows(t *testing.T) {
	model := headOnlyTarget(t)
	strategy := headOnlyPlan("/m/head.gguf")
	kv := placement.EmbeddedMTPContextMB(&placement.ModelProfile{NextNPredictLayers: 1, NumLayers: 1, HeadCountKV: 4, KeyLength: 256, ValueLength: 256}, 32768, "q4_0")
	if kv <= 0 {
		t.Fatal("no NextN KV for the fixture")
	}
	adm := &admissionRows{prefix: "Vulkan", devices: []admissionDevice{{Row: "Vulkan0", View: 0, FreeOK: true, FreeMB: 30000}, {Row: "Vulkan1", View: 1, FreeOK: true, FreeMB: 30000}}}
	target := []preflightDevice{{Name: "Vulkan0", ModelMB: 9000, ComputeMB: 400}, {Name: "Vulkan1", ModelMB: 7000, ComputeMB: 1500}, {Name: "Host", ModelMB: 600}}
	got, err := headOnlyMTPPreflightReservation(adm, model, strategy, target)
	if err != nil {
		t.Fatal(err)
	}
	// rs ceil(2 x 149.625), h_nextn ceil(4 x 5120 x 8193 B)
	want := []preflightDevice{
		{Name: "Vulkan0", ModelMB: 4000, ContextMB: kv, ComputeMB: 1500},
		{Name: "Vulkan0", UnaccountedMB: 300 + 161},
		{Name: "Vulkan1", UnaccountedMB: 300 + 161},
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("head-only MTP charge:\n got  %#v\n want %#v", got, want)
	}
	// Terms that cannot be derived refuse the companion, never charge zero.
	bad := headOnlyPlan("/m/head.gguf")
	bad.Draft.HeadOnlyMTP.HeadCountKV = 0
	if _, err := headOnlyMTPPreflightReservation(adm, model, bad, target); err == nil {
		t.Fatal("unknown NextN KV must refuse the head-only companion")
	}
	bad = headOnlyPlan("/m/head.gguf")
	bad.Draft.DraftGPU = 5
	if _, err := headOnlyMTPPreflightReservation(adm, model, bad, target); err == nil {
		t.Fatal("a draft device outside the map must refuse the head-only companion")
	}
}

// Through preflightPlacement on a gated Vulkan row: the fit tool runs for the
// target only, never for a head-only MTP companion (a fake tool that crashes
// on the companion would reject it); the GGUF charge admits it when it fits
// and drops speculation, keeping the target, when only the target fits.
func TestGatedPreflightNeverRunsFitToolOnHeadOnlyMTP(t *testing.T) {
	fakeAMDGPUSysfs(t, synthAMD, synthAMDT*testMiB, 10*testMiB, "active")
	caps := &detect.Capabilities{GPUs: []detect.GPU{admissionAMD32(0)}}
	model := headOnlyTarget(t)
	model.ModelArch, model.HasSSM = "", 0 // attention-only: no snapshot term
	sidecar := filepath.Join(t.TempDir(), "head.gguf")
	run := func(freeMB int, headOnly bool) (preflightOutcome, []string) {
		be := gatedPreflightFixture(t, `Available devices:\n`+strings.TrimSuffix(amdListing(freeMB), "\n")+`\n`, gatedOracleRows)
		log := filepath.Join(t.TempDir(), "fit.log")
		fit := "#!/bin/sh\necho \"$*\" >> " + log + "\ncase \"$*\" in *" + sidecar + "*) exit 139 ;; esac\nprintf '" + gatedOracleRows + "'\n"
		if err := os.WriteFile(filepath.Join(filepath.Dir(be.Path), "llama-fit-params"), []byte(fit), 0o755); err != nil {
			t.Fatal(err)
		}
		gatedHostFixture(t, synthInventory(true), true)
		plan := headOnlyPlan(sidecar)
		if !headOnly {
			plan.Draft.HeadOnlyMTP = nil
		}
		out := preflightPlacement(&launchRequest{}, be, &configForPreflight{CacheDir: t.TempDir()}, caps, model, plan, []string{be.Path, "-m", model.Path})
		data, _ := os.ReadFile(log)
		return out, strings.Split(strings.TrimSpace(string(data)), "\n")
	}
	roomy, calls := run(30000, true)
	if roomy.CompanionRejected || roomy.DoesNotFit || roomy.Err != nil {
		t.Fatalf("gated, room for the head: %+v", roomy)
	}
	if len(calls) != 1 || strings.Contains(calls[0], sidecar) {
		t.Fatalf("the fit tool must run for the target only, ran: %q", calls)
	}
	// 19,000 MiB free: the target's 17,600 MiB fit, the head's ~5.2 GiB do not.
	if tight, calls := run(19000, true); !tight.CompanionRejected || tight.DoesNotFit || tight.Err != nil || len(calls) != 1 {
		t.Fatalf("gated, room for the target only: %+v (fit runs %q)", tight, calls)
	}
	// Without the head-only facts the companion goes through the tool as
	// before; this one crashes on it and the companion is rejected.
	if old, calls := run(30000, false); !old.CompanionRejected || len(calls) != 2 {
		t.Fatalf("a companion without head-only facts must still be probed: %+v (fit runs %q)", old, calls)
	}
}
