package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/raketenkater/ggrun/pkg/detect"
	"github.com/raketenkater/ggrun/pkg/placement"
)

// Golden launch plans for a host with six 32 GiB AMD cards on a HIP build, and
// one NVIDIA pass-through argv. They record what the planner does today, right
// or wrong, so a planner change shows up as a reviewed difference. Everything
// is synthetic: hardware, model profiles (sizes taken from real GGUF headers)
// and backends.
//
// Regenerate (Linux only):
//
//	go test ./cmd/ggrun -run TestGoldenPlanAMDMatrix -update-amd-plans

var updateAMDPlans = flag.Bool("update-amd-plans", false, "rewrite testdata/amd_plans_golden.json")

const amdPlanGoldenPath = "testdata/amd_plans_golden.json"

// Link widths of the six cards, in address order.
var amdPlanLinks = [6]int{8, 8, 4, 4, 16, 1}

const (
	amdPlanCardMB = 32752
	// A build whose source commit has a reviewed lazy lookup-table loader.
	amdPlanLazyVersion = "version: 1 (commit 425badfe)"
)

type amdPlanCase struct {
	name  string
	model func() *placement.ModelProfile
	cards int  // AMD cards selected; 0 is the NVIDIA inventory case
	lazy  bool // the backend has a reviewed lazy lookup-table loader
	args  []string
	local bool // a local loader contract covers the backend and prefers paged tables

	planner string                   // GGRUN_PLANNER; the fields below are for the default
	layout  string                   // GGRUN_PLANNER_LAYOUT
	links   []int                    // link widths instead of amdPlanLinks
	results []placement.LayoutResult // saved layout results
}

type amdPlanRecord struct {
	goldenPlanRecord
	EnvUnset []string `json:"environment_unset,omitempty"`
	Layout   string   `json:"layout,omitempty"`
}

func amdPlanCases() []amdPlanCase {
	var cases []amdPlanCase
	// The general planner's plans. The card-subset planner's follow at the end.
	add := func(name string, model func() *placement.ModelProfile, cards int, lazy bool) {
		cases = append(cases,
			amdPlanCase{name: name + "/auto", model: model, cards: cards, lazy: lazy, planner: "general"},
			amdPlanCase{name: name + "/ctx-204800", model: model, cards: cards, lazy: lazy, planner: "general", args: []string{"--ctx-size", "204800"}})
	}
	add("amd6/moe-ngram", amdPlanMoENgram, 6, false)
	add("amd6/moe-lookup", amdPlanMoELookup, 6, false)
	add("amd6/moe-lookup/lazy-loader", amdPlanMoELookup, 6, true)
	add("amd6/dense-27b", amdPlanDense27B, 6, false)
	add("amd1/moe-ngram", amdPlanMoENgram, 1, false)
	add("amd2/moe-ngram", amdPlanMoENgram, 2, false)
	add("amd3/moe-ngram", amdPlanMoENgram, 3, false)
	add("amd1/moe-small", amdPlanMoESmall, 1, false)
	for _, cards := range []int{3, 6} {
		name := fmt.Sprintf("amd%d/moe-ngram/local-contract", cards)
		cases = append(cases,
			amdPlanCase{name: name + "/auto", model: amdPlanMoENgram, cards: cards, local: true, planner: "general"},
			amdPlanCase{name: name + "/ctx-204800", model: amdPlanMoENgram, cards: cards, local: true, planner: "general", args: []string{"--ctx-size", "204800"}})
	}
	// A long hand-typed argv: the pass-through flags and the plan must not move.
	cases = append(cases, amdPlanCase{name: "nvidia24/dense-30b/typed-argv", model: amdPlanDense30B, args: strings.Fields(
		"--gpus 0 --spec off --no-swa-full -ctx 262144 --kv-quality q8_0 --calibrate off --spec-type draft-dflash " +
			"--model-draft /models/draft.gguf --device-draft CUDA0 --spec-draft-ngl 99 --spec-draft-n-max 5 --host 172.17.0.1")})
	return append(cases, amdPlanSubsetCases()...)
}

// amdPlanRuns expands (count, value) pairs into per-layer byte sizes.
func amdPlanRuns(pairs ...int64) []int64 {
	var out []int64
	for i := 0; i+1 < len(pairs); i += 2 {
		for n := int64(0); n < pairs[i]; n++ {
			out = append(out, pairs[i+1])
		}
	}
	return out
}

// amdPlanDense30B is about 19 GiB of Q5_K_M weights with a sliding window on
// three of every four layers.
func amdPlanDense30B() *placement.ModelProfile {
	m := &placement.ModelProfile{
		Path: "synthetic/dense-30b.gguf", Basename: "dense-30b", ModelArch: "llama", QuantType: "Q5_K_M",
		SizeBytes: 19811400416, TotalSizeMB: 18894, NumLayers: 52, NumParams: 32638042112,
		ContextSize: 1048576, CTXTrain: 1048576,
		HiddenSize: 6656, EmbeddingLength: 6656, FeedForwardLength: 19968,
		HeadCount: 32, HeadCountKV: 2, KeyLength: 128, ValueLength: 128,
		VocabSize: 202048, SlidingWindow: 2048,
		NonExpertBytes: 19798262016, TokenEmbdBytes: 924571648, OutputBytes: 1103182080,
		NonExpertLayerBytes: amdPlanRuns(
			6, 350679040, 2, 332801024, 1, 350679040, 2, 332801024, 1, 350679040, 2, 332801024, 1, 350679040, 2, 332801024,
			1, 350679040, 2, 332801024, 1, 350679040, 2, 332801024, 1, 350679040, 2, 332801024, 1, 350679040, 2, 332801024,
			1, 350679040, 2, 332801024, 1, 350679040, 2, 332801024, 1, 350679040, 2, 332801024, 1, 350679040, 2, 332801024,
			1, 350679040, 2, 332801024, 8, 350679040,
		),
	}
	for il := 0; il < m.NumLayers; il++ {
		windowed := 1
		if il%4 == 3 {
			windowed = 0
		}
		m.SWAPattern = append(m.SWAPattern, windowed)
	}
	return m
}

// amdPlanNgramTableBytes is the model's one n-gram table. The parser reports
// it as a lookup tier; without a loader contract it plans as embedding weights.
const amdPlanNgramTableBytes = 54400261120

func amdPlanMoENgram() *placement.ModelProfile {
	return &placement.ModelProfile{
		Path: "synthetic/moe-ngram.gguf", Basename: "moe-ngram",
		SizeBytes:      119272482624,
		TotalSizeMB:    113748,
		NumLayers:      48,
		NumParams:      2529689600,
		IsMoE:          true,
		NumExperts:     512,
		ContextSize:    262144,
		HiddenSize:     2560,
		HeadCount:      24,
		HeadCountKV:    2,
		KeyLength:      256,
		ValueLength:    256,
		VocabSize:      248320,
		TokenizerModel: "gpt2",
		TokenizerPre:   "qwen35",
		ExpertBytes:    60598737920,
		NonExpertBytes: 58662720000 - amdPlanNgramTableBytes,
		TokenEmbdBytes: 54737976320 - amdPlanNgramTableBytes,
		OutputBytes:    521472000,
		ShexpBytes:     213867520,
		ExpertAuxBytes: 251658240,
		ExpertLayerBytes: amdPlanRuns(
			2, 1223408640, 1, 1224202240, 1, 1223408640, 2, 1472445440, 1, 1223408640, 1, 1118551040,
			1, 777763840, 1, 1013693440, 1, 777763840, 1, 1118551040, 2, 1223408640, 1, 1118551040,
			4, 1472445440, 2, 1223408640, 1, 1118551040, 1, 1223408640, 1, 1118551040, 3, 1223408640,
			3, 1472445440, 1, 1367587840, 1, 1472445440, 1, 1367587840, 1, 1472445440, 2, 1367587840,
			1, 1223408640, 1, 1472445440, 4, 1223408640, 3, 1118551040, 2, 1223408640, 1, 1472445440),
		RoutedExpertLayerBytes: amdPlanRuns(
			4, 1218969600, 2, 1468006400, 1, 1218969600, 1, 1114112000, 1, 773324800, 1, 1009254400,
			1, 773324800, 1, 1114112000, 2, 1218969600, 1, 1114112000, 4, 1468006400, 2, 1218969600,
			1, 1114112000, 1, 1218969600, 1, 1114112000, 3, 1218969600, 3, 1468006400, 1, 1363148800,
			1, 1468006400, 1, 1363148800, 1, 1468006400, 2, 1363148800, 1, 1218969600, 1, 1468006400,
			4, 1218969600, 3, 1114112000, 2, 1218969600, 1, 1468006400),
		ShexpLayerBytes:     amdPlanRuns(2, 4439040, 1, 5232640, 45, 4439040),
		ExpertAuxLayerBytes: amdPlanRuns(48, 5242880),
		NonExpertLayerBytes: amdPlanRuns(
			1, 66601856, 1, 101704576, 1, 76759936, 1, 58473472, 3, 66601856, 1, 58473472, 3, 66601856,
			1, 58473472, 3, 66601856, 1, 58473472, 3, 66601856, 1, 58473472, 3, 66601856, 1, 58473472,
			3, 66601856, 1, 58473472, 3, 66601856, 1, 58473472, 3, 66601856, 1, 58473472, 3, 66601856,
			1, 58473472, 3, 66601856, 1, 58473472, 3, 66601856, 1, 58473472),
		EmbeddingLength:           2560,
		RopeDim:                   64,
		HasSSM:                    1,
		FullAttnInterval:          4,
		HasShexp:                  1,
		CTXTrain:                  262144,
		ModelArch:                 "qwen4exp",
		ExpertUsedCount:           10,
		ExpertFF:                  640,
		ExpertSharedFF:            640,
		ExpertSharedCount:         1,
		ExpertSharedCountInferred: true,
		LeadingDenseInferred:      true,
		HyperConnectionCount:      4,
		SSMConvKernel:             4,
		SSMStateSize:              128,
		SSMGroupCount:             16,
		SSMInnerSize:              6144,
		SSMTimeStepRank:           48,
		RecurrentState:            1,
		SparseLookupBytes:         amdPlanNgramTableBytes,
		SparseLookupKind:          "ngram",
		SparseLookupEmbedFallback: true,
		SparseLookupRanges:        []placement.SparseLookupRange{{Shard: "moe-ngram-00004-of-00004.gguf", Offset: 192, Bytes: amdPlanNgramTableBytes}},
	}
}

func amdPlanMoELookup() *placement.ModelProfile {
	return &placement.ModelProfile{
		Path: "synthetic/moe-lookup.gguf", Basename: "moe-lookup",
		SizeBytes:      248991542784,
		TotalSizeMB:    237457,
		NumLayers:      40,
		NumParams:      5518131200,
		IsMoE:          true,
		NumExperts:     384,
		ContextSize:    1048576,
		HiddenSize:     5120,
		HeadCount:      64,
		HeadCountKV:    1,
		KeyLength:      512,
		ValueLength:    512,
		VocabSize:      129280,
		TokenizerModel: "gpt2",
		TokenizerPre:   "joyai-llm",
		ExpertBytes:    133046599680,
		NonExpertBytes: 5343807488,
		TokenEmbdBytes: 455065600,
		OutputBytes:    455065600,
		ShexpBytes:     973209600,
		ExpertAuxBytes: 314572800,
		ExpertLayerBytes: amdPlanRuns(
			7, 2997043200, 2, 3173990400, 1, 2997043200, 1, 3527884800, 2, 3350937600, 2, 2997043200,
			1, 3350937600, 1, 2997043200, 1, 3634053120, 1, 3527884800, 1, 3634053120, 2, 2997043200,
			1, 3527884800, 1, 3669442560, 1, 3350937600, 1, 3527884800, 1, 3669442560, 1, 3634053120,
			1, 3527884800, 1, 3350937600, 1, 2997043200, 2, 3350937600, 1, 3669442560, 2, 3634053120,
			2, 3350937600, 1, 3811000320, 1, 3952558080),
		RoutedExpertLayerBytes: amdPlanRuns(
			7, 2972712960, 2, 3149660160, 1, 2972712960, 1, 3503554560, 2, 3326607360, 2, 2972712960,
			1, 3326607360, 1, 2972712960, 1, 3609722880, 1, 3503554560, 1, 3609722880, 2, 2972712960,
			1, 3503554560, 1, 3645112320, 1, 3326607360, 1, 3503554560, 1, 3645112320, 1, 3609722880,
			1, 3503554560, 1, 3326607360, 1, 2972712960, 2, 3326607360, 1, 3645112320, 2, 3609722880,
			2, 3326607360, 1, 3786670080, 1, 3928227840),
		ShexpLayerBytes:     amdPlanRuns(40, 24330240),
		ExpertAuxLayerBytes: amdPlanRuns(40, 7864320),
		NonExpertLayerBytes: amdPlanRuns(
			1, 94472704, 1, 202689024, 1, 115905536, 5, 94472704, 1, 115905536, 5, 94472704, 1, 224121856,
			5, 94472704, 1, 110662656, 3, 94472704, 1, 105286144, 3, 94472704, 1, 105286144, 3, 94472704,
			1, 105286144, 3, 94472704, 1, 105286144, 3, 94472704),
		EmbeddingLength:      5120,
		QLoraRank:            1280,
		RopeDim:              64,
		SlidingWindow:        128,
		HasShexp:             1,
		CTXTrain:             1048576,
		ModelArch:            "deepseek41",
		ExpertUsedCount:      6,
		SparseLookupBytes:    110595290400,
		SparseLookupKind:     "engram",
		ExpertFF:             2304,
		ExpertSharedCount:    1,
		LeadingDenseInferred: true,
		HyperConnectionCount: 4,
		RecurrentState:       1,
		SparseLookupRanges:   []placement.SparseLookupRange{{Shard: "moe-lookup-00003-of-00007.gguf", Offset: 192, Bytes: 110595290400}},
	}
}

// amdPlanMoESmall is about 18 GiB of weights, which one card holds together
// with 204,800 tokens but not with the model's full context.
func amdPlanMoESmall() *placement.ModelProfile {
	const layers, expert, rest, embedding = 48, 330 << 20, 30 << 20, 610 << 20
	return &placement.ModelProfile{
		Path: "synthetic/moe-small.gguf", Basename: "moe-small", ModelArch: "qwen3moe", QuantType: "Q4_K_M", IsMoE: true,
		SizeBytes: layers*(expert+rest) + 2*embedding, TotalSizeMB: (layers*(expert+rest) + 2*embedding) >> 20,
		NumLayers: layers, NumParams: 30e9, NumExperts: 128, ExpertUsedCount: 8, ContextSize: 262144, CTXTrain: 262144,
		HiddenSize: 2048, EmbeddingLength: 2048, FeedForwardLength: 6144, ExpertFF: 768,
		HeadCount: 32, HeadCountKV: 4, KeyLength: 128, ValueLength: 128, VocabSize: 151936,
		ExpertBytes: layers * expert, NonExpertBytes: layers*rest + 2*embedding, TokenEmbdBytes: embedding, OutputBytes: embedding,
		ExpertLayerBytes: amdPlanRuns(layers, expert), RoutedExpertLayerBytes: amdPlanRuns(layers, expert), NonExpertLayerBytes: amdPlanRuns(layers, rest),
	}
}

func amdPlanDense27B() *placement.ModelProfile {
	return &placement.ModelProfile{
		Path: "synthetic/dense-27b.gguf", Basename: "dense-27b",
		SizeBytes:      16564259744,
		TotalSizeMB:    15797,
		NumLayers:      65,
		NumParams:      26738688000,
		ContextSize:    262144,
		HiddenSize:     5120,
		HeadCount:      24,
		HeadCountKV:    4,
		KeyLength:      256,
		ValueLength:    256,
		VocabSize:      248320,
		TokenizerModel: "gpt2",
		TokenizerPre:   "qwen35",
		NonExpertBytes: 16553263104,
		TokenEmbdBytes: 715161600,
		OutputBytes:    1042944000,
		NonExpertLayerBytes: amdPlanRuns(
			1, 213023616, 1, 218553216, 1, 214375296, 1, 226060288, 1, 217160576, 1, 224861056, 1, 221338496,
			1, 209102848, 1, 213392256, 1, 211590016, 1, 218307456, 1, 207013888, 1, 208968576, 1, 197622656,
			1, 189553536, 1, 202098688, 1, 206674816, 1, 212245376, 1, 205691776, 1, 207013888, 1, 216177536,
			1, 221338496, 1, 228301696, 1, 215246848, 1, 248781696, 1, 268032896, 1, 252713856, 1, 230688768,
			1, 222075776, 1, 207657856, 1, 220928896, 1, 212461568, 1, 222075776, 1, 213228416, 1, 220928896,
			1, 219670528, 1, 223878016, 1, 211753856, 1, 231906176, 1, 218974208, 1, 239606656, 1, 223878016,
			1, 225680256, 1, 207136768, 1, 210606976, 1, 206674816, 1, 211590016, 1, 204351488, 1, 210606976,
			1, 219945856, 1, 248781696, 1, 226510848, 1, 243374976, 1, 252386176, 1, 239606656, 1, 248096768,
			1, 268032896, 2, 255662976, 1, 248793088, 1, 263854976, 1, 255662976, 1, 263854976, 1, 282298368,
			1, 351008768),
		EmbeddingLength:    5120,
		FeedForwardLength:  17408,
		RopeDim:            64,
		HasSSM:             1,
		FullAttnInterval:   4,
		CTXTrain:           262144,
		ModelArch:          "qwen35",
		NextNPredictLayers: 1,
		SSMConvKernel:      4,
		SSMStateSize:       128,
		SSMGroupCount:      16,
		SSMInnerSize:       6144,
		SSMTimeStepRank:    48,
		RecurrentState:     1,
	}
}

// amdPlanHost turns in into an AMD case's host: detected as six AMD cards with
// about 240 GB of RAM, the PCI inventory a sysfs fixture and a HIP listing of
// the selected cards.
func amdPlanHost(t *testing.T, in *planInputs, selected int, links []int, root string) {
	t.Helper()
	if links == nil {
		links = amdPlanLinks[:]
	}
	in.Detect = func() (*detect.Capabilities, error) {
		caps, err := planLaunchSilentInventory(filepath.Join(root, "inventory.json"))
		if err != nil {
			return nil, err
		}
		caps.GPUs = vulkaninfoMI50Caps(len(amdPlanLinks)).GPUs
		caps.RAM = detect.RAMInfo{TotalMB: 245760, FreeMB: 235520}
		return caps, nil
	}
	read := sysfsDisplays(t, root, nil)
	in.HostDisplays = func() []detect.PCIDisplay {
		displays := read()
		k := 0
		for i := range displays {
			if displays[i].Vendor != "amd" {
				continue
			}
			displays[i].VRAMTotalMB, displays[i].LinkGen, displays[i].LinkWidth = amdPlanCardMB, 3, links[k]
			k++
		}
		return displays
	}
	in.ListUnderEnv = func(string, []string) (string, error) {
		return mi50HIPListing(make([]int, selected)), nil
	}
}

// amdPlanLocalContract gives be a build on disk and a local contract that
// matches it. The paths are relative, so the plan names no temporary folder.
func amdPlanLocalContract(t *testing.T, be *backendInfo) {
	t.Helper()
	be.Path = filepath.Join("engine", "llama-server")
	for _, name := range []string{"llama-server", "llama-fit-params"} {
		amdPlanWrite(t, filepath.Join("engine", name), name, 0o755)
	}
	amdPlanWriteContract(t, "engine")
}

// amdPlanWriteContract writes the local contract of the build in dir, below the
// current folder.
func amdPlanWriteContract(t *testing.T, dir string) {
	t.Helper()
	t.Setenv("LLM_CONFIG", filepath.Join("config", "config"))
	sums := map[string]string{}
	for _, name := range []string{"llama-server", "llama-fit-params"} {
		data, err := os.ReadFile(filepath.Join(dir, name))
		if err != nil {
			t.Fatal(err)
		}
		sum := sha256.Sum256(data)
		sums[name] = hex.EncodeToString(sum[:])
	}
	amdPlanWrite(t, filepath.Join("config", localSparseLookupLoadersFile), localContractsJSON(t, map[string]any{
		"id":        "golden-lazy/v1",
		"server":    map[string]string{"llama-server": sums["llama-server"]},
		"fit":       map[string]string{"llama-fit-params": sums["llama-fit-params"]},
		"kinds":     []string{"ngram"},
		"platforms": []string{"linux"},
		"flag":      placement.SparseLookupLazyFlag,
		"oracle":    string(sparseLookupOracleInclusiveV1),
		"prefer":    "paged",
		"review":    "synthetic",
	}), 0o644)
}

func amdPlanWrite(t *testing.T, path, content string, mode os.FileMode) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(content), mode); err != nil {
		t.Fatal(err)
	}
}

// amdPlanDryRun plans one case the way cmdDryRun does.
func amdPlanDryRun(t *testing.T, c amdPlanCase) amdPlanRecord {
	t.Helper()
	record := amdPlanRecord{goldenPlanRecord: goldenPlanRecord{Case: c.name}}
	// A relative cache: the plan can name a chat template under it, and the
	// launch scope hashes that path.
	t.Chdir(t.TempDir())
	t.Setenv("LLM_CACHE_DIR", "cache")
	t.Setenv("GGRUN_PLANNER", c.planner)
	t.Setenv("GGRUN_PLANNER_LAYOUT", c.layout)
	for _, result := range c.results {
		saveLayoutResult(t, "cache", result)
	}
	goldenPlanUnsetenv(t, "CUDA_VISIBLE_DEVICES", "GGML_VK_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL")

	root := fakeMI50Sysfs(t, len(amdPlanLinks), false)
	saved := amdgpuSysfsRoot
	amdgpuSysfsRoot = root
	t.Cleanup(func() { amdgpuSysfsRoot = saved })
	inventory := filepath.Join(root, "inventory.json")
	// The AMD cases take only the CPU from this; the NVIDIA case all of it.
	if err := os.WriteFile(inventory, []byte(goldenPlanInventories["gpu24"]), 0o600); err != nil {
		t.Fatal(err)
	}

	model := c.model()
	record.Args = append([]string{}, c.args...)
	if c.cards > 0 {
		var tokens []string
		for k := 0; k < c.cards; k++ {
			tokens = append(tokens, "amd:"+string(rune('0'+k)))
		}
		record.Args = append(record.Args, "--gpus", strings.Join(tokens, ","))
	}
	args := append([]string{model.Path}, record.Args...)
	if c.cards == 0 {
		args = append(args, "--inventory", inventory)
	}
	req, err := parseLaunchArgs(append(args, "--emit-server-argv-json"))
	if err != nil {
		record.Outcome, record.Error = "parse-error", err.Error()
		return record
	}
	be := goldenPlanBackend(t, "")
	if c.lazy {
		be.Version = amdPlanLazyVersion
	}
	if c.local {
		amdPlanLocalContract(t, be)
	}
	in := goldenPlanInputs(t, c.name, model, be, nil)
	in.Inventory = planLaunchSilentInventory
	if c.cards > 0 {
		amdPlanHost(t, &in, c.cards, c.links, root)
	}
	plan, planErr := planLaunch(req, in)
	switch {
	case planErr != nil:
		if !goldenPlanIsPlacementError(planErr) {
			t.Fatalf("%s: %s", c.name, planErr.Message)
		}
		record.Outcome, record.Error = "placement-error", planErr.Err.Error()
	case plan.Refusal != nil:
		record.Outcome, record.Error = "fit-refusal", plan.Refusal.Message
	default:
		record.Outcome = "plan"
		record.Plan = goldenPlanJSONOf(plan)
		record.EnvUnset, record.Layout = plan.EnvUnset, plan.Strategy.LayoutNote
		if got := plan.Strategy.SparseLookupPolicy; c.local && got != placement.SparseLookupPaged {
			t.Errorf("%s: lookup policy %q, want paged", c.name, got)
		}
	}
	return record
}

func TestGoldenPlanAMDMatrix(t *testing.T) {
	launchOrderTestEnv(t) // skips off Linux
	var records []amdPlanRecord
	for _, c := range amdPlanCases() {
		var first, second []byte
		t.Run(c.name, func(t *testing.T) {
			selectorsOn(t)
			goldenPlanStubLiveVRAM(t)
			record := amdPlanDryRun(t, c)
			records = append(records, record)
			var err error
			if first, err = json.Marshal(record); err != nil {
				t.Fatal(err)
			}
			if second, err = json.Marshal(amdPlanDryRun(t, c)); err != nil {
				t.Fatal(err)
			}
		})
		if !bytes.Equal(first, second) {
			t.Errorf("%s: two identical dry runs disagree\nfirst:  %s\nsecond: %s", c.name, first, second)
		}
		// Every t.TempDir path of this test carries its name.
		if bytes.Contains(first, []byte("TestGoldenPlanAMDMatrix")) {
			t.Errorf("%s: plan carries a temporary path: %s", c.name, first)
		}
	}
	if t.Failed() {
		return
	}

	got, err := json.MarshalIndent(records, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	got = append(got, '\n')
	if *updateAMDPlans {
		if err := os.WriteFile(amdPlanGoldenPath, got, 0o644); err != nil {
			t.Fatal(err)
		}
		return
	}
	want, err := os.ReadFile(amdPlanGoldenPath)
	if err != nil {
		t.Fatalf("%v; write it with -update-amd-plans", err)
	}
	if bytes.Equal(got, want) {
		return
	}
	gotLines, wantLines := strings.Split(string(got), "\n"), strings.Split(string(want), "\n")
	for i := 0; i < min(len(gotLines), len(wantLines)); i++ {
		if gotLines[i] != wantLines[i] {
			t.Errorf("first difference at line %d\nwant: %s\ngot:  %s", i+1, wantLines[i], gotLines[i])
			break
		}
	}
	t.Fatalf("launch plans differ from %s; if the change is intended, regenerate with -update-amd-plans", amdPlanGoldenPath)
}
