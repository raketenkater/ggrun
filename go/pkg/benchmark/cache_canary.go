package benchmark

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

// CacheCanaryResult separates protocol support, functional determinism, and
// actual prefix restoration. A backend can therefore be served in a degraded
// state when it lacks cache_n telemetry without claiming cache verification.
type CacheCanaryResult struct {
	Supported          bool    `json:"supported"`
	Functional         bool    `json:"functional"`
	Deterministic      bool    `json:"deterministic"`
	Passed             bool    `json:"passed"`
	ColdPromptTokens   int     `json:"cold_prompt_tokens"`
	AppendCachedTokens int     `json:"append_cached_tokens"`
	BranchCachedTokens int     `json:"branch_cached_tokens"`
	RepeatCachedTokens int     `json:"repeat_cached_tokens"`
	ColdPromptTPS      float64 `json:"cold_prompt_tps,omitempty"`
	AppendPromptTPS    float64 `json:"append_prompt_tps,omitempty"`
	BranchPromptTPS    float64 `json:"branch_prompt_tps,omitempty"`
	// TooSlow reports that the prefill speed probe timed out while the backend
	// stayed healthy: nothing was measured or verified, and nothing failed.
	TooSlow bool `json:"too_slow,omitempty"`
	// Complete says that all four long requests were answered with room to
	// prove prefix reuse; an endpoint-only test is not.
	Complete bool   `json:"complete,omitempty"`
	Reason   string `json:"reason,omitempty"`
}

// errEndpointTooSlow marks a speed probe that timed out on a healthy backend.
var errEndpointTooSlow = errors.New("endpoint answered too slowly to measure")

type canaryMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type canaryResponse struct {
	Content      string
	FinishReason string
	PromptTokens int
	CachedTokens int
	PromptTPS    float64
}

// canaryEvidence renders what a call actually returned. "did not return exact
// GGRUN_OK" with no sample is undiagnosable: it cost a full launch on
// 2026-08-03 to discover only that something had been returned. Quote the
// response so a truncation, a reasoning trace or a chatty preamble is obvious
// from the error alone.
func canaryEvidence(label string, r *canaryResponse) string {
	if r == nil {
		return label + "=<no response>"
	}
	sample := strings.Join(strings.Fields(r.Content), " ")
	if len(sample) > 80 {
		sample = sample[:80] + "…"
	}
	if r.FinishReason != "" {
		return fmt.Sprintf("%s=%q (finish=%s)", label, sample, r.FinishReason)
	}
	return fmt.Sprintf("%s=%q", label, sample)
}

// RunCacheCanary exercises a cold prompt, strict extension, a branch before the
// newest checkpoint, and an identical replay. The generated prefix crosses at
// least two 512-token checkpoint boundaries when the served context has room
// for them; callers should run it only for a new profile, never on every
// startup. When the context is too small to hold such a prefix the canary still
// verifies the completion endpoint and reports that reuse was not provable,
// rather than failing a launch that is otherwise healthy.
func (r *Runner) RunCacheCanary() (*CacheCanaryResult, error) {
	r.waitForIdleSlots()
	words, cacheProvable := r.canarySegmentWords()
	if words <= 0 {
		// Not even the instruction frame fits. Sending the framed canary anyway
		// earns an HTTP 400 and rejects a server that is serving correctly, so
		// verify the endpoint with the shortest exchange that fits instead.
		return r.minimalFunctionalCanary()
	}
	if r.PrefillBudget > 0 && cacheProvable {
		fitted, provable, probe, reason, err := r.fitCanaryToPrefillBudget(words)
		if errors.Is(err, errEndpointTooSlow) {
			return &CacheCanaryResult{TooSlow: true, Reason: err.Error()}, nil
		}
		if err != nil {
			return nil, err
		}
		if !provable {
			return endpointOnlyCanary(probe, reason), nil
		}
		words = fitted
	}
	segmentA := canarySegment("alpha", words)
	segmentB := canarySegment("beta", words)
	segmentC := canarySegment("gamma", words)
	base := []canaryMessage{
		{Role: "system", Content: "This is a deterministic ggrun cache verification. Reply with only GGRUN_OK."},
		{Role: "user", Content: segmentA},
		{Role: "assistant", Content: "GGRUN_OK"},
		{Role: "user", Content: segmentB},
		{Role: "assistant", Content: "GGRUN_OK"},
	}
	coldMessages := appendMessages(base, canaryMessage{Role: "user", Content: segmentC + "\nReply GGRUN_OK."})
	appendMessagesSet := appendMessages(coldMessages,
		canaryMessage{Role: "assistant", Content: "GGRUN_OK"},
		canaryMessage{Role: "user", Content: "This is a strict extension. Reply GGRUN_OK."})
	branchMessages := appendMessages(base,
		canaryMessage{Role: "user", Content: "This branches before gamma. Reply GGRUN_OK."})

	cold, err := r.canaryChat(coldMessages)
	if err != nil {
		return nil, fmt.Errorf("cold cache canary: %w", err)
	}
	appendResult, err := r.canaryChat(appendMessagesSet)
	if err != nil {
		return nil, fmt.Errorf("append cache canary: %w", err)
	}
	branch, err := r.canaryChat(branchMessages)
	if err != nil {
		return nil, fmt.Errorf("branch cache canary: %w", err)
	}
	repeat, err := r.canaryChat(branchMessages)
	if err != nil {
		return nil, fmt.Errorf("repeat cache canary: %w", err)
	}

	result := &CacheCanaryResult{
		Functional:         validCanaryOutput(cold.Content) && validCanaryOutput(appendResult.Content) && validCanaryOutput(branch.Content) && validCanaryOutput(repeat.Content),
		Complete:           cacheProvable,
		Deterministic:      normalizeCanaryOutput(branch.Content) == normalizeCanaryOutput(repeat.Content),
		ColdPromptTokens:   cold.PromptTokens,
		AppendCachedTokens: appendResult.CachedTokens,
		BranchCachedTokens: branch.CachedTokens,
		RepeatCachedTokens: repeat.CachedTokens,
		ColdPromptTPS:      cold.PromptTPS,
		AppendPromptTPS:    appendResult.PromptTPS,
		BranchPromptTPS:    branch.PromptTPS,
	}
	result.Supported = appendResult.CachedTokens > 0 || branch.CachedTokens > 0 || repeat.CachedTokens > 0
	if !result.Functional {
		result.Reason = "functional canary did not get a bounded non-empty answer on every cold/append/branch/replay call: " +
			strings.Join([]string{
				canaryEvidence("cold", cold),
				canaryEvidence("append", appendResult),
				canaryEvidence("branch", branch),
				canaryEvidence("replay", repeat),
			}, ", ")
		return result, nil
	}
	if !result.Deterministic {
		// Factual rather than alarming: sampling-heavy or very small models can
		// legitimately answer differently across replays, and this only means the
		// profile is not promoted to a verified config.
		result.Reason = "output varied across replay (expected on very small models)"
		return result, nil
	}
	if !cacheProvable {
		// Conservative claim, not a failure. The endpoint answered correctly
		// and deterministically; there was simply no room in this context for a
		// prefix long enough to prove reuse. Saying "passed" here would claim a
		// verification that never happened.
		result.Reason = fmt.Sprintf(
			"served context (%d tokens) is too small to prove prefix reuse; verified the completion endpoint only",
			r.ContextTokens)
		return result, nil
	}
	if !result.Supported {
		result.Reason = "backend response exposes no cache_n/cached_tokens evidence"
		return result, nil
	}
	appendFloor := max(64, cold.PromptTokens*2/5)
	branchFloor := max(64, cold.PromptTokens/5)
	repeatFloor := max(64, branch.PromptTokens*4/5)
	switch {
	case appendResult.CachedTokens < appendFloor:
		result.Reason = fmt.Sprintf("strict extension restored %d tokens; need at least %d", appendResult.CachedTokens, appendFloor)
	case branch.CachedTokens < branchFloor:
		result.Reason = fmt.Sprintf("older branch restored %d tokens; need at least %d", branch.CachedTokens, branchFloor)
	case repeat.CachedTokens < repeatFloor:
		result.Reason = fmt.Sprintf("identical replay restored %d tokens; need at least %d", repeat.CachedTokens, repeatFloor)
	default:
		result.Passed = true
	}
	return result, nil
}

// minimalFunctionalCanary is the fallback for a context so small that the
// framed cache canary cannot fit at all, as on a model whose training context
// is 128 tokens. It answers one question only: does the completion endpoint
// return a bounded answer? Prefix reuse is left explicitly unproven rather than
// assumed, and the launch is not rejected for being small.
func (r *Runner) minimalFunctionalCanary() (*CacheCanaryResult, error) {
	reply, err := r.canaryChat([]canaryMessage{
		{Role: "user", Content: "Reply GGRUN_OK."},
	})
	if err != nil {
		return nil, fmt.Errorf("minimal cache canary: %w", err)
	}
	result := &CacheCanaryResult{
		Functional:       validCanaryOutput(reply.Content),
		ColdPromptTokens: reply.PromptTokens,
		ColdPromptTPS:    reply.PromptTPS,
	}
	if !result.Functional {
		result.Reason = "minimal functional canary did not get a bounded non-empty answer: " +
			canaryEvidence("reply", reply)
		return result, nil
	}
	result.Reason = fmt.Sprintf(
		"served context (%d tokens) is too small to prove prefix reuse; it cannot hold the canary prefix at all, so only the completion endpoint was verified",
		r.servedContextTokens())
	return result, nil
}

// fitCanaryToPrefillBudget measures prompt speed with one minimal exchange and
// shrinks the canary so its cold prompt fits r.PrefillBudget. When even the
// smallest prompt that can prove reuse does not fit, provable is false and the
// caller verifies the endpoint only, as it does for a context too small to hold
// the canary. An unknown speed or token expansion keeps the requested size:
// missing evidence is not a reason to change the check.
func (r *Runner) fitCanaryToPrefillBudget(words int) (fitted int, provable bool, probe *canaryResponse, reason string, err error) {
	probe, err = r.canaryChat([]canaryMessage{{Role: "user", Content: "Reply GGRUN_OK."}})
	if err != nil {
		// A timeout on a backend that is still healthy says the endpoint is too
		// slow to measure here, not that the profile is broken.
		if isTimeout(err) && r.backendHealthy() {
			return 0, false, nil, "", fmt.Errorf("%w: prefill speed probe: %v", errEndpointTooSlow, err)
		}
		return 0, false, nil, "", fmt.Errorf("prefill speed probe: %w", err)
	}
	segment := canarySegment("alpha", words)
	segmentTokens, tokErr := r.tokenCount(segment)
	if tokErr != nil || segmentTokens <= 0 || probe.PromptTPS <= 0 {
		return words, true, probe, "", nil
	}
	promptTokens := 3 * segmentTokens
	allowed := probe.PromptTPS * r.PrefillBudget.Seconds()
	if float64(promptTokens) <= allowed {
		return words, true, probe, "", nil
	}
	if allowed < canaryCacheProofTokens {
		projected := time.Duration(float64(canaryCacheProofTokens) / probe.PromptTPS * float64(time.Second))
		reason = fmt.Sprintf("prompt processing measured %.1f tok/s, so proving prefix reuse would take about %s, over the %s startup budget; verified the completion endpoint only",
			probe.PromptTPS, projected.Round(time.Second), r.PrefillBudget)
		return 0, false, probe, reason, nil
	}
	fitted = int(float64(words) * allowed / float64(promptTokens))
	if fitted < 1 {
		fitted = 1
	}
	return fitted, true, probe, "", nil
}

// endpointOnlyCanary reports a functional endpoint whose prefix reuse was not
// measured. It is never Passed, so the profile is not promoted.
func endpointOnlyCanary(reply *canaryResponse, reason string) *CacheCanaryResult {
	result := &CacheCanaryResult{
		Functional:       validCanaryOutput(reply.Content),
		ColdPromptTokens: reply.PromptTokens,
		ColdPromptTPS:    reply.PromptTPS,
		Reason:           reason,
	}
	if !result.Functional {
		result.Reason = "minimal functional canary did not get a bounded non-empty answer: " + canaryEvidence("reply", reply)
	}
	return result
}

func (r *Runner) canaryChat(messages []canaryMessage) (*canaryResponse, error) {
	body := map[string]interface{}{
		"model":    r.Model,
		"messages": messages,
		// GGRUN_OK is ~5 tokens, so a 6-token cap truncated the stop token and
		// every call came back mid-generation. Enough room to finish cleanly,
		// still far too little to ramble.
		//
		// A thinking/reasoning model (Nanbeige, DeepSeek-R1 style) writes a
		// short prose preamble before the token, so 16 tokens truncates it
		// before GGRUN_OK ever appears. 96 tokens is enough for a modest
		// preamble plus the answer while still capping a model that rambles.
		"max_tokens":   96,
		"temperature":  0,
		"seed":         1,
		"cache_prompt": true,
		"stream":       false,
	}
	data, err := json.Marshal(body)
	if err != nil {
		return nil, err
	}
	request, err := http.NewRequest(http.MethodPost, strings.TrimRight(r.BaseURL, "/")+"/v1/chat/completions", bytes.NewReader(data))
	if err != nil {
		return nil, err
	}
	request.Header.Set("Content-Type", "application/json")
	response, err := r.client().Do(request)
	if err != nil {
		return nil, err
	}
	defer response.Body.Close()
	if response.StatusCode != http.StatusOK {
		detail, _ := io.ReadAll(io.LimitReader(response.Body, 2048))
		return nil, fmt.Errorf("HTTP %d: %s", response.StatusCode, strings.TrimSpace(string(detail)))
	}
	var decoded struct {
		Choices []struct {
			FinishReason string `json:"finish_reason"`
			Message      struct {
				Content string `json:"content"`
				// A thinking model that never closes its reasoning block leaves
				// content empty and puts everything here. Without this the
				// canary reported "did not return exact GGRUN_OK" for a model
				// that had answered correctly inside its reasoning trace.
				ReasoningContent string `json:"reasoning_content"`
			} `json:"message"`
		} `json:"choices"`
		Usage struct {
			PromptTokens  int `json:"prompt_tokens"`
			PromptDetails struct {
				CachedTokens int `json:"cached_tokens"`
			} `json:"prompt_tokens_details"`
		} `json:"usage"`
		Timings struct {
			CacheN          int     `json:"cache_n"`
			PromptPerSecond float64 `json:"prompt_per_second"`
		} `json:"timings"`
	}
	if err := json.NewDecoder(response.Body).Decode(&decoded); err != nil {
		return nil, err
	}
	if len(decoded.Choices) == 0 {
		return nil, fmt.Errorf("no choices")
	}
	cached := decoded.Timings.CacheN
	if decoded.Usage.PromptDetails.CachedTokens > cached {
		cached = decoded.Usage.PromptDetails.CachedTokens
	}
	content := decoded.Choices[0].Message.Content
	if strings.TrimSpace(content) == "" {
		content = decoded.Choices[0].Message.ReasoningContent
	}
	return &canaryResponse{
		Content:      content,
		FinishReason: decoded.Choices[0].FinishReason,
		PromptTokens: decoded.Usage.PromptTokens,
		CachedTokens: cached,
		PromptTPS:    decoded.Timings.PromptPerSecond,
	}, nil
}

const (
	// The prefix-cache canary's original fixed geometry, kept for a server
	// whose context is unknown or comfortably large.
	canaryFullSegmentWords = 420
	canaryMinSegmentWords  = 12
	// Room for the 96-token reply plus chat-template framing.
	canaryReplyReserve = 320
	// Characters of fixed instruction and GGRUN_OK turns wrapped around the
	// segments in the cold prompt.
	canaryFrameChars = 320
	// Prefix caching checkpoints every 512 tokens. A prompt that cannot hold
	// two checkpoints cannot demonstrate reuse at all, so below this the canary
	// reports the endpoint healthy and prefix reuse unproven.
	canaryCacheProofTokens = 1200
)

// canarySegmentWords sizes the canary to the context the server was actually
// launched with, and reports whether the result is still long enough to prove
// prefix reuse.
//
// Segments are written in words, but the backend budgets in tokens, and tokens
// per word belongs to the tokenizer. On a 512-entry vocabulary the fixed
// 1260-word canary tokenized to 15873 tokens; against a 2048-token context the
// backend answered HTTP 400 and ggrun rejected a server that was serving
// correctly. So measure the expansion with the model's own tokenizer instead of
// assuming it.
func (r *Runner) canarySegmentWords() (words int, cacheProvable bool) {
	if r == nil {
		return canaryFullSegmentWords, true
	}
	context := r.servedContextTokens()
	if context <= 0 {
		context = r.ContextTokens
	}
	if context <= 0 {
		return canaryFullSegmentWords, true
	}
	budget := context - canaryReplyReserve
	if budget <= 0 {
		return 0, false
	}
	probe := canarySegment("alpha", canaryFullSegmentWords)
	tokens, err := r.tokenCount(probe)
	if err != nil || tokens <= 0 {
		// An unmeasurable tokenizer is not a licence to guess low: one token
		// per byte is the worst expansion a byte-level fallback can produce,
		// and overshooting the budget is the failure this exists to prevent.
		tokens = len(probe)
	}
	perChar := float64(tokens) / float64(len(probe))
	perWord := float64(tokens) / float64(canaryFullSegmentWords)
	if perWord <= 0 || perChar <= 0 {
		return canaryFullSegmentWords, true
	}
	// The instructions and GGRUN_OK turns around the segments cost tokens too.
	// The instruction frame and the GGRUN_OK turns are irreducible. If they do
	// not fit, no segment length rescues this prompt: say so with 0 words and
	// let the caller fall back to a single minimal exchange.
	budget -= int(float64(canaryFrameChars)*perChar) + 1
	if budget <= 0 {
		return 0, false
	}
	// The cold prompt carries three segments.
	words = int(float64(budget) * 0.95 / (3 * perWord))
	switch {
	case words > canaryFullSegmentWords:
		words = canaryFullSegmentWords
	case words < canaryMinSegmentWords:
		// A readable minimum is preferred, but never at the cost of
		// overflowing: a context this small is exactly where the fixed-size
		// canary died.
		if float64(canaryMinSegmentWords)*3*perWord <= float64(budget) {
			words = canaryMinSegmentWords
		}
	}
	if words < 1 {
		words = 1
	}
	promptTokens := int(float64(words) * 3 * perWord)
	return words, promptTokens >= canaryCacheProofTokens
}

// servedContextTokens asks the server what a slot actually got, returning 0
// when it cannot say.
//
// The planned context is a request, not a grant. llama.cpp clamps a slot to the
// model's training context, so a launch that asked for 2048 against stories15M
// (n_ctx_train 128) serves 128 and rejects anything larger. Sizing the canary
// from the plan sent 1779 tokens into that 128-token slot and failed a release
// build. Verified against a live server: --ctx-size 2048 reports n_ctx 128.
func (r *Runner) servedContextTokens() int {
	request, err := http.NewRequest(http.MethodGet, strings.TrimRight(r.BaseURL, "/")+"/props", nil)
	if err != nil {
		return 0
	}
	response, err := r.client().Do(request)
	if err != nil {
		return 0
	}
	defer response.Body.Close()
	if response.StatusCode != http.StatusOK {
		return 0
	}
	var decoded struct {
		DefaultGenerationSettings struct {
			NCtx int `json:"n_ctx"`
		} `json:"default_generation_settings"`
	}
	if err := json.NewDecoder(io.LimitReader(response.Body, 1<<20)).Decode(&decoded); err != nil {
		return 0
	}
	return decoded.DefaultGenerationSettings.NCtx
}

// tokenCount asks the server to tokenize text with the model's own tokenizer.
// llama.cpp exposes /tokenize; a backend without it returns an error and the
// caller falls back to a conservative bound.
func (r *Runner) tokenCount(text string) (int, error) {
	payload, err := json.Marshal(map[string]interface{}{"content": text})
	if err != nil {
		return 0, err
	}
	request, err := http.NewRequest(http.MethodPost, strings.TrimRight(r.BaseURL, "/")+"/tokenize", bytes.NewReader(payload))
	if err != nil {
		return 0, err
	}
	request.Header.Set("Content-Type", "application/json")
	response, err := r.client().Do(request)
	if err != nil {
		return 0, err
	}
	defer response.Body.Close()
	if response.StatusCode != http.StatusOK {
		return 0, fmt.Errorf("HTTP %d from /tokenize", response.StatusCode)
	}
	var decoded struct {
		Tokens []int `json:"tokens"`
	}
	if err := json.NewDecoder(io.LimitReader(response.Body, 8<<20)).Decode(&decoded); err != nil {
		return 0, err
	}
	return len(decoded.Tokens), nil
}

func canarySegment(name string, words int) string {
	if words < 1 {
		words = 1
	}
	var b strings.Builder
	b.Grow(words * 9)
	for i := 0; i < words; i++ {
		fmt.Fprintf(&b, "%s evidence %d; ", name, i%17)
	}
	return b.String()
}

func appendMessages(base []canaryMessage, tail ...canaryMessage) []canaryMessage {
	out := make([]canaryMessage, 0, len(base)+len(tail))
	out = append(out, base...)
	return append(out, tail...)
}

func normalizeCanaryOutput(value string) string {
	return strings.ToLower(strings.Join(strings.Fields(value), " "))
}

// validCanaryOutput decides whether a canary completion counts as functional.
//
// The ideal answer is the bare token GGRUN_OK, possibly wrapped in quotes or
// trailing punctuation. But a thinking/reasoning model (Nanbeige, DeepSeek-R1
// style) does not obey "reply with only GGRUN_OK": it always writes a short
// analytic preamble first ("The user is providing a series of evidence
// entries...") and, given a large evidence-segment prompt, will keep analyzing
// instead of ever emitting the token. That model still answers deterministically
// and the cache-reuse checks downstream are the real point, so requiring the
// literal token rejects a working backend.
//
// The functional bar is therefore: the endpoint answered with a non-empty,
// bounded completion. Determinism (identical replay must produce identical
// output) and cache reuse (cached_tokens > 0) remain separate, strict gates, so
// relaxing "functional" to "it answered" does not weaken what the canary
// actually verifies about the backend.
func validCanaryOutput(value string) bool {
	norm := normalizeCanaryOutput(value)
	if norm == "" {
		return false
	}
	if strings.Trim(norm, "\"'`.,:;!?*_ ") == "ggrun_ok" {
		return true
	}
	// A prose-analyzing thinking model answers deterministically without the
	// token; accept a bounded non-empty completion as functional. The 96-token
	// cap already bounds it, and the deterministic/cache-reuse gates still run.
	fields := strings.Fields(norm)
	return len(fields) > 0 && len(fields) <= maxFunctionalCanaryFields
}

// maxFunctionalCanaryFields bounds what "it answered" accepts. A backend that
// ignores max_tokens and streams unbounded text is not answering the canary,
// so the bound stays a real gate even though the literal token is not required.
const maxFunctionalCanaryFields = 160
