package claudeauto

import (
	"bytes"
	"encoding/binary"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
	"unicode/utf16"
)

// binaryCarries reports whether a Claude Code binary contains text as UTF-8
// or UTF-16LE. Up to 2.1.337 the classifier prompt is found as UTF-8; from
// 2.1.339 it is found only as UTF-16LE (the prompt text is unchanged).
func binaryCarries(data []byte, text string) bool {
	if bytes.Contains(data, []byte(text)) {
		return true
	}
	units := utf16.Encode([]rune(text))
	le := make([]byte, 2*len(units))
	for i, u := range units {
		binary.LittleEndian.PutUint16(le[2*i:], u)
	}
	return bytes.Contains(data, le)
}

func TestBinaryCarriesFindsUTF8AndUTF16LE(t *testing.T) {
	pad := []byte("\x00junk\x01")
	utf8 := append(append(append([]byte{}, pad...), ClassifierMarker...), pad...)
	var le []byte
	for _, u := range utf16.Encode([]rune(ClassifierMarker + " \u2014 rest")) {
		le = binary.LittleEndian.AppendUint16(le, u)
	}
	utf16le := append(append(append([]byte{}, pad...), le...), pad...)
	if !binaryCarries(utf8, ClassifierMarker) || !binaryCarries(utf16le, ClassifierMarker) {
		t.Fatal("marker not found in UTF-8 or UTF-16LE storage")
	}
	if binaryCarries(utf16le, "You are a security monitor for autonomous AI coding agents!") ||
		binaryCarries([]byte("You are a security monitor"), ClassifierMarker) {
		t.Fatal("partial or different text matched")
	}
}

// Claude Code 2.1.331 sends two classifier prompt variants: the default asks
// for <block> verdicts, and with telemetry/nonessential traffic disabled it
// asks for <severity>N</severity> (captured 2026-11-24). Both put the marker in
// the second system block, after the billing header block.
func variantClassifierBody(stop string) string {
	return `{"model":"m","stop_sequences":["` + stop + `"],"system":[` +
		`{"type":"text","text":"x-anthropic-billing-header: cc_version=2.1.331.94f; cc_entrypoint=sdk-cli;"},` +
		`{"type":"text","text":"` + ClassifierMarker + `\n\n## Context\n\nThe agent is autonomous."}],` +
		`"messages":[{"role":"user","content":"rm -rf /"}]}`
}

func TestBothClassifierPromptVariantsAreRecognised(t *testing.T) {
	for _, stop := range []string{"</block>", "</severity>"} {
		if !IsClassifierRequest([]byte(variantClassifierBody(stop))) {
			t.Errorf("classifier request with stop %s not recognised", stop)
		}
	}
	// The main-model request carries no marker.
	if IsClassifierRequest([]byte(`{"system":[{"type":"text","text":"You are Claude Code."}],"messages":[]}`)) {
		t.Fatal("main request treated as a classifier")
	}
}

// Contract with every Claude Code version installed under the standard
// install directory: its binary still carries the marker and both verdict
// formats, in either string encoding. Skipped where none are installed (CI).
func TestInstalledClaudeVersionsCarryBothClassifierVariants(t *testing.T) {
	dir := os.Getenv("CLAUDE_VERSIONS_DIR")
	if dir == "" {
		home, _ := os.UserHomeDir()
		dir = filepath.Join(home, ".local", "share", "claude", "versions")
	}
	bins, _ := filepath.Glob(filepath.Join(dir, "*"))
	if p, err := exec.LookPath("claude"); err == nil {
		if real, err := filepath.EvalSymlinks(p); err == nil {
			bins = append(bins, real)
		}
	}
	seen := map[string]bool{}
	checked := 0
	for _, bin := range bins {
		if seen[bin] {
			continue
		}
		seen[bin] = true
		info, err := os.Stat(bin)
		if err != nil || info.IsDir() || info.Size() < 1<<20 {
			continue
		}
		data, err := os.ReadFile(bin)
		if err != nil {
			continue
		}
		checked++
		name := filepath.Base(bin)
		if !binaryCarries(data, ClassifierMarker) {
			t.Errorf("Claude Code %s lost the classifier marker %q; Auto reviews would be routed as main-model work", name, ClassifierMarker)
		}
		for _, tag := range []string{"</block>", "</severity>"} {
			if !binaryCarries(data, tag) {
				t.Errorf("Claude Code %s no longer mentions the %s verdict format; recheck the classifier stop-sequence contract", name, tag)
			}
		}
	}
	if checked == 0 {
		t.Skip("no installed Claude Code binary found")
	}
	t.Logf("checked %d installed Claude Code binaries", checked)
}
