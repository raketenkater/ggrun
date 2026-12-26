package tui

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	tea "github.com/charmbracelet/bubbletea"

	"github.com/raketenkater/ggrun/pkg/config"
	"github.com/raketenkater/ggrun/pkg/detect"
)

// Every row that changes a setting stands for an option of config.Options, and
// every option is where the list says it is.
func TestRowsAreOptions(t *testing.T) {
	rows := map[string]settingRow{}
	for _, r := range settingRows() {
		rows[r.label] = r
	}
	launch := Model{models: []ModelItem{{Name: "m", Path: "m.gguf"}}, claudeCode: true, width: 100}
	launchScreens := launch.viewModelConfig() + launch.viewPrelaunch()
	advanced, oneLaunch := advancedRows(), optionRows(config.OneLaunchScreen)
	for _, o := range config.Options {
		if (o.Screen == config.LaunchScreen || o.Screen == config.OneLaunchScreen) && len(o.Flags) == 0 {
			t.Errorf("%s: a row for one launch needs a flag", o.Name)
		}
		switch o.Screen {
		case config.SettingsScreen:
			row, ok := rows[o.Label]
			if !ok {
				t.Errorf("%s: no row %q on the Settings screen", o.Name, o.Label)
			}
			if row.key != o.Key {
				t.Errorf("%s: the row %q saves %s, not %s", o.Name, o.Label, row.key, o.Key)
			}
			delete(rows, o.Label)
			for _, v := range o.Values {
				if o.Kind == config.Choice && !slices.Contains(row.options, v) {
					t.Errorf("%s: the row %q does not offer %s", o.Name, o.Label, v)
				}
			}
		case config.LaunchScreen:
			if !strings.Contains(launchScreens, o.Label) {
				t.Errorf("%s: no row %q on the screens of one launch", o.Name, o.Label)
			}
		case config.AdvancedScreen:
			if o.Key == "" || len(advanced) == 0 || advanced[0].label != o.Label {
				t.Errorf("%s: the Advanced screen cannot save it or does not show it in the order of the list", o.Name)
				continue
			}
			advanced = advanced[1:]
		case config.OneLaunchScreen:
			if o.Key != "" || len(oneLaunch) == 0 || oneLaunch[0].label != o.Label {
				t.Errorf("%s: the page for one launch does not show it in the order of the list, or it can be saved", o.Name)
				continue
			}
			oneLaunch = oneLaunch[1:]
		}
	}
	for label := range rows {
		t.Errorf("the Settings row %q belongs to no option", label)
	}
}

// The page of a single launch starts from the saved values. A row set back to
// automatic becomes a flag, which wins over the saved value.
func TestPageRowsOverSavedValues(t *testing.T) {
	path := isolatedModelDir(t)
	if err := os.WriteFile(config.Path(), []byte("CLAUDE_REVIEWER=qwen2b\nCLAUDE_PROFILE=agent-interactive\nNO_CACHED_CONFIG=on\nVISION=on\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	m := InitialModel()
	m.models, m.claudeCode, m.width = []ModelItem{{Name: "tiny", Path: path}}, true, 100
	for _, want := range []string{"Qwen3.5-2B", "agent-interactive (", "ignore cached config"} {
		if !strings.Contains(m.viewModelConfig(), want) {
			t.Errorf("the page does not show the saved %q", want)
		}
	}
	flags := func() string {
		args := strings.Join(m.buildLaunchRequest().LaunchArgs(), " ")
		var got []string
		for _, f := range []string{"--claude-reviewer auto", "--claude-profile auto", "--no-cached-config=off", "--vision=off",
			"--claude-reviewer", "--claude-profile", "--no-cached-config", "--vision"} {
			if strings.Contains(args, f) {
				args = strings.ReplaceAll(args, f, "")
				got = append(got, f)
			}
		}
		return strings.Join(got, ", ")
	}
	if got, want := flags(), "--no-cached-config, --vision"; got != want { // the switches repeat what is saved
		t.Errorf("untouched rows give the flags %q, want %q", got, want)
	}
	// What a review or a missing engine brings back shows the same values.
	replayed := m
	replayed.applyLaunchRequestFields(m.buildLaunchRequest())
	if replayed.claudeReviewer != "qwen2b" || replayed.claudeProfile != "agent-interactive" || !replayed.noCachedConfig || !replayed.vision {
		t.Errorf("the replayed page lost saved values: %q %q %v %v", replayed.claudeReviewer, replayed.claudeProfile, replayed.noCachedConfig, replayed.vision)
	}
	m.claudeReviewer, m.claudeProfile, m.noCachedConfig, m.vision = "auto", "", false, false
	if got, want := flags(), "--claude-reviewer auto, --claude-profile auto, --no-cached-config=off, --vision=off"; got != want {
		t.Errorf("rows set back to automatic give %q, want %q", got, want)
	}
	replayed.applyLaunchRequestFields(m.buildLaunchRequest())
	if replayed.claudeReviewer != "auto" || replayed.claudeProfile != "" || replayed.noCachedConfig || replayed.vision {
		t.Errorf("the replayed page forgot the rows set back: %q %q %v %v", replayed.claudeReviewer, replayed.claudeProfile, replayed.noCachedConfig, replayed.vision)
	}
}

// The untouched page of a launch gives the launch of the plain command, whatever
// is saved: a value the page only repeats does not count as typed.
func TestUntouchedPageLaunchesLikeTheCommand(t *testing.T) {
	path := isolatedModelDir(t)
	t.Setenv("LLM_BACKEND", "")
	t.Setenv("LLM_CONFIG", filepath.Join(t.TempDir(), "config"))
	values := func(o config.Option) []string {
		switch {
		case o.Key == "PORT":
			return []string{"9090"}
		case o.Key == "CTX_SIZE":
			return []string{"4096", "max"}
		case o.Kind == config.Switch:
			return []string{"on", "off"}
		case o.Kind == config.Choice:
			return slices.DeleteFunc(o.Choices(), func(v string) bool { return v == config.Auto })
		case o.Kind == config.Number:
			return []string{"7"}
		case o.Kind == config.Size:
			return []string{"3G"}
		}
		return []string{map[string]string{"RESERVED_GPUS": "pci:0000:0a:00.0", "SEARCH_SEARXNG_URL": "http://a.example.org", "PLANNER_LAYOUT": "layer:3"}[o.Key]}
	}
	merged := func(args []string) (*config.Config, []string, []string) {
		cfg, err := config.Load()
		if err != nil {
			t.Fatal(err)
		}
		args, passedOn, err := cfg.MergeArgs(args)
		if err != nil {
			t.Fatal(err)
		}
		return cfg, args, passedOn
	}
	var repeated []config.Option // options the page always names
	command, claudeCode := []string(nil), []string{"--claude-code"}
	compare := func(modes [][]string, lines ...string) {
		t.Helper()
		if err := os.WriteFile(config.Path(), []byte(strings.Join(lines, "\n")+"\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		for _, mode := range modes {
			m := sessionModel()
			m.models, m.claudeCode = []ModelItem{{Name: "tiny", Path: path}}, mode != nil
			page, pageArgs, pageOn := merged(m.buildLaunchRequest().ArgsBeside(m.startCfg))
			plain, plainArgs, plainOn := merged(append([]string{path}, mode...))
			if !slices.Equal(page.Notes(), plain.Notes()) || !slices.Equal(pageOn, plainOn) {
				t.Errorf("%q %v: the page says %q and passes on %v; the command says %q and passes on %v", lines, mode, page.Notes(), pageOn, plain.Notes(), plainOn)
			}
			for _, o := range config.Options {
				if o.Key != "" && page.Option(o.Key) != plain.Option(o.Key) {
					t.Errorf("%q %v: %s is %s from the page and %s from the command", lines, mode, o.Key, page.Option(o.Key), plain.Option(o.Key))
				}
			}
			for i, arg := range plainArgs { // a saved value the page names is typed instead
				if o, ok := config.OptionByFlag(arg); ok && !slices.Contains(pageArgs, arg) {
					t.Errorf("%q %v: the page lost %s of %v (option %s): %v", lines, mode, arg, plainArgs[i:], o.Name, pageArgs)
				}
			}
			for _, arg := range m.buildLaunchRequest().LaunchArgs() {
				flag, _, _ := strings.Cut(arg, "=")
				if o, ok := config.OptionByFlag(flag); ok && o.Key != "" && !slices.ContainsFunc(repeated, func(r config.Option) bool { return r.Name == o.Name }) {
					repeated = append(repeated, o)
				}
			}
		}
	}
	saved := slices.DeleteFunc(slices.Clone(config.Options), func(o config.Option) bool {
		return o.Key == "" || o.Exception != "" || values(o)[0] == ""
	})
	for _, o := range saved {
		for _, v := range values(o) {
			compare([][]string{command, claudeCode}, o.Key+"="+v)
		}
	}
	for _, r := range repeated { // beside the others, some at a time
		for _, v := range values(r) {
			for others := range slices.Chunk(saved, 6) {
				lines := []string{r.Key + "=" + v}
				for _, o := range others {
					if o.Name != r.Name {
						lines = append(lines, o.Key+"="+values(o)[0])
					}
				}
				compare([][]string{claudeCode}, lines...)
			}
		}
	}
	t.Logf("%d keys, %d of them named by the page", len(saved), len(repeated))
}

// A value saved in this session counts for its next launch: the page sends a row
// that was set back since, and CPU only leaves no GPU to size models for.
func TestSettingSavedInThisSession(t *testing.T) {
	path := isolatedModelDir(t)
	t.Setenv("LLM_CONFIG", filepath.Join(t.TempDir(), "config"))
	m := sessionModel()
	m.models = []ModelItem{{Name: "tiny", Path: path}}
	m.caps = &detect.Capabilities{GPUs: []detect.GPU{{Index: 0, VRAMTotalMB: 24564}}}
	set := func(rows []settingRow, label, value string) {
		t.Helper()
		m.openSettings()
		m.applySetting(rows[slices.IndexFunc(rows, func(r settingRow) bool { return r.label == label })], value)
		if m.messageType == "warning" {
			t.Fatal(m.message)
		}
	}
	set(settingRows(), "Vision", "on")
	m.vision = false
	if args := m.buildArgs(); !slices.Contains(args, "--vision=off") {
		t.Errorf("vision is saved and off on the page, but the launch gets %v", args)
	}
	set(advancedRows(), "CPU only", "on")
	if len(m.caps.GPUs) != 0 {
		t.Errorf("CPU only is saved, but models are sized for %v", m.caps.GPUs)
	}
	for label, value := range map[string]string{"Reserved cards": "pci:0000:0a:00.0", "Server program for AMD": "/opt/amd/server"} {
		before := &detect.Capabilities{}
		m.caps = before
		if set(advancedRows(), label, value); m.caps == before {
			t.Errorf("%s is saved, but the cards are not read again", label)
		}
	}
	if set(advancedRows(), "RAM budget", "24G"); m.ramBudgetMB != 24<<10 {
		t.Errorf("a RAM budget of 24G is saved, but models are sized for %d MB", m.ramBudgetMB)
	}
}

func TestParallelLabelSaysWhereTheNumberIsFrom(t *testing.T) {
	isolatedModelDir(t)
	t.Setenv("LLM_CONFIG", filepath.Join(t.TempDir(), "config"))
	if err := os.WriteFile(config.Path(), []byte("PARALLEL=4\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	m := sessionModel()
	m.claudeCode = true
	for _, c := range []struct{ parallel, profile, want string }{
		{"4", "", "4 (saved)"},
		{"4", "agent-interactive", "agent-interactive (1 foreground slot)"},
		{"3", "agent-interactive", "3 (explicit)"},
	} {
		m.parallel, m.claudeProfile = c.parallel, c.profile
		if got := m.prelaunchParallelLabel(); got != c.want {
			t.Errorf("%s on the page, profile %q: %q, want %q", c.parallel, c.profile, got, c.want)
		}
	}
}

// screenUser presses keys and reads the screen.
type screenUser struct {
	*testing.T
	tea.Model
}

func (u *screenUser) press(keys ...string) {
	named := map[string]tea.KeyType{"enter": tea.KeyEnter, "esc": tea.KeyEsc, "down": tea.KeyDown, "right": tea.KeyRight, "clear": tea.KeyCtrlU}
	for _, k := range keys {
		msg := tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune(k)}
		if key, ok := named[k]; ok {
			msg = tea.KeyMsg{Type: key}
		}
		u.Model, _ = u.Update(msg)
	}
}

// at moves the cursor down to a row.
func (u *screenUser) at(label string) {
	u.Helper()
	for range config.Options {
		if strings.Contains(u.View(), "> "+label+":") {
			return
		}
		u.press("down")
	}
	u.Fatalf("no row %q:\n%s", label, u.View())
}

// The page for one launch takes what the config file does not: a value becomes
// a typed flag for this model, another model does not get it, nothing is saved.
func TestOneLaunchScreenByKeys(t *testing.T) {
	path := isolatedModelDir(t)
	t.Setenv("HOME", "/home/me")
	m := sessionModel()
	m.models, m.width, m.screen = []ModelItem{{Name: "tiny", Path: path}, {Name: "other", Path: "other.gguf"}}, 200, ScreenModelConfig
	u := &screenUser{t, m}
	u.press("o")
	if view := u.View(); !strings.Contains(view, "═══ Only for this launch ═══") || !strings.Contains(view, "auto (whole layers)") || !strings.Contains(view, "not saved") {
		t.Fatalf("the page does not show the automatic value:\n%s", view)
	}
	u.at("Cards")
	u.press("enter", "clear", "1", "enter")
	u.at("Split mode")
	u.press("right")
	u.at("Main card")
	u.press("enter", "clear", "2", "enter", "enter", "clear", "first", "enter")
	if !strings.Contains(u.View(), "Warning: Main card was not changed: must be auto or a whole number from 0") {
		t.Errorf("a wrong value was not refused:\n%s", u.View())
	}
	u.at("All experts in RAM")
	u.press("right", "right", "right") // on, off, auto again
	u.at("Cache offload")
	u.press("right", "right")
	u.at("Projector file")
	u.press("enter", "clear", "~/p.gguf", "enter")
	const flags = "--gpus 1 --split-mode none --main-gpu 2 --kv-offload=off --mmproj /home/me/p.gguf"
	restricted := hardwareRestriction
	hardwareRestriction.gpus = "0,1,2" // as opened with ggrun tui --gpus
	t.Cleanup(func() { hardwareRestriction = restricted })
	args := func(m Model) string { return strings.Join(m.buildLaunchRequest().LaunchArgs(), " ") }
	if got := args(u.Model.(Model)); !strings.HasSuffix(got, flags) || strings.Count(got, "--gpus") != 1 {
		t.Errorf("the launch gets %s, want %s at the end", got, flags)
	}
	u.press("esc")
	if view := u.View(); !strings.Contains(view, "[o] More options") || !strings.Contains(view, flags) {
		t.Errorf("the launch page does not show the values:\n%s", view)
	}
	u.press("l")
	if view := u.View(); !strings.Contains(view, "Pre-launch") || !strings.Contains(view, "More options:   "+flags) {
		t.Errorf("the review does not show the values:\n%s", view)
	}

	m = u.Model.(Model)
	replayed := sessionModel()
	replayed.models = m.models
	replayed.applyLaunchRequestFields(m.buildLaunchRequest())
	if got := args(replayed); got != args(m) {
		t.Errorf("the replayed page gives %s, want %s", got, args(m))
	}
	m.selectedModel = 1
	if got := args(m); !strings.HasPrefix(got, "other.gguf --gpus 0,1,2 ") || strings.Contains(got, "--split-mode") {
		t.Errorf("another model gets %s", got)
	}
	if _, err := os.Stat(config.Path()); err == nil {
		t.Error("the page wrote the config file")
	}
}

// A row of the Settings screen saves what is chosen, and auto gives the value
// back to ggrun.
func TestSettingsRowsSaveAndGoBackToAuto(t *testing.T) {
	t.Setenv("LLM_CONFIG", filepath.Join(t.TempDir(), "config"))
	const mine = "# my notes\nMY_KEY=1\n"
	if err := os.WriteFile(config.Path(), []byte(mine), 0o600); err != nil {
		t.Fatal(err)
	}
	m := sessionModel()
	m.settingsCfg = config.Defaults()
	typed := map[string]string{
		"MODEL_DIR": t.TempDir(), "CTX_SIZE": "131072", "VRAM_HEADROOM": "2G", "RAM_HEADROOM": "3G",
		"RAM_LIMIT_PERCENT": "80", "PORT": "9000", "HOST": "0.0.0.0", "PARALLEL": "3",
	}
	saved := func(row settingRow) (string, string) {
		t.Helper()
		cfg, err := config.LoadPersisted()
		if err != nil {
			t.Fatal(err)
		}
		return row.get(cfg), cfg.Option(row.key)
	}
	for _, row := range settingRows() {
		before := row.get(m.settingsCfg)
		value := typed[row.key]
		if value == "" && row.kind == "bool" {
			value = toggleBool(before)
		}
		if value == "" {
			value = nextOption(row.options, before)
		}
		m.applySetting(row, value)
		if got, _ := saved(row); got != value || row.get(m.settingsCfg) != value || row.get(m.startCfg) != value {
			t.Errorf("%s: %s was saved as %q (%s)", row.label, value, got, m.message)
		}
		if slices.Contains(row.options, config.Auto) && before != config.Auto {
			continue // auto is a mode of its own here
		}
		m.applySetting(row, config.Auto)
		if got, option := saved(row); got != before || row.get(m.settingsCfg) != before || option != config.Auto && option != before {
			t.Errorf("%s: auto was saved as %q (%s), want %q (%s)", row.label, got, option, before, m.message)
		}
	}
	if m.port != 8081 || m.parallelSet || m.ctxMode != "fit" {
		t.Errorf("after auto the session has port %d, parallel %q (set: %v), context %s", m.port, m.parallel, m.parallelSet, m.ctxMode)
	}
	if data, err := os.ReadFile(config.Path()); err != nil || string(data) != mine+"LLM_SPEC=\"auto\"\n" {
		t.Errorf("the file is now (%v)\n%s", err, data)
	}
}

func TestAdvancedScreenByKeys(t *testing.T) {
	t.Setenv("LLM_CONFIG", filepath.Join(t.TempDir(), "config"))
	t.Setenv("LLM_APP_HOME", t.TempDir())
	u := &screenUser{t, InitialModel()}
	u.Model, _ = u.Update(tea.WindowSizeMsg{Width: 100, Height: 40})
	press, at := u.press, u.at
	saved := func(key string) string {
		t.Helper()
		cfg, err := config.LoadPersisted()
		if err != nil {
			t.Fatal(err)
		}
		return cfg.Option(key)
	}

	press("esc", "s", "a") // Esc leaves the first-run page
	if view := u.View(); !strings.Contains(view, "═══ Advanced ═══") || !strings.Contains(view, "auto (512 to 2048, by what fits the cards)") {
		t.Fatalf("the Advanced screen does not show the automatic value:\n%s", view)
	}
	at("Flash attention")
	press("right")
	if got := saved("FLASH_ATTN"); got != "on" {
		t.Errorf("→ on Flash attention saved %q, want on", got)
	}
	press("right", "right") // off, then auto again
	if got := saved("FLASH_ATTN"); got != config.Auto {
		t.Errorf("→ three times saved %q, want auto", got)
	}
	at("Reading step (ubatch)")
	press("enter", "clear", "2048", "enter")
	if got := saved("UBATCH_SIZE"); got != "2048" || !strings.Contains(u.View(), "2048") {
		t.Errorf("2048 was saved as %q:\n%s", got, u.View())
	}
	press("enter", "clear", "many", "enter")
	if got := saved("UBATCH_SIZE"); got != "2048" || !strings.Contains(u.View(), "Warning: Reading step (ubatch) was not changed: must be auto or a whole number from 1") {
		t.Errorf("a wrong value changed the setting to %q or was not refused:\n%s", got, u.View())
	}
	press("enter", "clear", "auto", "enter")
	if got := saved("UBATCH_SIZE"); got != config.Auto {
		t.Errorf("auto was saved as %q", got)
	}
	press("esc")
	if !strings.Contains(u.View(), "═══ Settings ═══") {
		t.Errorf("Esc does not lead back to Settings:\n%s", u.View())
	}
	press("esc")
	if u.Model.(Model).screen != ScreenMain {
		t.Error("the second Esc does not lead to the main screen")
	}
}
