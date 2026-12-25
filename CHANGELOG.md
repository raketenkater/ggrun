# Changelog

## Unreleased

### Added

- The Claude gateway request log records where each request first differs from the previous one on its conversation (`diff_*` fields: byte offset and field path, no content).
- `install.sh` and `install.ps1` also install `ggrun-client` from its checksummed release; `--no-client`, `-NoClient` or `LLM_INSTALL_CLIENT=skip` opts out.
- Opt-in lookup-table staging (`NGRAM_STAGING=auto|always`, `NGRAM_STAGE_DIR`, Linux): a split model's lookup-table shard is copied once to a persistent directory on a fast disk and served from there; a verified marker makes later launches reuse it, and the dry run prints the decision without copying.
- After the server is ready, the launch prints the main compute graph's node and split counts from the backend log.
- Local reviewed lazy-loader contracts: `sparse-loaders.json` in the config directory lets a private backend build keep sparse lookup tables (DeepSeek-V4.1 Engram) file-backed, matched by the sha256 of its server binary and every library beside it; a malformed file refuses the launch.
- The n-gram table of qwen4exp models (Qwen3.8 Flash) is a sparse lookup tier: with a local loader contract it can stay on storage, outside the VRAM and RAM plan; plans without a contract are unchanged. A contract's `"prefer": "paged"` tries storage before host RAM, and the launch says when a contract for the model's tables is not in use.
- Claude Code launches check that DuckDuckGo's search host answers before wiring the search MCP and say so when it does not; `--no-claude-search` or `GGRUN_CLAUDE_SEARCH=off` opts out.
- Built-in key-free web search for Claude Code mode: the ggrun binary serves the search MCP itself (`search`, `fetch_content`), asking SearXNG, then DuckDuckGo, then keyless APIs (Stack Overflow, Wikipedia, GitHub, npm, crates.io, pkg.go.dev, Hacker News, arXiv); `uvx` is no longer needed. `SEARCH_BACKEND` and `SEARCH_SEARXNG_URL` configure it, and the launch check now needs real results from a real query.
- Remote client mode: serve this machine's model to Claude Code on another
  computer through [ggrun-client](https://github.com/raketenkater/ggrun-client)
  (TUI: Claude Code → Remote client). The TUI announces it once after upgrade;
  `GGRUN_NO_WHATS_NEW=1` hides such notices.
- Chat-template override for Qwen4 models (qwen4exp).
- `ggrun cache hold|release|status` (Linux, opt-in): keep a model's weights locked in RAM between launches; sparse lookup tables stay unlocked.
- Calibration records keep the measured finalist's speeds, turn times, score and argv hash, and the baseline's own cost estimate, also when the baseline wins; existing records stay valid.

- Experimental AMD selection (`GGRUN_EXPERIMENTAL_AMD=1`): `amd:`/`pci:` selectors
  work on hosts whose GPUs are all AMD, and identical AMD cards can be selected on
  a Vulkan build, each with its own memory admission.
- Card choice for MoE models that fit in the memory of the selected AMD cards (`amd:`, `pci:` or `RESERVED_GPUS`): the launch uses the fewest cards that hold the model and its context (at least 204,800 tokens for each slot of a typed `--parallel`), or the fastest layout saved with `ggrun layout-result add` (one on fewer cards if it is at most 3% slower), and says which and why; `GGRUN_PLANNER=general` turns it off.
- MoE models too large for the selected AMD cards keep every layer and the context on the cards; only the experts of the first layers, as few as possible, stay in RAM, and the launch says how many. The batch size follows from the memory the backend measures. If only ggrun's estimate says that a model is too large, the memory check decides before any experts go to RAM.
- Temperature stop on every launch that selects AMD cards (Linux): each card stops 10 °C below its own critical junction temperature and at its critical memory temperature; `AMD_JUNCTION_STOP_C` or `AMD_JUNCTION_CRIT_MARGIN_C` replace that margin and `AMD_MEM_STOP_C` lowers the memory stop; a card that cannot be read or is in use is refused; `AMD_POWER_CAP_W` and `AMD_FAN_SERVICE` add checks. After a stop ggrun exits with status 4.
- `RESERVED_GPUS` (GPU UUIDs or `pci:<address>`) keeps cards free of launches without `--gpus`; when only AMD cards are left, plain `ggrun <model>` runs on them with the `llama-server` that `AMD_LLAMA_SERVER` names (Linux).

- A backend that dies or hangs while serving, also beside Claude Code, is restarted with the same command, at most 3 times an hour and only after its process is gone and its cards have room for it; `SERVE_HANG_TIMEOUT` (seconds, default `auto`, 0 = off) sets the hang limit.
- A GPU that drops off the PCI bus while serving stops the server and is named; ggrun then exits with status 4, as it does when the restarts are used up or a temperature watchdog stopped the server.
- `--yes` (`-y`) answers a launch's questions.
- Config keys for options of a launch: `BATCH_SIZE`, `CACHE_RAM`, `CALIBRATE`, `CLAUDE_MAX_ACTIVE`, `CLAUDE_PROFILE`, `CLAUDE_REVIEWER`, `CPU_ONLY`, `CTX_CHECKPOINTS`, `FORCE_SPEC_MOE`, `MMAP`, `NO_CACHED_CONFIG`, `THREADS` and `UBATCH_SIZE`.
- Config keys for options of `llama-server`: `CACHE_REUSE`, `CHECKPOINT_MIN_STEP`, `CONTEXT_SHIFT`, `CPU_RANGE`, `FLASH_ATTN`, `LAZY_MODE`, `MLOCK`, `OP_OFFLOAD`, `SPEC_DRAFT_N_MAX`, `SPEC_DRAFT_NGL`, `THREADS_BATCH` and `VERBOSITY`. One that the backend or the model cannot do is left out, and the launch names it.
- Flags for what only the config file could set: `--amd-fan-service`, `--amd-junction-margin`, `--amd-junction-stop`, `--amd-llama-server`, `--amd-mem-stop`, `--amd-power-cap`, `--health-timeout`, `--ngram-stage-dir`, `--ngram-staging`, `--port-auto`, `--reserved-gpus`, `--search-backend`, `--search-searxng-url`, `--serve-hang-timeout` and `--support-model`.
- Flags and config keys for the AMD card planner (`--planner`, `--planner-layout`), the restarts (`--restarts-per-hour`, 0 is never), the test after the first start (`--first-start-test`, `--first-start-test-time`) and the time of the speed search (`--calibrate-time`). `MAX_RESTARTS` and `KEEP_ALIVE` never had an effect; a launch now says so when one is changed.
- TUI: Settings → Advanced (`s`, then `a`) for options that have no row elsewhere, and More options (`o` on the page of a model) for what one launch can set but no config file: cards, placement, draft model and projector file.
- `ggrun config set KEY VALUE` saves one setting, as a row of the TUI does; `auto` takes it out of the config file.
- `auto` as the value of a flag or config key gives that value back to ggrun, also in the rows of the TUI's Settings, where Context now takes a number.
- `--ctx-min` and `CTX_MIN` set the least tokens an automatic context gives each agent, instead of 204,800.
- The launch says when a saved layout result does not count, because it was measured with other batch sizes or another cache type.
- `--cache-ram 0` and `CACHE_RAM=0` run without a prompt cache in RAM.
- One line says why a chosen `--spec` mode is left out: no GPU, a MoE model without `--force-spec-moe`, or a backend without n-gram drafting.
- A `--calibrate-time` longer than the last one repeats a speed search that ran out of time.
- After a temperature stop because an AMD card's sensor became unreadable while serving, ggrun restarts the server under a new watchdog once every sensor, the power cap and the fan service pass the start check again; any other temperature stop stays final.

### Changed

- An automatic context has at least 204,800 tokens for every slot, or the model's own limit, where the machine holds them: with a smaller cache type or more experts in RAM, then with the cache in RAM. A dense model that fits on the GPUs stays there with the longest context they hold. One line says when a context is shorter or needs RAM, and names the start that changes it.
- `--claude-code` starts only as many slots, up to four, as can have that context each (64k each before). Subagents may wait for each other more often; `--parallel N` keeps the number.
- A typed `--ctx-size` keeps the cache on the GPUs if they hold it, with a smaller cache type or more experts in RAM, instead of moving the cache of every MoE model larger than the GPUs to RAM; a typed `--kv-placement`, or the backend's own `--no-kv-offload`, still decides.
- Automatic tuning no longer tries contexts below 204,800 tokens per agent, and a larger microbatch no longer shrinks an automatic context below that.
- A saved plan with a context below that minimum is planned anew when clearly more RAM is free than when it was saved. One that needs more RAM than is free now is planned again with a prompt cache of the right size instead of being refused.
- Checksums of the engine's files are kept between starts; an unchanged file is not read again.
- A launch is not tested again after two complete tests ended as degraded; another prompt cache size is the same launch, and `--first-start-test` tests it again.
- On Linux and macOS, stopping a backend that runs without a memory scope ends as soon as it is gone, not always after 2 seconds.
- A launch whose configured or default port is taken by another server uses the next free one (up to 20 further) and says so; a port given with `--port` is still refused, and `LLM_PORT_AUTO=false` keeps the configured one too.
- A launch and a dry run name the `llama-server` flags they pass on without planning with them, for example `--tensor-split`, and the settings of the config file or environment that decide something in them.
- `-np`, `-mm` and `--swa-checkpoints` are read like `--parallel`, `--mmproj` and `--ctx-checkpoints`; before, the server got `-np 4` with a plan for one request.
- `ggrun help` lists every option with what ggrun does without it; [reference.md](docs/reference.md#options) also has the config keys.
- A `llama-server` flag you set takes the place of ggrun's own, so none is given twice. `-ot` rules now stand in front of ggrun's and `--n-cpu-moe` or `--cpu-moe` replaces them; before, neither had an effect on a model ggrun placed.
- A typed flag also wins over a saved value of another option that contradicts it, for example `-b 512` over `UBATCH_SIZE=1024`; the launch says which saved value gave way.
- Claude Code mode starts from a saved `PARALLEL` above 1, where the command always started from 4, and the speed search leaves a saved number alone. The TUI no longer turns it into a typed one: as from the command line, ggrun lowers it, with a line, where several requests break a model or leave each too little context.
- `--planner-layout` and `--planner subset` say when they have no effect on a launch.
- `--flash-attn off` and `FLASH_ATTN=off` plan with an uncompressed cache; before, the server refused to start with ggrun's compressed one.
- `ggrun daemon` names the saved options it leaves out, and refuses to start with `CPU_ONLY`, which it cannot keep.
- `ggrun config show` lists settings by topic: your value and where it comes from, or `auto` with what ggrun does.
- A config key that is no setting, and a wrong value that was read without a word, such as `VISION=ja`, is named in one line.
- A numeric `--gpus` is refused while `nvidia-smi` reports no GPU although an NVIDIA card runs on the `nvidia` driver, or is installed at all when `RESERVED_GPUS` is set: the number could name an AMD card.
- After a refused memory check the card planner answers every card that is short, not only the worst one, so the layers can be spread differently than before.
- A launch on selected cards (`--gpus`, `RESERVED_GPUS`, `--cpu`) no longer waits for or fails on memory in use on the other cards.
- Launches on selected AMD cards with a HIP (ROCm) build no longer set `CUDA_DEVICE_ORDER` and `CUDA_SCALE_LAUNCH_QUEUES`.
- `ggrun dry-run` replays the saved verified config a launch of the same scope would replay.
- `ggrun dry-run` stops with exit 1 where a launch without a terminal would: a plan that needs disk-backed mmap is refused until `--mmap` approves it, and a plan the host-memory limit cannot contain is re-planned or refused.
- `ggrun dry-run` applies what a launch learns before it loads: the reserve from the previous Claude Code run's out-of-memory log, and the removal of a generated flag the backend's parser rejects. It works on a private copy and saves nothing.
- `ggrun dry-run` runs the launch's memory admission and shows the re-planned command a launch would load; it exits 1 where the launch would refuse before loading, and its own estimate refuses a plan only when no memory oracle can check it.
- `ggrun dry-run` adds to a refusal for lack of host memory that a launch waits for memory a stopped server is still returning, while a dry run checks once.
- `ggrun dry-run` says in one line when a first launch would still calibrate after loading.
- A backend stopped from outside (exit 0, SIGINT, SIGTERM) ends ggrun with status 0 instead of 1.
- Go 1.27.5 (standard-library security fixes).
- Load progress: a MoE model over 100 GiB gets 60 minutes without load progress instead of 30, lazily mapped lookup tables no longer count toward the bytes to read, and the backend's resident growth shows on the progress line and counts as load activity, so a load that re-reads evicted cached pages is not reported as stalled.
- A model start now fails only after its load stops making progress (page cache of the model file, reads, scope page faults, backend output) for the size-scaled startup limit, instead of at a fixed limit; the allocation probe shows the same progress line, symlinked model paths are tracked, and `HEALTH_TIMEOUT` (seconds), when set, is a hard total limit per start.
- `ggrun download` always runs the downloader built into the binary, so an
  older installed copy can no longer reject its flags. `LLM_SCRIPT_DIR`,
  `LLM_SERVER_HOME` and the app homes no longer select it; set
  `GGRUN_DOWNLOADER=<file>` to run a specific one.
- Extracted helper scripts are refused from a cache directory other users can
  write; without a user cache directory the fallback is per user.

### Fixed

- A dense model with its KV cache in RAM gets a prompt cache sized for what that cache leaves free, not for the whole RAM.
- A launch that plans a larger context for a long `--claude-resume` conversation no longer splits it into more slots, each too small for that conversation.
- A `ggrun` started inside Claude Code no longer takes over the relaunch markers of the launch that serves it.
- The dry run prints the server command with the loading flags the start passes (`--load-mode`).
- TUI: a text field opens with the cursor at the end of its value, not where it stood in the field before.
- After an engine update the first-start check runs again, also when the server command is unchanged.
- A flag with a value in front of the model, such as `ggrun --calibrate off model.gguf`, no longer fails as an unknown command.
- `--flag=value` works for the `llama-server` flags ggrun knows, such as `--flash-attn=off`; the server refuses that form.
- A launch with a typed placement, such as `--tensor-split`, no longer saves its lowered plan for launches without it.
- Saving the approval of a live memory probe no longer writes environment overrides into the config file.
- Saving a setting in the TUI changes only its line in the config file; before, comments and unknown keys were lost.
- Backends loaded through the library hub find the rocBLAS and hipBLASLt kernel folders that lie beside their libraries.
- An out-of-memory failure of a ROCm (HIP) backend at the start, during warm-up or while serving is recognized like a CUDA one and starts the same recovery.
- `ggrun dry-run` runs the launch's memory preflight on the argv it prints and shows the per-device result; it exits 1 when the preflight fails closed. It starts no server and writes no measurements.
- A backend that reports a lost GPU device while serving (Vulkan `device lost`) is stopped and restarted with the same placement, with a notice, instead of failing every later request until it aborts; at most three such restarts per session.
- AMD-selected launches record the compute buffers their Vulkan or ROCm devices report, kept apart from CUDA launches of the same build.
- A launch's recorded compute buffers now note which cards owned no layers, so a later plan can tell a partial graph from a layer owner's.
- A plan with a VRAM margin (`--vram-headroom`) now reads the measurements its launches recorded, so it reserves measured compute buffers instead of the first-launch estimate: evidence is keyed by the cards' own VRAM totals, probes filed under the earlier margin-reduced key are still read, and saved plans keep the margin in their key.
- A card whose compute buffer was measured while it owned no layers is charged the largest measured graph when a later plan gives it layers, and its own graph counts as unmeasured until a launch measures it; such rows also no longer pull down the derived compute coefficient.
- Dry run: `planner` lines show the compute reserve the planner held beyond the table's graph column, labelled estimated or measured.
- `--spec mtp` accepts an MTP companion that holds only its NextN blocks without running the fit tool on it, which cannot load such a file; admission charges its memory from GGUF metadata, including the recurrent rollback state of qwen4exp targets and the hyper-connection width of the MTP hand-off. `--spec auto` is unchanged.
- Dry run: the candidate line counts plans that need memory admission separately from infeasible ones, a verdict line says what the estimate shows and that admission decides, and a plan the gated (non-CUDA) admission would refuse before its memory check (no fit tool, tensor split) now exits non-zero.
- Launch: after a re-plan during memory admission, the final placement and server command are printed before the load.
- DeepSeek-V4.1 GGUFs that keep the Engram tables in one `per_layer_token_embd` tensor are recognised as a sparse lookup tier (still host-held, as before, without a reviewed loader), and the draft block's `dspark.*` keys no longer replace the main model's expert counts.
- Identical AMD cards on a ROCm build: the memory check before the start charges each card its own free memory, not that of the fullest one.
- Three or more identical AMD cards on Vulkan: a card whose use is within twice the order check's tolerance of another identical card's is planned at the fuller one's use, so a swap the check cannot rule out is never under-charged.
- The experimental non-CUDA memory admission no longer refuses a launch whose `--device` uses fewer of the selected cards than were selected; cards the argv excludes must show no memory and are not charged.
- Qwen3.8 chat template no longer fails on content parts of an unknown type (for example
  Claude Code `tool_reference`); they are named as omitted.
- The installed-Claude-Code contract tests find the Auto review marker in
  Claude Code 2.1.339 and later, which store it as UTF-16LE.
- Claude Code: an effort level the model's chat template rejects (for example
  `xhigh`) is sent as the nearest level it supports instead of failing with
  HTTP 400; the default effort follows the served model.
- The TUI starts much faster with many models: embedded chat templates are
  read through a buffer instead of one syscall per vocabulary entry, headers
  are read concurrently, and parsed headers are cached by path, size and
  modification time.
- The catalog refresh counts only real leaderboard scores when checking a
  scrape, so a scrape that lost its scores no longer passes on kept `~`
  estimates; the index conversion fit ignores a single mismatched model; a
  version label on the page without a rescale no longer changes the version.

## v3.2.13 — 2026-10-29

### Added

- `GGRUN_SCOPE_MODE=none` runs the backend without cgroup memory containment on
  hosts without systemd.
- `ggrun download` passes `--dir`, `--quant` and `--yes` through and has
  `--help`; `--yes` takes the recommended quant.

### Changed

- The downloader skips draft heads and companion-sized files, checks free disk
  space first, honors an exact repo, and keeps quant subfolders under the repo
  folder.
- MoE speed estimates keep the backbone on GPU and scale expert cost with the
  measured memory bandwidth.
- Hosts with NVIDIA GPUs older than compute capability 7.5 default to Vulkan;
  the CUDA bundle's kernels do not run there.
- The catalog refresh survives bad repos, matches model names more strictly,
  and lists reviewed models without a score as estimates after scored ones.
- Recommendations use Artificial Analysis Intelligence Index v5. Models not yet
  re-evaluated keep a score converted from v4 (shown with `~`); the refresh
  refuses a thin, gutted or silently rescaled leaderboard scrape.
- Python 3 is required to launch (GGUF metadata); the installer installs it and
  self-checks `parse_gguf.py`.
- The Docker images run without a cgroup scope (`GGRUN_SCOPE_MODE=none`), and
  the GPU images ship `llama-fit-params`.

- Remote Claude client mode in the TUI and `--claude-code --headless`: the server
  serves an authenticated gateway while the separate ggrun-client runs Claude,
  files and tools on the client computer. HTTP(S) is generic; Tailscale is optional.
- Headless serving reports active and queued main-model requests from in-memory
  counters. Shutdown revokes readiness before model teardown.
- Preserve worker handbacks when a backend template cannot consume system-role
  entries inside a conversation, using Claude's capability retry.
- Stop the owned Claude companion before checking whole-launch memory release.
- Charge Linux cgroup growth reserve only on platforms with the containment gate;
  default small macOS CPU launches no longer pay a phantom Linux-only reserve.
- Native remote contract CI on Linux, Windows and Apple Silicon macOS. macOS
  package installation and its default synthetic CPU launch are required checks;
  these do not establish real Metal inference qualification.

### Fixed

- A memory-mapped expert plan's `memory.high` leaves room for the mapped
  experts, so they stay in page cache instead of being re-read per token.
- Timed launch probes wait for idle slots, and a canary that is only slow on a
  healthy backend degrades the profile instead of rejecting it.
- On Windows the backend is killed with ggrun through a job object, and the
  Claude Code health monitor stops before the backend does.
- Saved config paths keep Windows backslashes, and config saves are atomic;
  Claude Code project keys match the client, including long paths.
- `ggrun update` works on Windows with ggrun running, and on Linux without a
  system Go; `parse_gguf.py` runs under a verified Python 3.
- `LLM_INSTALL_MODE=release` on a host with a working llama-server keeps that
  backend and still installs ggrun from the release bundle.
- The installer fetches a source tarball when git is missing, and finds upstream
  llama.cpp prebuilts in recent releases, not only the latest.
- The TUI lists models downloaded to a custom folder, and saves settings
  without one-off `LLM_*` environment overrides.
- The printed Claude Code recipe now sets the same variables as `--claude-code`,
  including `CLAUDE_CODE_ATTRIBUTION_HEADER=0`, so copied setups reuse the cache.
- The Workflow hook asks before running a rewritten Workflow unless the session
  is in Auto or `bypassPermissions` mode.
- `ggrun claude resume` against a live server goes through its ggrun router when
  it is still running, and installs the Workflow hook either way.
- A non-zero Claude Code exit now says why the server is stopping.

## v3.2.12 — 2026-10-18

### Changed

- `ggrun download` verifies downloaded files, and the installer keeps the
  hardware recommendations it printed.
- Claude Code mode sizes an automatic context for the session being resumed.
- After a verification OOM the launcher waits for the memory to release and
  relaunches once with the adjusted plan instead of exiting.

### Fixed

- The catalog refresh decodes the current Artificial Analysis model table and
  keeps main-model parameter and MoE evidence.
- ik_llama.cpp: the log level is no longer raised (it logged every request
  body), and `--fit` stays inside the allocation guard.
- Backends that print usage and exit 1 are accepted, and GPU buffers are
  verified on forks without a device-list option.
- A commit-stamped build is no longer offered every release as an update.

## v3.2.11 — 2026-10-13

### Added

- `ggrun version --json` reports the build identity and the resolved executable.
- Serving ends with a clear error when the backend aborts or hangs, instead of
  leaving the client waiting.
- Memory growth measured while serving is used by later launches.

### Changed

- Recommendations use complete model artifacts (MiMo V2.6 repaired; draft heads
  and companion files excluded, also from a fetched catalog). Smartest ranks by
  capability across models whose backend the first launch builds (`+`); Best
  overall and Fastest list models that run now first, and Best overall puts
  models predicted below 6 tok/s after usable ones. Rows a default launch
  serves on Vulkan on an NVIDIA host are marked `^`.
- Claude Code mode serves Qwen3.5-3.8-family (SSM layout) models on one slot by
  default; `--parallel` still overrides.
- The backend's context shift is off for every model; a full context returns
  an error instead of silently dropping half the conversation.
- A reviewed fork recipe is offered before open pull-request discovery.
- The installer writes `LLM_BACKEND=auto` and falls back to github.com when the
  GitHub API is rate limited (checksums are still required).

### Fixed

- Memory planning for delta-net hybrid recurrent state, windowed attention on
  ik_llama, Gemma 4 KV, and CPU-only hosts (KV, checkpoints, logits buffer,
  containment reserve counted once).
- Runtime out-of-memory recovery keeps the crashed context, batch and KV
  placement, learns from failures during verification, and files the reserve
  under the GPUs the backend ran on.
- A KV-cache allocation failure at startup lowers context by the device's
  actual deficit; converging startup checks get a bounded number of retries.
- The first-launch cache check is bounded by measured prefill speed.
- The CUDA bundle includes upstream ik_llama #2356; IQ1_M models no longer abort.
- `GGML_ABORT` output is recognised as a backend failure immediately.
- Relaunch probes the port the way the backend binds it; a relaunch after a
  different backend no longer fails to bind.
- A multimodal projector file is refused as a model.
- `ggrun download` uses the installed downloader, not one in the working
  directory.
- Speed estimates for dense models that spill to system RAM.
- Dense multi-GPU plans reserve the same unmeasured CUDA overhead as the
  allocation guard; Claude Code mode on a fresh install starts again.
- ik_llama layer splits are planned by bytes, as the backend assigns them.
- A cuBLAS error counts as out of memory only from a VRAM sample taken while
  the failed backend still holds its memory.
- A `--cpu` launch builds a CPU backend for an unsupported architecture.
- An architecture current mainline llama.cpp supports is built from mainline
  before open pull-request discovery is tried.
- A models directory that is itself a symlink lists its models.

### Known issues

- `--claude-code` with four slots does not start on multiple GPUs (the backend
  assigns layers by bytes); the default single-slot launch works.
- On NVIDIA hosts, very large MoE models default to the Vulkan build, roughly
  3x slower than CUDA; the first launch offers a CUDA build.
- Windows GPU serving is untested.

## v3.2.10 — 2026-09-23

### Added

- Automatic backend provisioning: CUDA builds for architectures supported only
  by the Vulkan backend, installation of discovered llama.cpp pull-request
  forks, and build offers for architectures no installed backend supports.
- Backend health monitoring during launch verification.
- CI coverage for `--ai-tune` when running as root (#64).

### Changed

- The TUI default launch now uses the same configuration as the CLI default.
- Optimizer results are retained when a profile cannot verify cache reuse, and
  retries of an incomplete measurement are bounded.

### Fixed

- Compatibility with backends that use `--load-mode` instead of the mmap flags.
- Relaunch reliability after large models.
- Vulkan device ordering and Windows architecture detection.
- Speed estimates in model recommendations.
- KV cache planning for looped transformer models.
- Convergence of memory recovery re-planning.

### Other changes

- **Agent transport hardening now fails early and records truthful phases.**
  Workflow calls with competing `name`, `script`, or `scriptPath` sources are
  rejected instead of silently following tool precedence; materialized scripts
  are read back before approval, and large protocols are kept by file reference.
  Request telemetry retains HTTP TTFB but measures prefill/decode from the first
  generated SSE delta. Claude Code stage-1 verdicts whose configured
  `</block>` stop sequence is correctly stripped from response content are
  accepted unchanged and recorded distinctly; prose,
  conflicts, and incomplete decisions still take the safe main-model fallback.
- **Host-offloaded agent serving now schedules active phases separately from
  allocated slots.** Multi-slot MoEs keep their requested context capacity,
  but long cold prefills serialize across the shared CPU-expert/PCIe path;
  bounded small or cache-hot appends may enter an idle slot only after the
  active request emits its first generated SSE delta. Router status exposes prefill/decode
  occupancy, and cancellation telemetry identifies queue versus service plus
  recurring 60-second and 600-second client-deadline signatures.
- **Reviewer verdicts honor Claude Code's stop-stripped stage-1 contract.**
  Claude Code deliberately configures `</block>` as a stop sequence and accepts
  the closing tag as optional; llama.cpp therefore returns `<block>yes` or
  `<block>no` while counting the sampled delimiter tokens. ggrun previously
  rejected those healthy answers and retried them on the slow main model. The
  reviewer route now keeps a 32-token tokenizer-safe budget and accepts only
  an exact, unambiguous stop-stripped verdict without rewriting it. Opaque
  named Workflow calls whose agent timeout cannot be rewritten are rejected
  before work begins with an inline/scriptPath retry instruction instead of
  silently restoring the private long-running-agent deadline.
- **Phase diagnostics now retain measured PCIe traffic.** NVIDIA sampling maps
  per-GPU RX/TX MiB/s into cold-prefill, append, decode, and mixed evidence.
  PCIe is called saturated only when measured traffic crosses 65% of a known
  link ceiling; otherwise DDR, synchronization, and transfer remain explicitly
  unresolved. Calibration schema 19 also records the exact class and reason of
  an unavailable finalist and refuses to suppress a retry from an unexplained
  failure.

- **Agent-parallel optimization now measures the concurrency it intends to
  serve.** The inherited single-slot server default no longer collapses the
  `agent-parallel` workload to one runnable turn. Automatic launch models at
  least two independent agent lanes, removes slot-width challengers above the
  declared demand, and still measures p1 versus p2 before changing a
  host-offloaded model's live admission. A validated winner admits only the
  number of lanes represented by its workload evidence; cold and
  admission-only launches remain serialized, while explicit `--parallel` and
  `--claude-max-active` continue to win.
- **Automatic optimization no longer reloads a known-unavailable finalist on
  every identical launch.** A bounded challenger ladder that fails only typed
  exact-admission checks is cached as scoped admission evidence after the
  restored baseline passes its lifecycle gates. That evidence suppresses the
  same destructive retry without claiming that the baseline is fastest;
  timeouts and incomplete benchmarks remain retryable.
- **Recurrent context checkpoints are charged before host cgroups are
  tightened.** Hybrid/recurrent launches reserve checkpoint RAM per checkpoint
  and per slot even when GGUF metadata exposes no sliding-window geometry. The
  first functional canary's exact backend-reported checkpoint size is persisted,
  applied to the live host footprint, and carried by verified configs. A later
  cgroup OOM is now a typed runtime failure that revokes unsafe placement,
  calibration, lifecycle, and verified-config evidence instead of appearing as
  an unexplained server exit.
- **Cheap-tier and classifier calls use the seated reviewer instead of
  queueing behind main-model work.** With a review-only reviewer (no worker
  companion) the router previously sent `local-fast` traffic — Claude Code's
  permission classifier and haiku-tier background calls — to the main model,
  where 45–80 s behind a single slot's long foreground streams timed out tool
  calls and blocked Workflow fan-out agents. The cheap tier now routes to the
  seated reviewer whenever the prompt fits its context, keeping the same
  visible-notice and overflow-fallback contracts as the classifier lane.
- **The routed prompt token estimate errs high.** `estimatedPromptTokens`
  divided body bytes by 3 and could score code-dense or escaped-JSON prompts
  below the reviewer's real window: reviews of 65,675 tokens arrived past a
  65,536-token estimate and overflowed the reviewer with a 400. A 2-byte
  divisor replaces the 3-byte one; a conservative false positive merely falls
  back to the main model before the reviewer is overrun.
- **Rejected reviewer verdicts are recorded.** A reviewer answer whose text
  fails the `<block>` verdict contract now writes a
  `reviewer-rejected/invalid-verdict` metrics row next to the main-model retry,
  instead of leaving a template or format mismatch indistinguishable from
  reviewer unavailability in the request log.
- **Standard launch now diagnoses performance per agent phase.** The bounded
  workload retains separate cold-prefill, cache-backed-append, decode, and
  mixed-traffic GPU samples plus Linux process-tree CPU, RSS, and disk-I/O
  deltas. A typed conservative classifier distinguishes capacity, GPU
  compute/memory/topology, host execution, the still-ambiguous CPU-expert path,
  storage faults, scheduler starvation, and pipeline underfill. It can
  prioritize one matching complete finalist, but exact admission and the
  repeated phase-regression-gated live A/B remain the only promotion authority.
- **Core optimizer edits now have an explicit review boundary.** Root agent
  instructions and Claude memory import a written change contract, critical
  optimizer paths have CODEOWNERS, and a dedicated CI check runs the uncached
  `scripts/verify-core-engine.sh` formatting, focused-test, and vet gate. The
  contract preserves fit-before-speed,
  complete configurations, explicit user constraints, phase safety, versioned
  evidence, and bounded lifecycle behavior.
- **Claude Code status line now shows decode tok/s, not only prefill.** The
  progress monitor took its decode rate only from the `/metrics` gauge, which
  submits a task into llama-server's scheduler and therefore timed out on the
  monitor's 3 s budget exactly while a long decode owned the scheduler — so
  the status line showed prefill-only during generation. The monitor now
  parses the backend's periodic `tg_3s` windowed-rate log line (the same
  per-task stream prefill already used), prefers it over the whole-run
  `/metrics` average, gives that scheduler-backed endpoint one short
  cancellable attempt with an independent two-minute backoff, and merges
  prefill + decode rates in the passive log path.
- **CPU-expert launches pin llama.cpp to physical cores for prefill and
  decode.** Agent turns pay the same DRAM-bound expert GEMM on cold ingest and
  on token generation. For CPU-expert paths, ggrun now passes `--cpu-range` /
  `--cpu-strict` and only exactly advertised batch counterparts, using a
  contiguous set of online physical cores allowed to the Linux process. It
  omits affinity when topology/capability proof is incomplete, re-derives it on
  verified-config reuse, and scopes performance evidence to the resulting host
  policy. A host script documents the remaining Linux knobs that need root.
- **Model start now reports overall elapsed time and ETA.** The health-wait
  spinner already showed a phase line on a TTY; Claude Code and launch logs
  only recorded "health check OK after 12m". ggrun now prints the model size
  at start, keeps a live status line on a TTY, and writes a newline progress
  snapshot about every 10 seconds (elapsed, remaining estimate from the
  observed read rate, bytes read, phase) until the server is healthy.
- **qwen4exp PLE accounting is versioned and no longer charged as GPU VRAM.**
  A launch that cannot fit with "no GPU has free VRAM after CUDA/compute
  overhead" was packing the ~27 GiB `per_layer_token_embd` table onto every
  card because `~/.local/bin/parse_gguf.py` predated host-resident accounting.
  ggrun now prefers helpers exposing tensor-accounting schema 2, records PLE
  tensor presence separately from its byte count, and fails closed only when a
  stale parser cannot make that distinction or reports an unaccounted present
  tensor. Valid qwen4exp GGUFs with no optional PLE tensor remain supported.
- **Guarded allocation evidence now survives unlabelled backend buffers without
  leaking across placements.** Complete CUDA peaks and the host cgroup peak are
  persisted with a hash of every allocation-affecting strategy coordinate.
  Matching aggregates are exact even when a backend reports model weights only
  as `unaccounted`; a changed split, batch pair, KV/mmap/checkpoint policy, or
  speculation shape cannot reuse them. A later KV-only launch observation no
  longer erases the complete guarded breakdown. Calibration schema 17 also
  retires baseline-only decisions that were previously marked performance
  tuned without a measured challenger outcome.
- **Unsupported architectures search open llama.cpp PRs and Hugging Face GGUF
  cards for a supporting fork.** When no installed backend can load a GGUF
  architecture and no reviewed recipe names it, ggrun queries the official
  llama.cpp pull-request index and the publisher's Hugging Face model card
  (from local `quantized_by` / name metadata, then a Hub architecture search).
  Only official `ggml-org/llama.cpp/pull/N` links are followed. The fetched PR
  must return the same official number/URL, mention the requested architecture
  in its current title/body, expose a GitHub HTTPS head, and pin a hexadecimal
  40-character commit; detail fetches are bounded. Publisher-cited PRs and
  titles that add the architecture rank ahead of later fix PRs that merely
  mention it. An open unmerged github.com head is offered as an isolated
  `.src/fork-*` clone before falling back to a mainline backend update. The
  lookup is architecture generic; a network miss fails closed to the existing
  update prompt.
- **Standard launch now keeps MoE fit placement separate from performance
  hypotheses.** The stable planner still resolves the fit-first baseline; a
  sole `--tensor-split` owner is generated only as one fully recomputed roomy
  challenger. The frontier ranks candidates by phase-aware backbone, routed
  GPU-expert, CPU-expert, and activation-transfer cost rather than by an
  `moe-owner-*` name. Optimizer challengers fail closed on the first exact
  admission miss instead of walking the fit recovery ladder.
- **Roomy MoE optimization now distinguishes compute ownership from storage.**
  The bounded frontier fully recomputes every feasible GPU as a sole
  ordinary-layer/KV/output owner while the remaining cards store complete
  routed-expert layers. PCI-keyed SM sampling spans the complete agent trial;
  sustained imbalance between ordinary-layer owners can help select one
  predicted-faster topology. An idle expert-storage card is not itself a
  balance defect, and utilization cannot promote a costlier owner. Exact
  allocation admission and the normal live workload/lifecycle gates remain
  promotion authority. Recovery to a safe argv no longer suppresses roomy
  performance measurement, while exact-ledger tight launches retain their
  proven-shape filter.
- **The automatic agent screen now fits its own time budget and scores cold
  work.** A short uncached prefill pilot selects one rounded per-lane prompt
  geometry for both baseline and finalist; slow CPU-expert MoEs no longer time
  out trying to run the fixed two-lane ~8k-token prompt inside a 20-minute
  controller, while fast models retain the full screen and explicit maintenance
  remains full-length. Promotion now minimizes the repeated cold-ingest plus
  cache-backed-append scenario instead of ignoring cold prefill in the score.
  Prompt bytes are persisted, mismatched geometry fails closed, and workload
  profile/calibration schemas invalidate older append-only decisions.
- **Automatic core optimization now measures one finalist, not every idea.**
  Standard TUI/CLI launch calculates the complete safe candidate set, selects
  one highest-confidence neighbor (preferring exact allocation evidence), and
  benchmarks only it against the stable baseline. A failed finalist or baseline
  win becomes a reusable scoped decision after normal canaries; explicit `--calibrate on`
  retains the wider maintenance sweep. Tuned batch/ubatch survives every
  backend-measured placement recompute. Exact allocator evidence can no longer
  authorize a changed argv: denser MoE replans are contained again and lateral
  tensor-split churn retains the proven placement. Very large models now print
  a long-load warning before the first backend or reviewer start.
- **Parallel-agent batch and microbatch are now measured together.** Claude
  hybrid/recurrent serving starts from a valid `128/128` fairness baseline
  instead of emitting `128/512` and relying on llama.cpp's silent clamp.
  Candidate generation covers a bounded `256/128` through `512/512` ladder;
  automatic launch screens one calculated finalist and maintenance mode can
  traverse more. The workload uses two repeated cold-ingest-plus-cache-append
  scenarios, aggregate decode, and foreground decode under competing prefill.
  End-to-end workflow wall time—not a weighted tok/s score—is authoritative.
  Every batch pair is recomputed through the coupled
  placement ledger, and an exact/explicit ubatch can no longer be silently
  derated into another configuration. Recovered or runtime-OOM shapes never
  become screened winners. Screened decisions are reusable only with explicit
  `--calibrate on`. Ordinary `auto` launch now owns a bounded candidate search
  and promotes its exact winner only after the repeated agent screen, cache
  branch/replay, functional/gateway, lifecycle, and clean-relaunch gates.
  Workload and calibration schema versions retire the old evidence, explicit batch intent
  is preserved, and tune overlays enforce `ubatch <= batch`. AI Tune cannot
  mutate batch/ubatch in any workload, including through old cached/community
  overlays, because it does not own placement recomputation; parallel-agent
  Tune uses the same direct turn-time objective for its remaining safe flags.
  Full verified-config replay now preserves hybrid/MoE runtime semantics, and
  its schema plus planner scope are advanced so an older direct-start record
  cannot bypass the recurrent fairness or context-shift policy.
- **Hardware bandwidth can be measured and bound to the exact machine.**
  `ggrun detect --bandwidth` measures host memory and pinned CUDA transfer
  paths, persists only a complete CPU/RAM/GPU/PCI fingerprint, and feeds valid
  observations into MoE placement and recommendation speed estimates. Stale,
  corrupt, partial, or mismatched profiles fail closed to derived topology.
  (`8da0520`)
- **Dense multi-GPU placement uses the fastest VRAM first.** When every device
  has known memory bandwidth, fully resident layer splits fill the fastest
  usable VRAM before adding slower cards, account for combined weights and KV,
  and leave unnecessary GPUs available. Degenerate zero-capacity and
  all-zero-tensor-split cases now fall back safely instead of emitting invalid
  backend arguments. (`695ed42`, `1509bcb`, `10ba58f`)
- **Automatic context fit now spends VRAM deliberately.** `--ctx fit` sizes
  against available VRAM, keeps KV resident where possible, rounds only to
  1024-token granularity rather than discarding up to half the proven window,
  and weighs a larger multi-GPU context against its predicted dense decode
  slowdown. Explicit oversized contexts remain user-owned but receive a
  warning derived from the planner's actual answer. Verified configs are
  versioned so plans from older placement logic are retired. (`3e537d3`,
  `70098f2`, `e74cd05`, `964c6f1`, `7d29692`)
- **Offloaded MoE calibration measures larger microbatches.** Explicit
  `--calibrate on` can challenge the default with bounded 1024/2048
  ubatch candidates, subjects each exact argv to allocation and lifecycle
  checks, and refuses to cache a candidate that needed memory recovery into a
  different shape. Runtime OOM invalidation removes every calibration decision
  for the affected model. (`9c7156d`)
- **Launch safety and diagnostics are fail-closed.** Unknown commands no longer
  become accidental model launches; model errors are reported before waiting
  on an old server; `benchmark` validates its model, flags, port, and running
  server; contained-probe failures retain their evidence path and bounded
  recovery guidance; and KV presets promote to f16 when a model's K/V head
  dimensions cannot represent block-quantized cache types. Exact incompatible
  KV requests fail clearly. (`a9cc4b3`)
- **`--gpus` cannot silently broaden or narrow its hardware scope.** A
  selection naming a missing device is rejected with the detected device list
  instead of dropping indices—or falling back to every GPU when none remain.
  (`8767514`)
- **Claude's local reviewer/worker path is more reliable and explicit.** A
  seated reviewer that crashes, rejects a request, or returns an unusable
  response is buffered and visibly retried on the admitted main route. The
  auto-installer uses the pinned artifact that matches its VRAM reservation and
  supports slow/resumable downloads. Help, TUI labels, dry-run output, and flag
  validation now agree on worker/reviewer roles and the `off` behavior;
  the Qwen3.5-2B review-only profile cannot receive ordinary `local-fast`
  worker traffic; arbitrary reviewer-model overrides also default to that
  review-only capability. Launch verification now exercises the actual XML
  safety-verdict route, and runtime fallback rejects non-2xx, empty, thinking-
  only, tool-only, ambiguous, or malformed reviewer responses before Claude
  sees them. Non-interactive TUI/config commands fail early with actionable
  guidance.
  (`44f99a0`, `e1a95d4`, `7b70ed8`)
- **Claude request telemetry separates work from cancellation.** Requests
  cancelled before their first response byte no longer inflate streamed decode
  time or depress reported decode throughput. Router summaries now distinguish
  successful, failed, and aborted requests and retain aborted queue/service
  totals for capacity diagnosis.
- **Source-checkout updates no longer assume `~/ggrun`.** Update and backend
  maintenance resolve the active checkout, preserve install state, and work
  when the repository lives elsewhere. (`971e196`)
- **The model recommendation catalog was refreshed.** Generated catalog data
  and its recommendation fixtures reflect the latest reproducible snapshot.
  (`88f6f81`)
- **Experimental FreeToken adapter.** An explicitly experimental command can
  launch a FreeToken-compatible sidecar with health checks, bounded request
  handling, and process cleanup. It remains a separate optional development
  lane and is not part of the GGUF placement or release gate. (`eb19f46`)

## v3.2.9 — 2026-09-10

Fixes the Linux bundle from #28 and three defects that stopped ggrun serving
small or unusual models.

- **The Linux bundle is relocatable again.** v3.2.5 through v3.2.8 shipped a
  `llama-server` whose RUNPATH was `/tmp/llama.cpp/build/bin`, a directory that
  existed only on the build machine. The libraries were in the tarball and the
  loader still could not see them, so the backend would not start anywhere
  (#28). Packaging now rewrites RUNPATH to `$ORIGIN`, and only for an ELF that
  actually carries a mis-pointed one: a file with no RUNPATH is left alone,
  because rewriting program headers destroys a statically-linked Go binary. If
  the backend ran before the rewrite and not after, packaging fails instead of
  shipping it.
- **macOS had the identical bug, in Mach-O clothing.** The metal bundle's
  `llama-server` referenced `@rpath/libllama-server-impl.dylib` with nothing in
  its `LC_RPATH` resolving `@rpath` to "next to me", so dyld could not load a
  dylib sitting in the same directory. Packaging now adds `@loader_path` and
  re-signs, since editing a Mach-O invalidates its signature and arm64 will not
  run one that fails validation. This is why the macOS install job had been
  failing.
- **The release build verifies the packaged backend, not the build tree.** The
  old smoke test ran the binary inside its own build directory, where its
  libraries sit beside it. That is why the broken bundle shipped through four
  releases with a green build. The bundle is now extracted to a fresh directory,
  with the build tree hidden, and must run there.
- **A model that states `attention.head_count` but omits `key_length` no longer
  gets an impossible KV cache.** ggrun back-derived the head count from
  `key_length` alone, so both ended up at zero, the block-size guard saw no
  constraint, and it selected `q8_0` for an 8-wide head. llama.cpp rejects that
  at context creation and the backend died during startup. Head width is now
  derived the way llama.cpp derives it, from `n_embd / n_head`.
- **The cache canary fits the context it was launched with.** Its prompt was
  sized in words, which is ~1,700 tokens on an ordinary tokenizer and 15,873 on
  a small vocabulary. Against a 2,048-token context the backend returned HTTP
  400 and ggrun rejected a server that was serving correctly. It now measures
  the tokenizer's real expansion and fits. Where the context cannot hold two
  512-token checkpoints it verifies the completion endpoint and reports prefix
  reuse as unproven rather than failed: degraded, not rejected.
- **The installer probe is scoped to backend adoption.** Probing an existing
  `llama-server` is bounded to 10 seconds with stdin closed, and a backend that
  fails the probe is no longer deleted.

## v3.2.8 — 2026-08-20

- **An Auto review that cannot reach a separate reviewer goes to the main model.**
  A classifier request used to route unconditionally to the reviewer, so when no
  separate reviewer was seated it silently ran on the main model while being
  recorded as a "reviewer" turn and skipping main admission control, and an
  oversized prompt was sent into the reviewer's context regardless. Both cases
  now route to the main model explicitly (self-classify), each with a visible
  notice, and are recorded as `route=main` so they take and release a main
  admission slot — they do run on that backend. The overflow threshold is the
  same constant that builds the reviewer's `--ctx-size`, so the routing window
  cannot drift from the launch.
- **Explicit "off" reviewer option (no separate Auto reviewer).** Whether a
  separate reviewer was seated was purely a VRAM decision — on a box with
  headroom it always launched, with no way to decline it. `--claude-reviewer off`
  and a matching "off" entry in the TUI reviewer/worker selector now seat no
  reviewer at all: no companion reservation, the proactive VRAM gate returns
  early instead of prompting (picking "off" IS the self-review consent), and no
  reviewer process starts. The router then sees no separate reviewer and
  self-classifies with the existing visible notice, so the choice stays explicit
  rather than silent.
- **Installer no longer aborts mid-upgrade on a fork-named llama-server.** With
  any backend path matching `fork-`/`fork_` detected, `report_system_installs`
  ended on a false loop test whose status became the function's return value,
  killing the whole install under `set -e` before any backend work — the failure
  behind "install failed: Linux cuda". `warn_probe_detail` had the identical bug
  and is fixed the same way, so "backend did not start, fall back" no longer
  turns into a hard failure on the CUDA path. Failure reports now also name the
  enclosing function so `BASH_COMMAND`/call-site lines cannot disagree.
- **Config-screen lag, self-review, resume-across-model, decode-in-status.**
  The model-config screen cached two expensive file reads so renders are O(1)
  when config is unchanged; the separate reviewer is only dropped for a VRAM
  model with explicit consent (never silent self-review); "resume latest"
  launches the current model even when the recorded one differs; the status line
  shows both prefill and decode tok/s when both are known.
- **Install keeps the CUDA bundle and still installs llama.cpp.** A downloaded
  CUDA `llama-server` is no longer deleted when `--version` fails on a missing
  CUDA runtime library (NCCL, cublas, cudart). Setup then installs llama.cpp
  Vulkan/CPU instead of compiling ik_llama.cpp. The real `--version` error is
  printed. Source compile runs only when no CUDA ELF landed.
- **ggrun uses a backend that can start.** A CUDA binary that cannot load
  `libnccl.so.2` no longer becomes `LLAMA_SERVER` or wins auto-select over a
  working Vulkan/CPU llama.cpp.
- **CUDA install fetches NCCL when the bundle needs it.** `libnccl.so.2` is
  not the NVIDIA driver and is not in a typical CUDA toolkit. Setup downloads
  NVIDIA's public NCCL redist into the isolated backend box so the existing
  CUDA tarball can start.

## v3.2.2 — 2026-08-17

- **Linux CUDA bundle on latest.** Publishes `ggrun-linux-x86_64-cuda.tar.gz`
  so one-command Linux setup downloads ik_llama.cpp instead of compiling it.
  v3.2.0 and v3.2.1 never attached assets (release preflight died).

## v3.2.1 — 2026-08-17

- Tag only; release preflight failed before package-cuda.

## v3.2.0 — 2026-08-17

- **Linux CUDA release bundle.** The tag publishes `ggrun-linux-x86_64-cuda.tar.gz`
  (pinned ik_llama.cpp) when the CUDA job succeeds. `install.sh` / `install.ps1`
  are attached and listed in `SHA256SUMS`. Self-update refuses an installer that
  is not in that file.
- **Reviewed-recipe selection.** An already-registered MiniMax-M3 (or other
  recipe) backend no longer exempts a *different* selected binary that does not
  implement the architecture.
- **Install docs** list the v3.1.0 assets (CPU/Vulkan/Metal/Windows CPU) and
  treat Linux CUDA as a tagged asset, not a guaranteed historical file.

- **Local Claude Code research no longer dies with `local is temporarily unavailable`.**
  Claude's Auto permission mode depends on a separate supported classifier path and can
  reject Workflow, MCP, WebFetch, and Bash calls before execution on a custom local
  endpoint. ggrun now launches local sessions in non-bypass `acceptEdits` mode, keeps
  the exact DuckDuckGo search/fetch tools pre-approved, and supports an explicit
  `GGRUN_CLAUDE_PERMISSION_MODE=auto|inherit` override.
- **Claude Code shows live local inference progress.** `--claude-code` now adds a
  session-only status line showing queued requests, the active slot, prompt progress,
  token counts, prompt/generation tok/s, and parallel activity. It reads llama-server's
  slots/metrics plus prompt-progress logs without storing prompt content, preserves an
  existing custom Claude status line, and can be disabled with
  `GGRUN_CLAUDE_PROGRESS=off`.
- **Large-MoE placement is topology-aware and load-tested at 1M context.** Slow-link
  GPUs are used as whole-expert storage while dense ownership stays on the fast GPU;
  routing tensors follow their experts, every owner receives measured graph reserve,
  expert placement respects live free VRAM/OOM penalties, and generic huge-KV MoEs can
  move KV to CPU. The DeepSeek-V4 reference plan completed a 60,020-token request plus
  three concurrent workers without OOM or restart. Server and Claude Code request
  timeouts now default to four hours so valid long-context fan-out is not cancelled.

- **Windows GPU without a toolchain.** `install.ps1 -Backend cuda` now downloads
  prebuilt llama.cpp CUDA binaries (server + cudart) from ggml-org by default; the
  from-source build (CUDA Toolkit + MSVC + CMake) remains only as a fallback. Third-party
  installs (the CUDA download, Python via winget) ask for consent first — `-AssumeYes` /
  `LLM_INSTALL_NONINTERACTIVE=1` keep CI and piped installs non-interactive.
- **Windows: CPU-only bundle no longer crash-loops on NVIDIA systems.** The
  default CPU bundle used to emit CUDA offload flags its own binary couldn't
  honor (`unknown buffer type`), which the launcher hid as `failure: unknown:`
  and retried forever. ggrun now probes the active backend's real device support
  before placement: a CPU-only build on a GPU machine runs CPU-clean with a note
  on how to get GPU (`install.ps1 -Backend cuda`). Deterministic load failures
  now fail fast with the backend's real error instead of an infinite restart loop.
- **Windows: model-download dependencies install into the right interpreter.**
  The installer and runtime resolved Python in opposite orders, so
  `huggingface_hub` could land in a different interpreter than the one ggrun ran
  — a `ModuleNotFoundError` despite a "successful" install. Both now resolve
  `python3 → python → py` and validate the interpreter; the downloader prints an
  actionable message (naming the exact interpreter) instead of a raw traceback.
- **Recommender only suggests models the bundled backend can run.** Frontier
  catalog entries whose architecture no shipped backend can load (e.g. DeepSeek
  V4's `deepseek4`) are no longer recommended — they stay in the catalog for
  users with a custom backend build. Best-overall now picks each model's best
  *practical* quant (blended quality, speed, and fit) rather than the
  highest-quality quant that merely fits, so e.g. a 27B surfaces at a fast
  single-GPU Q5 instead of a RAM-spilling BF16.

## v3.1.0 — 2026-06-20

- **Renamed to `ggrun`** (formerly `llm-server`; pronounced "g-run", from "gguf
  run"). Existing `~/llm-server` app homes auto-migrate to `~/ggrun` on the next
  `setup.sh`, and the old `llm-server` command keeps working via a symlink.
  GitHub redirects a renamed repository's old URLs as long as the old name
  isn't reused.
- **PCIe-bandwidth-weighted MoE tensor-split.** On heterogeneous-PCIe rigs (e.g.
  a card stuck at x1) the split now concentrates layer ownership on the
  fastest-link GPU, so CPU-expert streaming isn't bottlenecked — up to 3.4x
  prefill on MiniMax-M3 with no decode regression. Symmetric rigs fall back to
  the previous free-VRAM-proportional split.
- **Model recommendation ranking.** The download picker ranks by effective
  intelligence (AA index × quantization quality retained) × predicted speed ×
  fit, in three categories (best for your machine / smartest that fits / fastest
  capable), preferring Unsloth dynamic quants; the catalog auto-refreshes.
- **Clear backend/architecture errors.** Launching an ik_llama-only architecture
  (e.g. `minimax-m3`) on a mainline llama.cpp backend now fails fast with the fix
  instead of a cryptic load crash.
- **Launch UX.** An animated startup status replaces the raw backend log
  spam while a model loads; the TUI config screen is grouped into Context /
  Tuning / Run mode / Actions sections.
- **Exact-ledger multi-GPU MoE placement.** Large MoE models now load reliably
  on heterogeneous multi-GPU rigs instead of over-committing the smallest card.
  The launcher emits `--tensor-split` *and* `-ot` from an exact per-GPU VRAM
  ledger — measured CUDA-context + compute-buffer overhead plus GGUF-exact
  non-expert, KV, and expert sizes — fills expert layers in GPU-bandwidth
  order, honors leading dense blocks, and drops GPUs that can't carry their
  share. No percentage headroom; every term is measured or read from the GGUF.
  A `cudaMalloc` out-of-memory during load now triggers an adaptive retry that
  derates the offending GPU and caches the corrected placement.
- **Interactive GUI overhaul.** The whole TUI is navigable with arrow keys and
  Enter (letter hotkeys still work). New Settings screen lists every config
  option with its current value — enums cycle, booleans toggle, no typing —
  and saves to the config file; backend selection is an arrow-select; the
  advanced launch screen is fully navigable. Fixes an unreachable keep-alive
  toggle.
- **Reliable shutdown.** Ctrl+C now exits promptly; the keep-alive recovery
  loop no longer treats a requested shutdown as a crash and restarts the server
  being stopped. The GUI launch path gains a second-Ctrl+C / timeout force-quit.
- **Config is the single source of truth.** The installer no longer exports
  per-setting environment variables (model dir, backend, cache, logs) that
  silently shadowed the config file, so CLI and GUI edits actually take effect.
  Only `LLM_APP_HOME` and `PATH` are exported.
- **One launcher binary.** Installs a single `llm-server` (no duplicate
  `llm-server-go` copy, no `llm-server-gui` wrappers) — `llm-server` with no
  arguments opens the GUI. The `llm-server-bash` v2 migration shim is retained.
- **Dockerfiles** for CPU, CUDA, and Vulkan, plus an Open WebUI compose file (build locally; GHCR publishing is not wired yet).

- **Community tune pool.** When a model has no local AI-Tune cache, the
  launcher now checks a shared pool (one HTTPS GET keyed by
  model+size+GPU-set+backend, mirroring the local cache file naming) and
  applies a community-measured config after sanitization. Only benign
  performance flags survive (batch/threads/flash-attn/spec settings); model
  paths, ports, devices, placement flags, and output-quality flags (KV-cache
  quantization, parallel slots) can never be injected.
  Hits cache for 7 days, misses for 24 h, lookups time out in 3 s — fully
  offline-safe. Disable with `LLM_COMMUNITY_TUNES=off`; point elsewhere with
  `LLM_COMMUNITY_TUNES_URL`. After a successful `--ai-tune`, the launcher
  prints how to contribute the result back.

- **Apple Silicon: Metal now actually engages.** Hardware detection knew only
  nvidia-smi/rocm-smi/vulkaninfo, so Macs reported zero GPUs and launched with
  `-ngl 0` (CPU-only inference despite the Metal bundle). Detection now
  synthesizes a unified-memory GPU (75% of `hw.memsize`, Metal's default
  working-set limit), macOS backends are tagged `metal`, and CUDA/Vulkan
  device-routing flags are no longer emitted for them. Pending validation on
  real Apple hardware.
- **Native Windows** — PowerShell installer (`install.ps1`), Windows process
  and signal handling, CUDA backend via official llama.cpp prebuilts or a local
  build.
- **Benchmarked against llama.cpp `--fit`** — on a 3090 Ti + 4070 + 3060 rig at
  32k context, v3 default placement beat upstream auto-fit on every model;
  driving the same master binary the win held, so it is placement, not just
  backend choice. See `docs/launch-performance.md`.
- **Rewrote the README intro and repo metadata.** Added a benchmark table
  against raw llama.cpp `--fit` and Ollama, a methodology note for it, and
  the release-asset install path.

## v3.0.0 — 2026-06-11

llm-server v3 is a ground-up Go rewrite of the Bash launcher. The Go binary is
now the primary `llm-server` command; the Bash implementation ships as
`llm-server-bash` for migration only.

- **Go launcher** — single static binary with `launch`, `dry-run`, `tune`,
  `download`, `daemon`, `benchmark`, `detect`, `probe`, `config`, `update`, and
  a Bubble Tea terminal UI (`llm-server-gui`).
- **Measured v3 performance** — see the README benchmark table; v3 IK CUDA
  AI-tune reached +50% decode throughput vs raw llama-server defaults on a
  4B dense model, and stable 32k-context launches where raw defaults OOM.
- **AI Tune v2** — deterministic candidate plan plus optional LLM-proposed
  flags, candidate validation against backend help/VRAM headroom, 1% noise
  floor before replacing the baseline, vision-aware cache files, and resumable
  progress saves.
- **Model recommendations** — weekly-refreshed catalog (Artificial Analysis
  intelligence ratings + Hugging Face GGUF quant search) matched against
  detected hardware in the GUI download picker.
- **Speculative decoding policy** — `--spec auto` only enables validated paths
  (MTP, EAGLE-3, compatible draft GGUF); ngram modes stay explicit.
- **Fixes in this cycle**
  - `--gpus` now actually restricts placement and sets
    `CUDA_VISIBLE_DEVICES`/`GGML_VK_VISIBLE_DEVICES` (it was silently ignored).
  - `launch`/`gui` refuse to start when the port is already in use — the health
    check previously hit the existing server and reported a dead child as live.
  - Startup failures are detected immediately instead of polling the health
    endpoint until the full model-size-scaled timeout (up to 15 min for MoE).
  - Crash classification reads this launcher's own log (not the newest file in
    /tmp) and matches OOM on word boundaries (a model named "Bloom" no longer
    classifies as out-of-memory).
  - `--ai-tune` reuses a completed tune cache and says so; `--retune` forces a
    fresh run (previously accepted but ignored).
  - `firstPositional` knows all value-taking flags (`--parallel 2 <repo>
    --download` no longer tries to download "2").
  - `--update` reports git pull failures instead of claiming success.
  - Version string is single-sourced in `pkg/update` and stamped by release
    builds via `-ldflags -X`.
