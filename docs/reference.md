# Flag and environment reference

Generated from the code by `go test ./cmd/ggrun -run TestReferenceIsCurrent -args -update-reference`;
do not edit by hand. See [usage.md](usage.md) for what the options do.

## Launch flags

`--flag value` and `--flag=value` mean the same. A switch takes `=true`/`=false`.
Flags ggrun does not know are passed to the backend.

| Flag | Takes a value |
|---|---|
| `--ai-tune` | no (switch) |
| `--allow-live-memory-probe` | no (switch) |
| `--amd-fan-service` | yes |
| `--amd-junction-margin` | yes |
| `--amd-junction-stop` | yes |
| `--amd-llama-server` | yes |
| `--amd-mem-stop` | yes |
| `--amd-power-cap` | yes |
| `--backend` | yes |
| `--batch-size` | yes |
| `--benchmark` | no (switch) |
| `--cache-ram` | yes |
| `--cache-reuse` | yes |
| `--cache-type-k` | yes |
| `--cache-type-v` | yes |
| `--calibrate` | yes |
| `--calibrate-time` | yes |
| `--cgroup-headroom` | yes |
| `--chat-template` | yes |
| `--checkpoint-min-step` | yes |
| `--claude-code` | no (switch) |
| `--claude-max-active` | yes |
| `--claude-penalties` | yes |
| `--claude-profile` | yes |
| `--claude-resume` | yes |
| `--claude-resume-force` | no (switch) |
| `--claude-reviewer` | yes |
| `--context-shift` | no (switch) |
| `--cpu` | no (switch) |
| `--cpu-moe` | no (switch) |
| `--cpu-range` | yes |
| `--ctx` | yes |
| `--ctx-checkpoints` | yes |
| `--ctx-checkpoints-interval` | yes |
| `--ctx-size` | yes |
| `--device` | yes |
| `--device-draft` | yes |
| `--download` | no (switch) |
| `--dry-run` | no (switch) |
| `--emit-server-argv-json` | no (switch) |
| `--first-start-test` | no (switch) |
| `--first-start-test-time` | yes |
| `--flash-attn` | yes |
| `--force-spec-moe` | no (switch) |
| `--gateway-host` | yes |
| `--gateway-port` | yes |
| `--gateway-token-file` | yes |
| `--gateway-url` | yes |
| `--gpu-layers` | yes |
| `--gpu-layers-draft` | yes |
| `--gpus` | yes |
| `--headless` | no (switch) |
| `--health-timeout` | yes |
| `--host` | yes |
| `--install-claude` | no (switch) |
| `--inventory` | yes |
| `--keep-alive` | no (switch) |
| `--kv` | yes |
| `--kv-offload` | no (switch) |
| `--kv-placement` | yes |
| `--kv-quality` | yes |
| `--lazy-mode` | yes |
| `--load-mode` | yes |
| `--log-verbosity` | yes |
| `--main-gpu` | yes |
| `--mlock` | no (switch) |
| `--mmap` | no (switch) |
| `--mmproj` | yes |
| `--model` | yes |
| `--model-draft` | yes |
| `--n-cpu-moe` | yes |
| `--n-gpu-layers` | yes |
| `--n-gpu-layers-draft` | yes |
| `--ngram-stage-dir` | yes |
| `--ngram-staging` | yes |
| `--no-cached-config` | no (switch) |
| `--no-claude-search` | no (switch) |
| `--no-context-shift` | no (switch) |
| `--no-first-start-test` | no (switch) |
| `--no-kv-offload` | no (switch) |
| `--no-mmap` | no (switch) |
| `--no-op-offload` | no (switch) |
| `--no-port-auto` | no (switch) |
| `--no-support-online` | no (switch) |
| `--no-swa-full` | no (switch) |
| `--op-offload` | no (switch) |
| `--override-tensor` | yes |
| `--parallel` | yes |
| `--planner` | yes |
| `--planner-layout` | yes |
| `--port` | yes |
| `--port-auto` | no (switch) |
| `--ram-budget` | yes |
| `--ram-headroom` | yes |
| `--ram-limit-percent` | yes |
| `--reserved-gpus` | yes |
| `--restarts-per-hour` | yes |
| `--retune` | no (switch) |
| `--rounds` | yes |
| `--search-backend` | yes |
| `--search-searxng-url` | yes |
| `--serve-hang-timeout` | yes |
| `--server-bin` | yes |
| `--show-configs` | no (switch) |
| `--spec` | yes |
| `--spec-draft-device` | yes |
| `--spec-draft-model` | yes |
| `--spec-draft-n-max` | yes |
| `--spec-draft-ngl` | yes |
| `--split-mode` | yes |
| `--support-expert` | yes |
| `--support-model` | yes |
| `--support-online` | no (switch) |
| `--swa-full` | no (switch) |
| `--tensor-split` | yes |
| `--threads` | yes |
| `--threads-batch` | yes |
| `--tune-cache` | yes |
| `--ubatch-size` | yes |
| `--verbosity` | yes |
| `--vision` | no (switch) |
| `--vram-headroom` | yes |
| `--worker-benchmark` | no (switch) |
| `--yes` | no (switch) |
| `-Cr` | yes |
| `-b` | yes |
| `-c` | yes |
| `-cmoe` | no (switch) |
| `-cms` | yes |
| `-cpu` | no (switch) |
| `-cram` | yes |
| `-ctk` | yes |
| `-ctv` | yes |
| `-ctx` | yes |
| `-ctxcp` | yes |
| `-dev` | yes |
| `-devd` | yes |
| `-fa` | yes |
| `-gpus` | yes |
| `-kv` | yes |
| `-kv-quality` | yes |
| `-kvo` | no (switch) |
| `-lm` | yes |
| `-lv` | yes |
| `-lzm` | yes |
| `-m` | yes |
| `-md` | yes |
| `-mg` | yes |
| `-ncmoe` | yes |
| `-ngl` | yes |
| `-ngld` | yes |
| `-nkvo` | no (switch) |
| `-ot` | yes |
| `-port` | yes |
| `-sm` | yes |
| `-t` | yes |
| `-tb` | yes |
| `-ts` | yes |
| `-ub` | yes |
| `-vision` | no (switch) |
| `-y` | no (switch) |

## Configuration variables

Each sets a config key; the `GGRUN_` spelling wins over the `LLM_` one when both are set.

| Variable | Alias |
|---|---|
| `LLM_RESERVED_GPUS` | `GGRUN_RESERVED_GPUS` |
| `LLM_CPU_ONLY` | `GGRUN_CPU_ONLY` |
| `LLM_PLANNER` | `GGRUN_PLANNER` |
| `LLM_PLANNER_LAYOUT` | `GGRUN_PLANNER_LAYOUT` |
| `LLM_OP_OFFLOAD` | `GGRUN_OP_OFFLOAD` |
| `LLM_CPU_RANGE` | `GGRUN_CPU_RANGE` |
| `LLM_CTX_SIZE` | `GGRUN_CTX_SIZE` |
| `LLM_KV_PLACEMENT` | `GGRUN_KV_PLACEMENT` |
| `LLM_KV_QUALITY` | `GGRUN_KV_QUALITY` |
| `LLM_SWA_FULL` | `GGRUN_SWA_FULL` |
| `LLM_PARALLEL` | `GGRUN_PARALLEL` |
| `LLM_FLASH_ATTN` | `GGRUN_FLASH_ATTN` |
| `LLM_CONTEXT_SHIFT` | `GGRUN_CONTEXT_SHIFT` |
| `LLM_BATCH_SIZE` | `GGRUN_BATCH_SIZE` |
| `LLM_UBATCH_SIZE` | `GGRUN_UBATCH_SIZE` |
| `LLM_THREADS` | `GGRUN_THREADS` |
| `LLM_THREADS_BATCH` | `GGRUN_THREADS_BATCH` |
| `LLM_SPEC` | `GGRUN_SPEC` |
| `LLM_SPEC_DRAFT_N_MAX` | `GGRUN_SPEC_DRAFT_N_MAX` |
| `LLM_SPEC_DRAFT_NGL` | `GGRUN_SPEC_DRAFT_NGL` |
| `LLM_FORCE_SPEC_MOE` | `GGRUN_FORCE_SPEC_MOE` |
| `LLM_VISION` | `GGRUN_VISION` |
| `LLM_MMAP` | `GGRUN_MMAP` |
| `LLM_MLOCK` | `GGRUN_MLOCK` |
| `LLM_LAZY_MODE` | `GGRUN_LAZY_MODE` |
| `LLM_NGRAM_STAGING` | `GGRUN_NGRAM_STAGING` |
| `LLM_NGRAM_STAGE_DIR` | `GGRUN_NGRAM_STAGE_DIR` |
| `LLM_CACHE_RAM` | `GGRUN_CACHE_RAM` |
| `LLM_CTX_CHECKPOINTS` | `GGRUN_CTX_CHECKPOINTS` |
| `LLM_CHECKPOINT_MIN_STEP` | `GGRUN_CHECKPOINT_MIN_STEP` |
| `LLM_CACHE_REUSE` | `GGRUN_CACHE_REUSE` |
| `LLM_RAM_BUDGET` | `GGRUN_RAM_BUDGET` |
| `LLM_RAM_LIMIT_PERCENT` | `GGRUN_RAM_LIMIT_PERCENT` |
| `LLM_RAM_HEADROOM` | `GGRUN_RAM_HEADROOM` |
| `LLM_VRAM_HEADROOM` | `GGRUN_VRAM_HEADROOM` |
| `LLM_CGROUP_HEADROOM_MB` | `GGRUN_CGROUP_HEADROOM_MB` |
| `LLM_ALLOW_LIVE_MEMORY_PROBE` | `GGRUN_ALLOW_LIVE_MEMORY_PROBE` |
| `LLM_AMD_JUNCTION_STOP_C` | `GGRUN_AMD_JUNCTION_STOP_C` |
| `LLM_AMD_JUNCTION_CRIT_MARGIN_C` | `GGRUN_AMD_JUNCTION_CRIT_MARGIN_C` |
| `LLM_AMD_MEM_STOP_C` | `GGRUN_AMD_MEM_STOP_C` |
| `LLM_AMD_POWER_CAP_W` | `GGRUN_AMD_POWER_CAP_W` |
| `LLM_AMD_FAN_SERVICE` | `GGRUN_AMD_FAN_SERVICE` |
| `LLM_ASSUME_YES` | `GGRUN_ASSUME_YES` |
| `LLM_FIRST_START_TEST` | `GGRUN_FIRST_START_TEST` |
| `LLM_FIRST_START_TEST_TIME` | `GGRUN_FIRST_START_TEST_TIME` |
| `LLM_CALIBRATE` | `GGRUN_CALIBRATE` |
| `LLM_CALIBRATE_TIME` | `GGRUN_CALIBRATE_TIME` |
| `LLM_NO_CACHED_CONFIG` | `GGRUN_NO_CACHED_CONFIG` |
| `LLM_RESTARTS_PER_HOUR` | `GGRUN_RESTARTS_PER_HOUR` |
| `LLM_SERVE_HANG_TIMEOUT` | `GGRUN_SERVE_HANG_TIMEOUT` |
| `LLM_HEALTH_TIMEOUT` | `GGRUN_HEALTH_TIMEOUT` |
| `LLM_PORT` | `GGRUN_PORT` |
| `LLM_PORT_AUTO` | `GGRUN_PORT_AUTO` |
| `LLM_HOST` | `GGRUN_HOST` |
| `LLM_BACKEND` | `GGRUN_BACKEND` |
| `LLAMA_SERVER` | `GGRUN_LLAMA_SERVER` |
| `LLM_AMD_LLAMA_SERVER` | `GGRUN_AMD_LLAMA_SERVER` |
| `LLM_VERBOSITY` | `GGRUN_VERBOSITY` |
| `LLM_CLAUDE_REVIEWER` | `GGRUN_CLAUDE_REVIEWER` |
| `LLM_CLAUDE_PROFILE` | `GGRUN_CLAUDE_PROFILE` |
| `LLM_CLAUDE_MAX_ACTIVE` | `GGRUN_CLAUDE_MAX_ACTIVE` |
| `LLM_CLAUDE_PENALTIES` | `GGRUN_CLAUDE_PENALTIES` |
| `LLM_SUPPORT_EXPERT` | `GGRUN_SUPPORT_EXPERT` |
| `LLM_SUPPORT_ONLINE` | `GGRUN_SUPPORT_ONLINE` |
| `LLM_SUPPORT_MODEL` | `GGRUN_SUPPORT_MODEL` |
| `LLM_SEARCH_BACKEND` | `GGRUN_SEARCH_BACKEND` |
| `LLM_SEARCH_SEARXNG_URL` | `GGRUN_SEARCH_SEARXNG_URL` |
| `LLM_MODEL_DIR` | `GGRUN_MODEL_DIR` |
| `LLM_CACHE_DIR` | `GGRUN_CACHE_DIR` |
| `LLM_LOG_DIR` | `GGRUN_LOG_DIR` |
| `LLM_APP_HOME` | `GGRUN_APP_HOME` |
| `LLM_MAX_RESTARTS` | `GGRUN_MAX_RESTARTS` |
| `LLM_KEEP_ALIVE` | `GGRUN_KEEP_ALIVE` |
| `LLM_TUNE_ROUNDS` | `GGRUN_TUNE_ROUNDS` |

`RESERVED_GPUS` and `AMD_LLAMA_SERVER` set the [cards and backend of a launch without `--gpus`](usage.md#amd-cards-experimental). The other `AMD_` keys belong to the [temperature stop](usage.md#amd-cards-experimental).

## Environment variables read by the Go code

- `CLAUDE_CONFIG_DIR`
- `COLUMNS`
- `CUDACXX`
- `EDITOR`
- `FREETOKEN_BIN`
- `GGML_OP_OFFLOAD_MIN_BATCH`
- `GGRUN_ADVISOR_CONSENT`
- `GGRUN_ALLOW_LIVE_MEMORY_PROBE`
- `GGRUN_AMD_COMPUTE_PROFILE`
- `GGRUN_AMD_FAN_SERVICE`
- `GGRUN_AMD_JUNCTION_CRIT_MARGIN_C`
- `GGRUN_AMD_JUNCTION_STOP_C`
- `GGRUN_AMD_LLAMA_SERVER`
- `GGRUN_AMD_MEM_STOP_C`
- `GGRUN_AMD_POWER_CAP_W`
- `GGRUN_APP_HOME`
- `GGRUN_ASSUME_YES`
- `GGRUN_BACKEND`
- `GGRUN_BACKEND_FORMAT_RETRY`
- `GGRUN_BACKEND_VERIFY_MODEL`
- `GGRUN_BATCH_SIZE`
- `GGRUN_CACHE_DIR`
- `GGRUN_CACHE_RAM`
- `GGRUN_CACHE_REUSE`
- `GGRUN_CALIBRATE`
- `GGRUN_CALIBRATE_TIME`
- `GGRUN_CGROUP_HEADROOM_MB`
- `GGRUN_CHECKPOINT_MIN_STEP`
- `GGRUN_CLAUDE_AUTO_REVIEWER`
- `GGRUN_CLAUDE_AUTO_SELF_REVIEW`
- `GGRUN_CLAUDE_MAX_ACTIVE`
- `GGRUN_CLAUDE_PENALTIES`
- `GGRUN_CLAUDE_PERMISSION_MODE`
- `GGRUN_CLAUDE_PROFILE`
- `GGRUN_CLAUDE_PROGRESS`
- `GGRUN_CLAUDE_REVIEWER`
- `GGRUN_CLAUDE_REVIEWER_BIN`
- `GGRUN_CLAUDE_REVIEWER_MODEL`
- `GGRUN_CLAUDE_SEARCH`
- `GGRUN_CONTEXT_FALLBACK`
- `GGRUN_CONTEXT_SHIFT`
- `GGRUN_CPU_ONLY`
- `GGRUN_CPU_RANGE`
- `GGRUN_CTX_CHECKPOINTS`
- `GGRUN_CTX_SIZE`
- `GGRUN_DOWNLOADER`
- `GGRUN_EXPERIMENTAL_AMD`
- `GGRUN_FIRST_START_TEST`
- `GGRUN_FIRST_START_TEST_TIME`
- `GGRUN_FLASH_ATTN`
- `GGRUN_FORCE_SPEC_MOE`
- `GGRUN_HEALTH_TIMEOUT`
- `GGRUN_HOST`
- `GGRUN_INSTALL_CLAUDE`
- `GGRUN_KEEP_ALIVE`
- `GGRUN_KV_PLACEMENT`
- `GGRUN_KV_QUALITY`
- `GGRUN_LAZY_MODE`
- `GGRUN_LEARNED_REPLAN`
- `GGRUN_LLAMA_SERVER`
- `GGRUN_LOG_DIR`
- `GGRUN_MAX_RESTARTS`
- `GGRUN_MEMGUARD_LIBRARY`
- `GGRUN_MLOCK`
- `GGRUN_MMAP`
- `GGRUN_MODEL_DIR`
- `GGRUN_NGRAM_STAGE_DIR`
- `GGRUN_NGRAM_STAGING`
- `GGRUN_NO_CACHED_CONFIG`
- `GGRUN_NO_WHATS_NEW`
- `GGRUN_OP_OFFLOAD`
- `GGRUN_PARALLEL`
- `GGRUN_PLANNER`
- `GGRUN_PLANNER_LAYOUT`
- `GGRUN_PORT`
- `GGRUN_PORT_AUTO`
- `GGRUN_QUEUE_WAIT_SECONDS`
- `GGRUN_RAM_BUDGET`
- `GGRUN_RAM_HEADROOM`
- `GGRUN_RAM_LIMIT_PERCENT`
- `GGRUN_RESERVED_GPUS`
- `GGRUN_RESTARTS_PER_HOUR`
- `GGRUN_SCOPE_MODE`
- `GGRUN_SEARCH_BACKEND`
- `GGRUN_SEARCH_SEARXNG_URL`
- `GGRUN_SERVE_HANG_TIMEOUT`
- `GGRUN_SPEC`
- `GGRUN_SPEC_DRAFT_NGL`
- `GGRUN_SPEC_DRAFT_N_MAX`
- `GGRUN_SUPPORT_EXPERT`
- `GGRUN_SUPPORT_MODEL`
- `GGRUN_SUPPORT_ONLINE`
- `GGRUN_SWA_FULL`
- `GGRUN_THREADS`
- `GGRUN_THREADS_BATCH`
- `GGRUN_TRACE_PLACEMENT`
- `GGRUN_TUNE_ROUNDS`
- `GGRUN_UBATCH_SIZE`
- `GGRUN_VERBOSITY`
- `GGRUN_VERIFY_OOM_REPLAN`
- `GGRUN_VISION`
- `GGRUN_VRAM_HEADROOM`
- `HOME`
- `LD_PRELOAD`
- `LLAMA_API_KEY`
- `LLAMA_ARG_LOG_VERBOSITY`
- `LLAMA_SERVER`
- `LLM_ALLOW_LIVE_MEMORY_PROBE`
- `LLM_AMD_FAN_SERVICE`
- `LLM_AMD_JUNCTION_CRIT_MARGIN_C`
- `LLM_AMD_JUNCTION_STOP_C`
- `LLM_AMD_LLAMA_SERVER`
- `LLM_AMD_MEM_STOP_C`
- `LLM_AMD_POWER_CAP_W`
- `LLM_APP_HOME`
- `LLM_ASSUME_YES`
- `LLM_BACKEND`
- `LLM_BANDWIDTH_PROFILE`
- `LLM_BATCH_SIZE`
- `LLM_CACHE_DIR`
- `LLM_CACHE_RAM`
- `LLM_CACHE_REUSE`
- `LLM_CALIBRATE`
- `LLM_CALIBRATE_TIME`
- `LLM_CGROUP_HEADROOM_MB`
- `LLM_CHECKPOINT_MIN_STEP`
- `LLM_CLAUDE_MAX_ACTIVE`
- `LLM_CLAUDE_PENALTIES`
- `LLM_CLAUDE_PROFILE`
- `LLM_CLAUDE_REVIEWER`
- `LLM_CONFIG`
- `LLM_CONTEXT_SHIFT`
- `LLM_CPU_ONLY`
- `LLM_CPU_RANGE`
- `LLM_CTX_CHECKPOINTS`
- `LLM_CTX_SIZE`
- `LLM_FIRST_START_TEST`
- `LLM_FIRST_START_TEST_TIME`
- `LLM_FLASH_ATTN`
- `LLM_FORCE_SPEC_MOE`
- `LLM_HEALTH_TIMEOUT`
- `LLM_HOST`
- `LLM_INSTALL_GO_ROOT`
- `LLM_KEEP_ALIVE`
- `LLM_KV_PLACEMENT`
- `LLM_KV_QUALITY`
- `LLM_LAZY_MODE`
- `LLM_LOG_DIR`
- `LLM_MAX_RESTARTS`
- `LLM_MLOCK`
- `LLM_MMAP`
- `LLM_MODEL_DIR`
- `LLM_NGRAM_STAGE_DIR`
- `LLM_NGRAM_STAGING`
- `LLM_NO_CACHED_CONFIG`
- `LLM_OP_OFFLOAD`
- `LLM_PARALLEL`
- `LLM_PLANNER`
- `LLM_PLANNER_LAYOUT`
- `LLM_PORT`
- `LLM_PORT_AUTO`
- `LLM_RAM_BUDGET`
- `LLM_RAM_HEADROOM`
- `LLM_RAM_LIMIT_PERCENT`
- `LLM_RESERVED_GPUS`
- `LLM_RESTARTS_PER_HOUR`
- `LLM_SCRIPT_DIR`
- `LLM_SEARCH_BACKEND`
- `LLM_SEARCH_SEARXNG_URL`
- `LLM_SERVER_HOME`
- `LLM_SERVER_LIB_HUB`
- `LLM_SERVER_NO_UPDATE_CHECK`
- `LLM_SERVER_REPO`
- `LLM_SERVER_SKIP_DRAFT_DOWNLOAD`
- `LLM_SERVER_SKIP_MMPROJ_CHECK`
- `LLM_SERVER_UPDATE_CHECKED`
- `LLM_SERVER_VERSION`
- `LLM_SERVE_HANG_TIMEOUT`
- `LLM_SPEC`
- `LLM_SPEC_DRAFT_NGL`
- `LLM_SPEC_DRAFT_N_MAX`
- `LLM_SUPPORT_EXPERT`
- `LLM_SUPPORT_MODEL`
- `LLM_SUPPORT_ONLINE`
- `LLM_SWA_FULL`
- `LLM_THREADS`
- `LLM_THREADS_BATCH`
- `LLM_TUNE_ROUNDS`
- `LLM_UBATCH_SIZE`
- `LLM_VERBOSITY`
- `LLM_VISION`
- `LLM_VRAM_HEADROOM`
- `MSYSTEM`
- `PATH`
- `USERPROFILE`
- `VISUAL`
