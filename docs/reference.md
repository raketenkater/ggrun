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
| `--ctx-min` | yes |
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
| `--swa-checkpoints` | yes |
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
| `-mm` | yes |
| `-ncmoe` | yes |
| `-ngl` | yes |
| `-ngld` | yes |
| `-nkvo` | no (switch) |
| `-np` | yes |
| `-ot` | yes |
| `-port` | yes |
| `-sm` | yes |
| `-t` | yes |
| `-tb` | yes |
| `-ts` | yes |
| `-ub` | yes |
| `-vision` | no (switch) |
| `-y` | no (switch) |

## Options

What ggrun decides unless you set it: with the flag for one launch, with the key in the config file
(`ggrun config set KEY VALUE`) for every launch, or in the TUI. `auto` gives a value back to ggrun.

### Cards and layout

| Flag | Config key | Automatic | What it does |
|---|---|---|---|
| `--gpus` | none | all free cards | cards to use: 0,1 or amd:&lt;n>, pci:&lt;address> |
| `--reserved-gpus` | `RESERVED_GPUS` | none | cards a launch without --gpus never uses: GPU UUIDs and pci:&lt;address> |
| `--cpu` | `CPU_ONLY` | off when a GPU is found | use no GPU |
| `--planner` | `PLANNER` | subset for MoE models on AMD cards | subset picks as few cards as hold the model, general spreads it over all |
| `--planner-layout` | `PLANNER_LAYOUT` | the fastest saved layout, else the fewest cards that fit | split mode and card count of the subset planner, e.g. layer:4 |
| `--tensor-split` | none | by the free memory of the cards | share of the layers per card, e.g. 3,1 |
| `--split-mode` | none | whole layers | how the model is divided between cards |
| `--override-tensor` | none | MoE experts where they fit | &lt;tensor pattern>=&lt;device>, comma separated |
| `--gpu-layers` | none | all, or what the backend fits | number of layers kept in GPU memory |
| `--main-gpu` | none | chosen by the planner | card for the parts that are not divided |
| `--device` | none | the planned cards | device names as the server lists them |
| `--n-cpu-moe` | none | what does not fit the cards | keep the experts of the first N layers in RAM |
| `--cpu-moe` | none | off | keep the experts of every layer in RAM |
| `--op-offload` | `OP_OFFLOAD` | as the backend does by default | copy work on weights in RAM to a GPU |
| `--cpu-range` | `CPU_RANGE` | the physical cores | CPU numbers the server may use, e.g. 0-15 |

### Context and cache

| Flag | Config key | Automatic | What it does |
|---|---|---|---|
| `--ctx-size` | `CTX_SIZE` | the largest the GPUs hold, --ctx-min at least where possible | fit, max or a number of tokens |
| `--ctx-min` | `CTX_MIN` | 204800, or the model's own limit | tokens an automatic context gives each agent at least, if this computer holds them |
| `--kv-placement` | `KV_PLACEMENT` | the GPUs as long as they hold it, else RAM | where the context cache lives |
| `--kv-quality` | `KV_QUALITY` | q8_0 for most models, smaller when the context needs it | high, mid, low or an exact llama.cpp type such as q5_1 |
| `--swa-full` | `SWA_FULL` | off | keep the whole sliding-window cache for more prompt-cache hits |
| `--parallel` | `PARALLEL` | 1, up to 4 for Claude Code | requests served at the same time |
| `--flash-attn` | `FLASH_ATTN` | on, unless the cache is in RAM | faster attention with less memory; off needs an uncompressed cache |
| `--context-shift` | `CONTEXT_SHIFT` | off where the backend allows it | drop the oldest part of a full context instead of an error |
| `--kv-offload` | none | follows KV placement | the server's own switch for the cache on the GPU |

### Batch and threads

| Flag | Config key | Automatic | What it does |
|---|---|---|---|
| `--batch-size` | `BATCH_SIZE` | 2048 to 8192, by what fits one card | prompt tokens handed over at once |
| `--ubatch-size` | `UBATCH_SIZE` | 512 to 2048, by what fits the cards | prompt tokens computed in one step; more read faster and need more memory |
| `--threads` | `THREADS` | the physical cores | threads for writing and reading |
| `--threads-batch` | `THREADS_BATCH` | same as CPU threads | threads for reading the prompt |

### Draft and vision

| Flag | Config key | Automatic | What it does |
|---|---|---|---|
| `--spec` | `SPEC` | off | guess several tokens ahead and check them in one step |
| `--model-draft` | none | found beside the model or downloaded | GGUF file of the draft model |
| `--spec-draft-n-max` | `SPEC_DRAFT_N_MAX` | by draft model | tokens guessed at most in one step |
| `--spec-draft-ngl` | `SPEC_DRAFT_NGL` | all | layers of the draft model kept in GPU memory |
| `--device-draft` | none | chosen by the planner | device of the draft model, as the server lists it |
| `--force-spec-moe` | `FORCE_SPEC_MOE` | off | allow guessing by n-gram, draft model and EAGLE-3 for a MoE model |
| `--vision` | `VISION` | off | load the image projector |
| `--mmproj` | none | found beside the model or downloaded | GGUF file of the image projector |

### Loading

| Flag | Config key | Automatic | What it does |
|---|---|---|---|
| `--mmap` | `MMAP` | off while the RAM part fits | read weights from disk when they are needed |
| `--mlock` | `MLOCK` | off | never let the system move the weights out of RAM |
| `--lazy-mode` | `LAZY_MODE` | what leaves more context | read a lookup table (n-gram, Engram) from disk row by row |
| `--ngram-staging` | `NGRAM_STAGING` | off | copy a lookup table to a faster disk first: when it is slow (auto) or always |
| `--ngram-stage-dir` | `NGRAM_STAGE_DIR` | ngram-stage in the cache folder | folder on the faster disk |

### Prompt cache

| Flag | Config key | Automatic | What it does |
|---|---|---|---|
| `--cache-ram` | `CACHE_RAM` | by the free RAM | MiB of RAM for prompts the server has already read, 0 for none; the checkpoints stay as planned |
| `--ctx-checkpoints` | `CTX_CHECKPOINTS` | 0 to 16, by the free memory | saved states per slot a later turn can continue from |
| `--checkpoint-min-step` | `CHECKPOINT_MIN_STEP` | by the model's window | tokens between two checkpoints at least |
| `--cache-reuse` | `CACHE_REUSE` | off, 256 for Claude Code | smallest piece of an old prompt worth moving, in tokens |

### Memory limits

| Flag | Config key | Automatic | What it does |
|---|---|---|---|
| `--ram-budget` | `RAM_BUDGET` | the free RAM | RAM ggrun may plan with |
| `--ram-limit-percent` | `RAM_LIMIT_PERCENT` | 95 | share of the whole RAM that may be in use |
| `--ram-headroom` | `RAM_HEADROOM` | 0 | RAM to leave free, e.g. 8G |
| `--vram-headroom` | `VRAM_HEADROOM` | 0 | GPU memory to leave free, e.g. 2G |
| `--cgroup-headroom` | `CGROUP_HEADROOM_MB` | 4096 | MiB above the measured use before the system ends the server; 0 keeps the planned limit |
| `--allow-live-memory-probe` | `ALLOW_LIVE_MEMORY_PROBE` | ask | allow a full test load where the backend cannot tell its memory use |

### Temperature and power (AMD)

| Flag | Config key | Automatic | What it does |
|---|---|---|---|
| `--amd-junction-stop` | `AMD_JUNCTION_STOP_C` | 10 C below the card's critical value | stop the server at this junction temperature in C, never above the card's critical value |
| `--amd-junction-margin` | `AMD_JUNCTION_CRIT_MARGIN_C` | 10, without a junction stop | stop this many C below the card's critical junction temperature; 0 stops at it |
| `--amd-mem-stop` | `AMD_MEM_STOP_C` | the card's critical value | stop the server at this memory temperature in C, never above the card's critical value |
| `--amd-power-cap` | `AMD_POWER_CAP_W` | no check | refuse a card whose power cap in W is higher |
| `--amd-fan-service` | `AMD_FAN_SERVICE` | no check | systemd unit that must run before a launch |

### Checks and restarts

| Flag | Config key | Automatic | What it does |
|---|---|---|---|
| `--yes` | `ASSUME_YES` | ask | install backends, even from an open pull request, and delete in models rm without asking |
| `--first-start-test` | `FIRST_START_TEST` | once per server command | send a few test requests before the server counts as checked; after a speed search always |
| `--first-start-test-time` | `FIRST_START_TEST_TIME` | 300 | seconds its long prompt may take; a slow server gets a shorter one |
| `--calibrate` | `CALIBRATE` | a short search where it can pay off | try other batch sizes and layouts after the first start; on searches wider |
| `--calibrate-time` | `CALIBRATE_TIME` | 20, 60 with Speed search on | minutes the speed search may take; more than last time repeats one that ran out of time |
| `--no-cached-config` | `NO_CACHED_CONFIG` | off | plan afresh instead of using saved plans and measurements |
| `--restarts-per-hour` | `RESTARTS_PER_HOUR` | 3 | how often a crashed or hanging server is started again; 0 never |
| `--serve-hang-timeout` | `SERVE_HANG_TIMEOUT` | 10 minutes or more, by batch | seconds without progress before a restart; 0 never restarts |
| `--health-timeout` | `HEALTH_TIMEOUT` | stops only a load without progress | seconds one start may take in total |

### Server and engine

| Flag | Config key | Automatic | What it does |
|---|---|---|---|
| `--port` | `PORT` | 8081 | port the server listens on |
| `--port-auto` | `PORT_AUTO` | on | use the next free port when another server holds the configured one |
| `--host` | `HOST` | 127.0.0.1 | address the server listens on |
| `--backend` | `BACKEND` | by model and card | auto, llama, ik_llama or the tag of an added backend |
| `--server-bin` | `LLAMA_SERVER` | the installed backend | path of the llama-server to use |
| `--amd-llama-server` | `AMD_LLAMA_SERVER` | none | llama-server for the AMD cards that RESERVED_GPUS leaves |
| `--verbosity` | `VERBOSITY` | 4, which ggrun reads its measurements from | how much the server writes to its log |
| `--chat-template` | none | a corrected one for models that need it | name of a corrected template, or a template the server knows |

### Claude Code and helpers

| Flag | Config key | Automatic | What it does |
|---|---|---|---|
| `--claude-reviewer` | `CLAUDE_REVIEWER` | a small local model | model that checks Claude Code's actions |
| `--claude-profile` | `CLAUDE_PROFILE` | agent-parallel | one agent in front, or several at once |
| `--claude-max-active` | `CLAUDE_MAX_ACTIVE` | by the measured speed | Claude Code requests the main model works on at once; 0 is no limit |
| `--claude-penalties` | `CLAUDE_PENALTIES` | off | repetition penalties in Claude Code mode |
| `--support-expert` | `SUPPORT_EXPERT` | only when it is installed | small local model that helps after a failed start |
| `--support-online` | `SUPPORT_ONLINE` | off | let that helper read the official llama.cpp pages |
| `--support-model` | `SUPPORT_MODEL` | the installed one | GGUF file of the support helper |
| `--search-backend` | `SEARCH_BACKEND` | SearXNG, then DuckDuckGo, then free APIs | web search of Claude Code mode |
| `--search-searxng-url` | `SEARCH_SEARXNG_URL` | its usual local address | address of your SearXNG |

Without a config key:

- `--gpus`: RESERVED_GPUS is its saved form
- `--tensor-split`, `--split-mode`, `--override-tensor`, `--gpu-layers`, `--main-gpu`, `--device`, `--n-cpu-moe`, `--cpu-moe`, `--kv-offload`: a saved value would hit every model and keep the card planner from every MoE model on AMD cards
- `--model-draft`, `--device-draft`, `--mmproj`, `--chat-template`: it fits one model; a saved value would hit every one

Not offered, or not everywhere:

- Another type for V than for K: the planner sizes K and V as one pair and refuses a mixed one
- Cache type a model needs: a measured fact: some models compute wrong with other types; the launch says when it changes the type
- Load mode: the same choice as --mmap and --mlock in the server's spelling
- Swap for the server: a safety limit: a swapping server slows down the whole machine
- Overhead per card: stands in for a measurement until the first launch makes it; --vram-headroom adds to it
- Win rule of the speed search: saved results were ranked with it; another rule makes them incomparable
- Waits between restarts: a safety limit: the cards need that time to release memory and cool down
- Model directory: a folder of the installation, no part of a launch
- Cache folder: a folder of the installation, no part of a launch
- Log folder: a folder of the installation, no part of a launch
- Program folder: a folder of the installation, no part of a launch
- Restarts (old key): nothing reads it; it is only kept so that old files load
- Keep the model loaded: nothing reads it; it is only kept so that old files load
- Rounds of AI Tune: nothing reads it; it is only kept so that old files load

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
| `LLM_CTX_MIN` | `GGRUN_CTX_MIN` |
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
- `GGRUN_CTX_MIN`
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
- `LLM_CTX_MIN`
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
