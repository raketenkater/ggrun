# Usage

All options with their flags, config keys and automatic values, and every environment variable,
are in [reference.md](reference.md), generated from the code. Every `LLM_` configuration
variable also has a `GGRUN_` spelling (`GGRUN_PORT` for `LLM_PORT`), which wins when both are
set.

A port from the config (default 8081) that another server holds is left for the next free
one, at most 20 further, and the launch says so. A server that keeps answering `/health`
is left at once; otherwise the launch first waits for it to exit. A port given with `--port` is refused
instead, and `LLM_PORT_AUTO=false` does the same for the configured port.

With no command, `ggrun` opens the interactive TUI. Otherwise it takes a model
(local path or Hugging Face repo) plus flags.

The TUI starts without a network prompt, detects each GGUF architecture from
metadata, and uses the same placement planner as the CLI. Use `/` to search a
large model directory and `u` when you explicitly want to update ggrun and its
backends.

ggrun chooses every value itself unless you set it. A flag wins over the config file, the
config file over the automatic value, and `auto` gives a value back to ggrun
(`--flash-attn auto` and `--gpu-layers auto` leave it to the server, which knows the word):

```bash
ggrun model.gguf --ubatch-size 1024     # for this launch
ggrun model.gguf --ubatch-size auto     # for this launch, whatever the config file says
ggrun config set UBATCH_SIZE 1024       # for every launch; auto takes it back
ggrun                                   # the same file from the TUI: s (Settings), then a (Advanced)
```

`ggrun config set` alone lists the keys. It and the TUI change only the line of that key in the
config file; `ggrun config edit` opens the file.

A switch such as `--vision` takes no second word: `--vision=off` or `--vision=auto` sets it to
that value. A set option gives a launch its own saved plan and measurements, so the first start
after a change plans and may measure again.

A `llama-server` flag that ggrun does not plan with, such as `--tensor-split 3,1`, still
reaches the server; the launch names it in one line. It takes the place of ggrun's own flag.
`-ot` rules come before ggrun's, which place the tensors yours leave open; `--n-cpu-moe` and
`--cpu-moe` replace ggrun's rules.

What fits one model only, such as a layer split or the file of a draft model, has no config key,
because a saved value would hit every model. In the TUI it is behind `o` (More options) on the
page of the model, for the next launch.

A saved option of the server, such as `CACHE_REUSE=256`, is passed on in the spelling of the
chosen backend. If the backend or the model cannot do it, the launch leaves it out and names it;
a flag you type is always passed on, and a server that does not know it refuses to start.

`ggrun config show` prints every setting: your value, or `auto` and what ggrun does then. A
launch names the settings you made that decide something in it, and a key in the file that is
no setting or has a value ggrun cannot use.

A flag wins over a saved value, also over one that contradicts it under another name: with
`UBATCH_SIZE=1024` in the config, `-b 512` runs without that step and the launch says so.

```bash
# Backends
ggrun --backend ik_llama model.gguf
ggrun --backend llama model.gguf
ggrun --backend vulkan model.gguf
ggrun freetoken Qwen/Qwen3.6-35B-A3B --gpu 0  # experimental separate engine

# Placement and memory
ggrun model.gguf --gpus 0,1
# experimental, Linux, a host with GPUs of two vendors or only AMD GPUs: AMD cards
# by PCI address (or amd:<n>, the n-th amdgpu card in PCI address order, iGPUs
# included), on a Vulkan or HIP (ROCm) build of llama-server
GGRUN_EXPERIMENTAL_AMD=1 ggrun model.gguf --gpus pci:<address> --server-bin <llama-server>
# or by default, with RESERVED_GPUS and AMD_LLAMA_SERVER in the config (below)
ggrun model.gguf --ram-budget 90G
ggrun model.gguf --vram-headroom 2G   # leave 2 GB of VRAM free for other apps
ggrun model.gguf --ram-headroom 8G    # leave 8 GB of system RAM free for other apps
ggrun memory-probe model.gguf --json  # measure the selected backend, then stop
ggrun model.gguf --ctx-size 32768
ggrun model.gguf --kv-quality auto
ggrun model.gguf --kv-quality q5_1
ggrun model.gguf --kv-placement gpu

# Core launch optimization
ggrun model.gguf --calibrate auto   # default: bounded speed search on a new scope; an unchanged launch reuses the saved config
ggrun model.gguf --calibrate on     # wider explicit screen; its result stays explicit-only
ggrun model.gguf --calibrate off    # serve the stable planner estimate without performance search

# Vision
ggrun model.gguf --vision
ggrun model.gguf --mmproj /path/to/mmproj.gguf

# Speculative decoding
ggrun model.gguf --spec auto
ggrun model.gguf --spec mtp
ggrun model.gguf --spec dflash
ggrun model.gguf --spec eagle3
ggrun model.gguf --spec draft
ggrun model.gguf --spec ngram-mod

# Maintenance
ggrun --update
ggrun model.gguf --benchmark
ggrun model.gguf --dry-run

# Model storage
ggrun models list
ggrun models browse              # hardware-matched curated downloads
ggrun models path
ggrun models rm model.gguf
ggrun models rm model.gguf --yes
```

Unknown flags are passed through to `llama-server`, so upstream options remain available
without wrapper changes.

## Context size

Without `--ctx-size`, a launch aims for at least 204,800 tokens for every slot
(`--parallel`), or the model's own limit if that is lower. `--ctx-min N` (`CTX_MIN` in the
config) sets another minimum; with a smaller one fewer experts go to RAM. ggrun looks for
these tokens in this order:

1. with the cache on the GPUs, in every allowed cache type and with more experts in RAM;
2. with the cache in RAM, which is slower. A dense model that fits on the GPUs skips this
   step and stays there;
3. otherwise it takes the largest context that fits.

One line of the launch and of `ggrun dry-run` says when the context is below the minimum or
needs RAM, and names the start that changes that. If the memory check refuses a plan, more
experts go to RAM and the microbatch shrinks before the context goes below the minimum.
Where ggrun chooses the number of slots (`--claude-code`), it takes fewer slots before one
of them gets less than the minimum, and before the cache of a MoE model leaves the GPUs.
With experts in RAM, the memory left then goes to a larger microbatch or more experts on the
GPUs before more context. A typed `--parallel` is kept.

A typed `--ctx-size` is used as it is. Its cache follows the same order: on the GPUs if
any allowed cache type fits there, with experts in RAM as needed, otherwise in RAM. A
typed `--kv-placement` or `--kv-quality` is always kept.

`ggrun daemon` plans without a minimum, also when `CTX_MIN` is set: it has no second try
for a plan that does not start.

## AMD cards (experimental)

With `GGRUN_EXPERIMENTAL_AMD=1` on Linux, `--gpus amd:<n>` or `--gpus pci:<address>`
selects AMD cards on a host with GPUs of more than one vendor or with AMD GPUs only.
Identical cards (same model and memory) on a Vulkan build are paired with the Vulkan
listing in PCI address order and checked after load; until a listing proves the order,
each is planned with the memory use of the fullest of them, and after that with the
fullest of those within 2 GiB of its own use, which the listing cannot tell apart.

**Cards kept free, and AMD cards by default.** Two config keys decide which cards a
launch without `--gpus` uses:

| Key | Effect |
|---|---|
| `RESERVED_GPUS` | cards such a launch never uses, comma separated: GPU UUIDs as `nvidia-smi -L` prints them (`GPU-...`; a UUID stays with the card when it moves to another slot), or `pci:<address>` |
| `AMD_LLAMA_SERVER` | the Vulkan or HIP (ROCm) `llama-server` for AMD cards |

```ini
RESERVED_GPUS="GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx"
AMD_LLAMA_SERVER="/path/to/llama-server"
```

When only AMD cards are left, plain `ggrun model.gguf` selects all of them, as if their
`pci:` addresses had been typed, and runs `AMD_LLAMA_SERVER` unless `--server-bin` or
`--backend` is given; `GGRUN_EXPERIMENTAL_AMD` is not needed. One line names the cards,
the backend and the card kept free. The configured `BACKEND` and `LLAMA_SERVER` stay the
choice for other cards. ggrun refuses the launch when `AMD_LLAMA_SERVER` is not set, is
not an executable file or does not know the model's architecture: it never falls back to
another build. While NVIDIA cards that are not reserved are left, the launch uses those.
Any `--gpus`, and `--cpu`, overrides the reservation: `--gpus 0` is the first NVIDIA
card, reserved or not. `--cpu` hides no card from a Vulkan build, which still opens all
of them, the reserved ones included. An entry that matches no card is treated with
caution: an NVIDIA card that no other entry names then counts as reserved, and without a
readable PCI inventory the launch is refused when `nvidia-smi` does not answer either.
An integrated AMD GPU counts as an AMD card; list its `pci:` address to leave it out.

A Vulkan build numbers identical cards in its own order, so the cards that are left are
found by PCI address (`vulkaninfo`, from vulkan-tools) before anything starts, in the dry
run too. When that fails and a card kept free could pass for one of them, or when the
build opens the cards through Vulkan beside CUDA or ROCm, ggrun refuses the launch.

`ggrun recommend`, `ggrun download`, `ggrun freetoken` and the TUI use the same cards.
`ggrun daemon`, `spec-test`, `memory-probe`, `kv-probe`, `probe-reset` and
`detect --bandwidth` do not support the reservation and say what to do instead.

Another program may load and unload on a card the launch does not use: ggrun neither
waits for that card's memory nor refuses a start or restart because of it.

While `nvidia-smi` reports no GPU although an NVIDIA card runs on the `nvidia` driver, or
is installed at all when `RESERVED_GPUS` is set, a numeric `--gpus` is refused: the
numbers are `nvidia-smi`'s, and could name an AMD card then.

**Which of the cards a model uses.** An MoE model that fits in the memory of the selected
AMD cards goes on the fewest of them that hold it with 204,800 tokens of context (or the
model's own limit, if that is lower) for each slot of a typed `--parallel`, the cards with
the fastest links first, and gets the largest context those cards hold. The others stay
free. With `--ctx-size` the cards are chosen for that context instead. A layout measured
earlier and saved with `ggrun layout-result add` goes before this rule: the fastest that
fits, or one on fewer cards that is at most 3% slower. It counts only with the `-b`, `-ub`
and cache type it was measured with; if this launch has others, it is left out. One line of
the launch and of `ggrun dry-run` names the cards and the reason, also for a result left
out.

An MoE model that does not fit there with this context goes on all selected cards, the
one with the fastest link first. Every layer and its context stay on the cards; only the
experts of the first layers stay in RAM, of as few layers as possible. If only ggrun's
estimate of the work memory speaks against keeping all of them on the cards, the memory
check before the load decides. The context is then exactly the size named above. The
batch size (`-ub`) is the largest of 2048, 1024 and 512 that does not push many more
experts into RAM, judged by the memory the backend reports for each; when no better plan
passes the check, the launch uses the best one that did. The line says how many layers
have their experts in RAM, and which context would fit without that. When nothing holds
the context for every typed slot, the slots share one and all experts stay on the cards
if they fit; a second line says what a slot gets.

All other launches are planned as on other vendors' cards: dense models, models that
need more RAM than is free, an automatic context capped below that size, and launches
with a draft model, a vision projector, `--kv cpu` or placement flags such as
`--tensor-split`. So is a launch whose layouts all fail the memory check before the load,
and one whose plans with experts in RAM pass it but do not load.
`--planner general` plans every launch that way; `--planner-layout layer:4` asks for four
cards.

**Temperature stop.** A launch on selected AMD cards (`amd:`, `pci:`) always
runs with one. Each card stops 10 °C below its own critical junction temperature and at
its critical memory temperature, as amdgpu reports them (`temp2_crit` and `temp3_crit` in the card's hwmon
directory). ggrun reads the cards before every backend start, and a second ggrun process
(`ggrun __amd-watchdog`) reads them once a second while the backend runs. When a card
reaches its stop, or can no longer be read (a read that hangs for 3 seconds counts),
that process stops this launch's server and nothing else, killing it after 4 seconds if
it does not end by itself. The launch starts no further one and exits with status 4,
which [`ggrun.service`](../examples/systemd/ggrun.service) does not restart. One stop may
end by itself: when a sensor became unreadable while serving, as in a driver reset, and
no value that could be read was over its limit, ggrun waits up to 5 minutes and restarts
the server once the whole start check passes again, with a new watchdog (see [When the
server dies or hangs](#when-the-server-dies-or-hangs)). If the card then reads too hot,
its power cap or the fan service is wrong, or it stays unreadable, the stop is final.
Every selected card is watched, also one that the plan does not use; leave such a card
out with `--gpus`. A card the driver has suspended while the server is idle is off, not
a fault; the start check wakes it. A card whose temperature or critical value cannot be
read is refused, and so is a card with more than 512 MiB in use by something else, a
display included. The dry run prints the stop values and refuses an unreadable card too;
a hot or busy card it only reports. These flags and config keys set the checks; with neither `AMD_JUNCTION_STOP_C` nor
`AMD_JUNCTION_CRIT_MARGIN_C` set, the margin is 10. A set value always wins, also one
that stops later than the default; `AMD_JUNCTION_CRIT_MARGIN_C=0` stops at critical:

| Flag | Key | Effect |
|---|---|---|
| `--amd-junction-stop` | `AMD_JUNCTION_STOP_C` | stop at this junction temperature |
| `--amd-junction-margin` | `AMD_JUNCTION_CRIT_MARGIN_C` | stop this many degrees below each card's critical junction temperature |
| `--amd-mem-stop` | `AMD_MEM_STOP_C` | stop at this memory temperature |
| `--amd-power-cap` | `AMD_POWER_CAP_W` | refuse, or stop, while a card's power cap is above this |
| `--amd-fan-service` | `AMD_FAN_SERVICE` | refuse to start a backend unless this systemd unit is active |

The lowest set stop wins,
and no stop lies above a card's critical temperature. On a
host where detection knows the AMD GPUs only by name (no `amd:` or `pci:` selection),
the same stop runs when the launch uses all of them and they can be read; otherwise the
launch starts as before and one line says that no temperature stop runs. There is none
outside Linux. `ggrun daemon`, `spec-test` and `memory-probe` run the same stop; after a
trip the daemon refuses `/start` and `/reload` until it is started anew. `kv-probe`
refuses AMD GPUs.

**Power profile on Vulkan.** Under ROCm the amdgpu driver switches a card to its
COMPUTE power profile while a compute process runs. Under Vulkan nothing does, and a
bursty load, such as a mixture-of-experts model with experts on the CPU, can then run
near the idle clock (one measured case: 12.8 tok/s instead of 16.2 tok/s; the idle
power of that card was the same in both profiles). When a
`ggrun launch` (or a TUI launch) runs a Vulkan backend on selected amdgpu cards, ggrun
sets COMPUTE on each of them at the first backend start, after planning and memory
admission: `power_dpm_force_performance_level` to `manual` where the driver requires
it, then the COMPUTE entry of `pp_power_profile_mode`. A launch refused before that
point changes nothing. The launch log names what was set, what will be restored, and
the command that undoes it by hand. Calibration results and verified configs are kept
apart for launches with and without COMPUTE, so the first such launch after an update,
and the first after each change of the switch, plans and measures again. When the
cards do not run the profile the launch planned with (it could not be set, or it was
dropped during the launch), the launch says so and saves no calibration result or
verified config. A dry run predicts the profile the same way, reading only. Probes
and other commands never change a card.

A card is left as it is when its profile list is missing or unreadable, COMPUTE is
already active, a CUSTOM profile is active, or the performance level is anything
other than `auto`: those are someone else's settings, and ggrun does not restore
them away. ROCm launches, NVIDIA cards and unselected cards are never touched.

**Restore.** A second ggrun process (the restore guardian, listed by `ps` as
`ggrun __amd-profile-restore` for the life of the launch) puts the previous profile
and level back when the launch process ends: on a normal stop, an error, Ctrl+C, or a kill of the launch process alone. When
ggrun restarts itself (after a backend update or a re-plan), the guardian restores
first and the new process sets the profile again. When both processes are killed at
once (for example `pkill -9 -f ggrun`, a cgroup or out-of-memory kill), the card keeps
COMPUTE until the next launch by the same user that again selects AMD cards on Vulkan
with this feature on. That launch repairs it from a journal in
`~/.local/state/ggrun/amd-profile` (the home directory from the user database, the
same for every `HOME` and cache directory) and says so; a journal from before a reboot
is dropped, since the reboot resets the card. Otherwise undo it by hand with the
command from the launch log. A restore the guardian could not do, or left because
someone changed the card meanwhile, is reported by that next launch. Launches take a
per-card lock there, so two launches never both set the same card. A second launch
that finds COMPUTE set by another ggrun launch holds it too: the card keeps COMPUTE
until the last of them stops, and only then is it restored. COMPUTE that ggrun did not
set is left alone by every launch.

**Permissions.** The two files are root-only on a stock system. ggrun never calls
sudo; without write access it changes nothing and prints one line. To let members of
a group change them for one card, install a rule such as this as
`/etc/udev/rules.d/70-amdgpu-power-profile.rules`, with your card's PCI address and a
group that exists on your system (`render` on many distributions):

```
ACTION=="add", SUBSYSTEM=="drm", KERNEL=="card[0-9]*", ENV{DEVTYPE}=="drm_minor", KERNELS=="0000:0c:00.0", RUN+="/bin/sh -c 'd=/sys%p/device; for f in power_dpm_force_performance_level pp_power_profile_mode; do [ -e $$d/$$f ] && chgrp render $$d/$$f && chmod g+w $$d/$$f; done'"
```

It takes effect at the next boot. For the current boot, run the same two commands once:

```
a=0000:0c:00.0
for f in power_dpm_force_performance_level pp_power_profile_mode; do sudo chgrp render /sys/bus/pci/devices/$a/$f && sudo chmod g+w /sys/bus/pci/devices/$a/$f; done
```

What this grants: every member of the group can set that card's performance level
(including `high` or `profile_peak`, which hold the clocks at their maximum, with more
power and heat, which matters on a card with weak cooling) and its power profile,
including the parameters of the CUSTOM profile. Make sure your user is in the group
(`groups`). In udev rules a literal `$` is written `$$`; `udevadm verify <file>`
(systemd 254 or later) checks a rule before you install it and rejects the unescaped
form. Whether both files already exist when the card's `add` event runs the rule is
not proven on every kernel; check the group of the two files after a reboot.

Turn it off with `GGRUN_AMD_COMPUTE_PROFILE=0` (any value other than `1`, `on`,
`true` or `yes` also turns it off).

## Contained memory probes

`ggrun memory-probe <model> --json` runs the same bounded memory fixed-point
used before serving, prints the final per-device model/context/compute and
unaccounted allocator bytes, and stops. A matching `llama-fit-params` is used
when the selected backend ships one. Other llama.cpp-style forks are measured
through ggrun's Linux CUDA allocation firewall inside a cgroup v2 scope.

If the backend does not advertise an allocation-only `--dry-run`, ggrun asks
before performing a contained full-load probe. Non-interactive use must pass
`--allow-live-memory-probe`. Incomplete guard coverage can be used only for that
explicitly approved run and is never written as reusable verified evidence.

The configured `ram_limit_percent` (95 by default), `--ram-budget`, and
`--ram-headroom` determine the backend cgroup's `MemoryHigh`/`MemoryMax` limit.
CUDA pinned host allocations are disabled during probes. A host-memory breach
kills the backend scope, not the rest of the server.

### KV cache types

`--kv-quality auto` is the default and lets ggrun choose a model-aware safe
cache type. For ordinary models it currently starts from the `mid`/`q8_0`
quality tier; for architectures with known correctness constraints, ggrun may
force a safer type such as `f16`.

`--kv-quality` also accepts friendly `low` (`q4_0`), `mid` (`q8_0`), and
`high` (`f16`) presets, or an exact supported llama.cpp type: `f32`, `f16`,
`bf16`, `q8_0`, `q4_0`, `q4_1`, `iq4_nl`, `q5_0`, or `q5_1`.

Use an exact type when the memory/quality trade-off matters, for example
`--kv-quality q5_1`. ggrun uses that same type for its memory plan and emits it
for both K and V caches. The equivalent upstream spelling is accepted too:

```bash
ggrun model.gguf --cache-type-k q5_1 --cache-type-v q5_1
```

K and V must currently use the same type. ggrun rejects a mixed pair instead
of producing a placement plan with the wrong KV-memory estimate.

## Core standard-launch optimization

`--calibrate` is a speed search over the planner's plan: it compares nearby
launch shapes of the same model on a short agent workload and keeps the faster
one only if it passes the launch checks. It does not choose the model or the
quant, and it is not what makes a plan fit; admission does that. An unchanged
launch reuses the saved verified config. When the model, backend, GPUs or
another scope input changes, ggrun plans again and may measure again. A saved
config is also re-planned when a GPU has more than 1 GiB more free memory than
when it was verified; with less free memory it is tried and admission decides.

`--no-cached-config` ignores saved plans for one launch: the placement cache,
the verified config, the saved calibration winner and this launch's own probe
records. It still uses the per-GPU overhead and memory-growth figures that
earlier launches measured, and it still writes its own probe records; it saves
no verified config. It deletes nothing, so it is not a reset. It also repeats a
launch test that ended degraded, which is otherwise not repeated for the same launch.

ggrun's placement planner computes where a model's weights, experts, KV cache,
and runtime graph live from the GGUF and measured memory — but more than one
placement or scheduler shape can usually *fit*, and an estimate can only guess
which is fastest on your exact topology and workload. The default `auto` mode
therefore computes the complete bounded neighbor set but live-compares only the
stable baseline and one selected finalist. It prefers a finalist already
covered by the exact allocation signature (for example, a larger logical batch
at the same physical ubatch); otherwise it admits the nearest completely
recomputed neighbor. `--calibrate on` widens the live search for an explicit
maintenance experiment; its screening-only result is never consumed by the
no-flag path.

For parallel Claude/Ultracode on a hybrid or recurrent model, candidate
generation jointly covers valid `batch/ubatch` pairs: `128/128`, `256/128`,
`256/256`, `512/256`, and `512/512`. Automatic launch screens one calculated
finalist; explicit maintenance mode can traverse more of the ladder. It does
not use the generic short serial benchmark. Every pair is recomputed through
placement because ubatch changes graph VRAM and can move experts. Each live
candidate receives two distinct cache-backed append turns, concurrent cold
prefill, concurrent decode, and a mixed phase where a foreground decoder must
keep moving while the other slots ingest prompts. Automatic launch first runs a
small uncached prefill pilot, then chooses one per-lane prompt length that fits
two repeated baseline/finalist scenarios inside the finite budget; both
placements receive exactly the same bytes, and fast models retain the full
~8k-token screen. Explicit maintenance mode always uses the full prompt.
Lowest end-to-end cold-ingest plus cache-backed-append workflow wall time wins;
append-only latency, prefill/decode throughput, mixed foreground progress,
reused tokens, and the slowest confirmation sample remain visible diagnostics
and stability gates. A pair with no reported prefix reuse or mismatched prompt
geometry is invalid.

An `auto` winner is not reusable merely because its benchmark was faster. The
restarted exact argv must also pass the shared functional, append-cache,
older-branch/replay, workload-gateway, lifecycle, and clean-relaunch gates.
Only then are its decision, verified configuration, and eligible placement
cache promoted together. A failed cache write cannot strand a tuned-looking
verified config. Change the model, backend build/capabilities, GPU set, context,
slot count, batch pair, sampling/workload policy, companions, or explicit-intent
bits and the scope changes. A later runtime OOM revokes the scoped evidence.

Automatic optimization benchmarks at most two configurations: the stable
baseline and one finalist, with one failed challenger and a 20-minute search
budget. A failed finalist or a baseline win is recorded after the ordinary
launch gates, so the same scope does not repeat the experiment forever.
`--calibrate on` widens the maintenance sweep to nine candidates, two failures,
and 60 minutes. The calculated candidate set can include general batch/ubatch
neighbors, automatic 1/2/4 slot shapes, the parallel-agent recurrent ladder,
larger 1024/2048 MoE ubatches, a separately computed MoE KV placement, or an
inverted dense split where applicable. Roomy MoE candidates also include every
feasible sole-backbone owner while other cards remain complete-expert storage;
sustained per-device imbalance may redirect the one finalist to that computed
topology. `off` ignores optimizer decisions. `--calibrate-time N` (`CALIBRATE_TIME`) sets
other minutes than these; with more than last time a search that ran out of time is repeated.

Exact allocation evidence authorizes only the exact argv that produced it. If
measured data yields a genuinely denser placement, ggrun subjects that new argv
to another contained admission pass; it retains an already-proven MoE placement
instead of changing only its tensor split without evidence. A candidate that
fails, OOMs, or reaches a different argv through recovery is not cached under
the requested name. The winner must still pass functional/cache/lifecycle and
clean-relaunch canaries, and a later runtime OOM invalidates it. If no
alternative wins beyond the 3% noise floor, the conservative default stands.

Models of 64 GiB or larger receive a warning before the first backend/reviewer
start. It is informational rather than another consent prompt and explains
that exact allocation measurement or bounded recovery may require more than
one long load.

## Model storage

`ggrun models list` shows GGUF files under the configured model directory and
groups split GGUFs as one model. `ggrun models browse` opens the same curated,
hardware-aware download list as `ggrun recommend`. `ggrun models path` prints that directory.
Use `ggrun models rm <model.gguf>` to remove a listed model; it asks before
deleting and only operates inside the configured model directory. Add `--yes`
for scripts or set `LLM_ASSUME_YES=true` in a non-interactive environment.

When a backend cannot report complete allocation evidence without loading the
model, ggrun asks before running one contained live memory probe. An interactive
approval is remembered as `LLM_ALLOW_LIVE_MEMORY_PROBE=true`, so later model
launches do not repeat that consent question. Set it to `false` in the config to
restore per-launch prompting; `--allow-live-memory-probe` remains a one-launch
override.

## Holding a model in RAM between launches (Linux)

An opt-in aid for repeated test launches of a model too big to stay in the page
cache on its own:

```bash
ggrun cache hold model.gguf [--budget-gib N]   # lock the model's bytes in RAM
ggrun cache status                             # what is held, what was not locked
ggrun cache release [model.gguf]               # stop the hold and unlock
```

`hold` starts one detached helper that maps the model's shard files read-only
and locks every byte a launch reads, shard by shard, except lookup tables
(sparse lookup tables such as DeepSeek-V4.1's Engram table, and
`per_layer_token_embd`), which the backend reads row by row. The
budget is the smallest of the model's bytes, the memlock limit minus 1 GiB,
MemTotal minus 32 GiB and `--budget-gib`; what does not fit is reported. A
memlock limit too small to lock anything is refused: raise the memlock limit
for your user first. The server's own mapping shares the locked pages, so
launches need no extra flag. Locked pages leave the kernel's MemAvailable, so
a launch (and a dry run) of the held model adds back the locked bytes it keeps
in host RAM: the smaller of the locked bytes and the first plan's host-resident
weights. Locked pages of weights the plan puts on GPUs stay counted as used.
One launch line shows the held and the credited MiB. That holds only while the
server maps the model: a start that would copy it (`--no-mmap`, `--load-mode
none`, `mlock` or `dio`) is refused until the hold is released, and `hold`
warns about this. One hold at a time: holding the same model again does nothing, and
another model needs `ggrun cache release` first. Locked memory is not
available to other programs until it is released.

## Serving a lookup table from a fast disk (Linux)

Some split models keep a large lookup table (`per_layer_token_embd`, or a
sparse lookup table such as DeepSeek-V4.1's Engram table) alone in its own
shard, and the backend reads it row by row. `NGRAM_STAGING` (default `off`)
serves that shard from a fast disk: `always` stages it, `auto` stages it when
the source is on a FUSE file system or a short random-read probe finds it slow.
The shard is copied once into a per-model directory under `NGRAM_STAGE_DIR`
(default `<CACHE_DIR>/ngram-stage`; the directory name carries a hash of
the source directory), the other shards are linked beside it, and
the server's `-m` points there. A marker written after the copy is verified
records the source's size and modification time; while they match, later
launches reuse the copy, and a changed source is copied again. A shard already
on the same device as the stage directory counts as staged and is read in
place. Nothing is removed when the server stops, and one launch at a time
stages into a directory. A launch, and its dry run, refuse when the copy plus
1 GiB does not fit the free space; a dry run prints the decision and copies
nothing.

## When the server dies or hangs

ggrun watches the backend it serves, also while Claude Code runs. When the backend
crashes, is killed, or hangs, ggrun starts it again with the same command: at once the
first time, then after 30 seconds, then after 5 minutes, and at most 3 times within an
hour. `--restarts-per-hour N` (`RESTARTS_PER_HOUR` in the config) sets another number, 0 is
never. The request that was running fails and can be sent again. Before each restart the
old process must be gone and each of its cards must have room for the same server again,
also when another program has taken memory there meanwhile. ggrun waits up to 5 minutes
for that; otherwise it gives up and names the card, the memory it needs and what is free.
A GPU out-of-memory error while serving is planned again with more reserve instead, at
most twice.

A hang means that a request is being processed and none of its token counters in the
backend's `/slots` moves for 10 minutes, or longer with a very large batch size.
`--serve-hang-timeout` (`SERVE_HANG_TIMEOUT` in the config) sets that limit in seconds; `0`
turns hang detection off. A server that stops answering altogether and uses no CPU for 3 minutes
counts as hung as well. A backend without usable `/slots` counters (ik_llama.cpp) and one
started with `--sleep-idle-seconds` get only this second check; the launch says so. Set
the limit to 0 when you use live audio sessions (`/v1/realtime`): one in which
nobody speaks looks like a request without progress.

ggrun does not restart the backend when you stop ggrun (Ctrl+C, `kill`, leaving Claude
Code) or stop the backend yourself with SIGINT or SIGTERM. When a GPU has dropped off the
PCI bus, ggrun names it, stops the server and exits with status 4 instead of loading the
model on fewer cards. It uses the same status when a card has no room for the same
server, when the old backend cannot be killed, when the [temperature
stop](#amd-cards-experimental) of an AMD card ended the server, and when the restarts of an
hour are used up. Only a temperature stop for an unreadable sensor is followed by a restart,
which counts as one of them. The example systemd unit does not start ggrun again after
status 4.

## Tuning

AI Tune was removed. The standard launch optimizer measures and chooses the
configuration itself (see `--calibrate`), so `--ai-tune`, `--retune`,
`--show-configs` and `--tune-cache` now stop with that message.

## Speculative decoding

`--spec auto` only enables a validated path:

1. Embedded NextN/MTP or a validated same-architecture MTP-only companion.
2. A validated target-specific DFlash companion.
3. EAGLE-3 when a matching speculator is available and the backend advertises it.
4. A compatible draft GGUF found locally or through Hugging Face search.
5. Off when no validated path exists.

Ngram modes are explicit because they are workload-sensitive. See
[speculative-decoding.md](speculative-decoding.md).

## Use with Claude Code

ggrun serves llama.cpp's native Anthropic `/v1/messages` endpoint (`--jinja` on for
tool use). In Auto mode a loopback-only ggrun router sends normal coding turns to
the selected model and hidden permission reviews to a small local reviewer.

```bash
ggrun model.gguf --claude-code   # serve, then launch Claude Code wired to it
# Claude Code missing? ggrun asks before running Anthropic's official installer (--install-claude / GGRUN_INSTALL_CLAUDE=1 to skip the question)
```

If the `claude` CLI is on your PATH, ggrun starts the server and drops you straight
into Claude Code; on exit it stops the server. (In the TUI: open a model with Enter,
toggle **[x] Claude Code**, launch.) If `claude` isn't installed, ggrun prints the
env to run it yourself in another terminal:

```bash
unset ANTHROPIC_API_KEY
export ANTHROPIC_BASE_URL=http://127.0.0.1:8081 ANTHROPIC_AUTH_TOKEN=ggrun
export ANTHROPIC_MODEL=local ANTHROPIC_SMALL_FAST_MODEL=local-fast
export ANTHROPIC_DEFAULT_HAIKU_MODEL=local-fast ANTHROPIC_DEFAULT_SONNET_MODEL=local ANTHROPIC_DEFAULT_OPUS_MODEL=local
export CLAUDE_CODE_ATTRIBUTION_HEADER=0     # stable prompt prefix, so the backend reuses its cache
export CLAUDE_CODE_EFFORT_LEVEL=xhigh       # agentic default; use max for one demanding session
export API_TIMEOUT_MS=2147483647            # maximum safe timer; no practical inference deadline
export CLAUDE_ASYNC_AGENT_STALL_TIMEOUT_MS=2147483647
export CLAUDE_ENABLE_BYTE_WATCHDOG=0 CLAUDE_ENABLE_STREAM_WATCHDOG=0 API_FORCE_IDLE_TIMEOUT=0
export CLAUDE_CODE_AUTO_COMPACT_WINDOW=262144 CLAUDE_AUTOCOMPACT_PCT_OVERRIDE=75
claude --permission-mode auto --disallowedTools WebSearch
```

The printed recipe and the auto-launched client are built from the same list,
so a copied recipe gets the same prompt-cache reuse and timeouts.

Foreground tiers point at `local`; Claude's cheap/Haiku tiers address the
router-only `local-fast` alias. With a worker-capable companion, that alias
uses it. With a review-only reviewer such as `qwen2b`, it goes to that
reviewer when the prompt fits the reviewer's context, so short cheap-tier calls do not queue behind long main-model work;
larger prompts, and every call under `off`, go to the main `local` model. Both
aliases stay inside ggrun, so no inference call can leave for
`api.anthropic.com`.

### Resuming a session and its workflow

A long local workflow does not have to be restarted from zero when you stop the
backend. ggrun assigns each `--claude-code` launch its own Claude Code session ID
and records it with the exact backend shape that produced it:

```bash
ggrun claude list             # recorded sessions for this directory
ggrun claude resume           # relaunch the recorded shape, reopen the newest session
ggrun claude resume <id>      # or a specific one
```

In the TUI, the pre-launch screen shows a resumable session when one exists and
offers **[r] Resume that session and its workflow**.

Resume relaunches the recorded backend, reopens the conversation, and asks Claude
Code to continue the interrupted workflow run from its journal. Agents that had
finished replay from cache without a model call; agents still running when the
session stopped re-run. The summary printed before launch states how many agents
are actually recoverable.

If the recorded backend is still serving, resume attaches to it instead of
loading a second copy. It goes through that launch's ggrun router when the router
is still running, keeping agent admission and Auto reviewer routing; otherwise it
warns and connects to the backend directly. The Workflow hook is installed either
way.

Two deliberate restrictions:

- **The backend shape must match.** If the context, KV type, placement or batch
  settings changed since the session was recorded, ggrun refuses and names the
  differing setting. Reusing a conversation under different settings does not
  fail at runtime; it reinterprets state built under the old ones. Use
  `--claude-resume-force` only if you accept that.
- **`--fork-session` is refused with a resume.** Forking mints a new session ID,
  which moves the workflow journal path and silently discards every cached agent.

### Context sizing and concurrency

- **Thinking is on** — a normal launch never passes `--reasoning off` (measurement-only:
  benchmark and the deterministic core `spec-test` matrix).
- **Context fits the slot.** `--parallel` splits `--ctx-size` across sequence slots,
  so each request only sees `ctx ÷ parallel`. Claude mode uses up to four main-model
  slots, as many as can have the [minimum context](#context-size) each: four slots of
  about 256k for a native 1M model whose cache fits, one slot where only one has the
  minimum. With fewer slots, subagents wait for each other more often. Explicit
  `--ctx-size` and `--parallel` values always win.
  Claude Code's assumed context has changed across releases and model aliases, which
  can make percentage-only overrides miss the real backend limit. ggrun exports the
  actual per-slot capacity as `CLAUDE_CODE_AUTO_COMPACT_WINDOW` and compacts at 75%,
  leaving room for a reply and tool output. Subagents and workflow agents inherit
  both values; values you set yourself win.
- **Wide fan-out** (subagents, workflows) retains up to four independent main-model
  slots, so each agent keeps its own reusable context. GPU-resident models can run
  those requests concurrently. For host-offloaded MoE or dense models, ggrun admits
  one generation at a time and queues the other agents at its loopback gateway:
  interleaving several CPU-offloaded decode graphs can reduce aggregate throughput by
  an order of magnitude. The status line includes both backend and gateway queue depth.
  ggrun sets the maximum safe Claude request/background-agent timers, disables both
  stream-idle watchdogs, and gives llama-server no practical socket deadline. Claude's
  Workflow tool has a separate 180-second `stallMs`; a session-only PreToolUse hook
  deterministically rewrites every `agent()` call to the maximum safe value before it
  runs. The hook approves the rewritten Workflow only in Auto and `bypassPermissions`
  modes (each agent's own tool calls still go through the mode's checks); in every
  other mode Claude Code asks you to confirm the rewritten script. Startup, process-health, and shell-command guards remain active so a real crash
  or hung command is still visible.

### Sampling defaults

- **Repetition penalties.** The Anthropic API has no repetition-penalty fields, so
  only server-side flags can set them. `--claude-penalties off|late|full` (config
  `CLAUDE_PENALTIES`, default `off`): `off` sends neutral values; `late` sends
  `--repeat-penalty 1.05 --repeat-last-n 512 --presence-penalty 0` and runs
  penalties after top-k (`--samplers`), which avoids a per-vocabulary-entry pass on
  every token (about 2.2 ms/token on a 248k vocabulary); `full` is presence 1.0 +
  repeat 1.05 in llama.cpp's default order. A repeat penalty broke GLM-4.7-Flash's
  tool calls in Claude Code, so it is off by default; try `late` when a small model
  repeats the same tool call or phrase. Top-k 20 / top-p 0.95 / min-p 0.0 are sent
  only when the GGUF has no `general.sampling.*` value for them, and ggrun never
  sends a temperature.
  DeepSeek V4 uses its separately validated `top-k 40` / `min-p 0.05` recipe and
  closes the reasoning budget. Pass any of these flags yourself (after `--`) and
  your value wins.

### Prompt caching and hybrid models

- **Compaction reuses moved prompt chunks.** On shiftable transformer contexts, when
  the backend supports it, Claude mode enables `--cache-reuse 256`. This complements
  ordinary common-prefix caching by
  shifting repeated system, tool and workflow chunks after old results are removed.
  A controlled production-cache test reduced a compacted 4,506-token prefill from
  45.1 seconds to one processed token in 0.15 seconds. Pass `--cache-reuse 0` or
  `--no-cache-prompt` explicitly to opt out. Hybrid/recurrent, multimodal, and
  multi-position-RoPE contexts such as native DeepSeek V4 and Laguna cannot shift
  their state, so ggrun does not emit the unsupported flag;
  it instead keeps one rolling context checkpoint per slot when at least 512 MiB of
  host headroom per slot remains. This lets llama.cpp restore append-only agent turns
  without exposing the unsafe 32-checkpoint backend default.
- **Hybrid slot fairness and optimization.** Claude mode starts parallel
  hybrid/recurrent models at a valid `batch=128, ubatch=128` baseline. This
  prevents a long prefill batch from withholding decode work from the other
  active slot for more than a minute. The standard-launch optimizer can measure
  the bounded batch pair and automatic-slot ladders; a winner becomes reusable
  only after its cache/workload/lifecycle gates pass. Explicit batch, ubatch,
  and parallel arguments win.

### Permissions and Auto mode

- **Web research:** the built-in WebSearch runs on Anthropic's servers and is hidden
  on a non-first-party endpoint, so ggrun disables it and wires its own key-free
  search MCP (`ggrun-search`, served by the ggrun binary itself; nothing to
  install, no API key). Its `search` and `fetch_content` tools are pre-authorized
  so agents can locate and read current sources without a permission prompt.
  `search` asks a SearXNG instance first (`SEARCH_SEARXNG_URL`; when unset, the
  query goes to SearXNG's stock local address `http://127.0.0.1:8888`, and counts
  only if that answers with SearXNG results; `SEARCH_BACKEND=ddg` or `apis` skips
  it), then DuckDuckGo's HTML
  and lite pages, and falls back to keyless APIs (Stack Overflow, Wikipedia,
  GitHub) when general search is blocked; a `source` argument asks one of
  `stackoverflow`, `wikipedia`, `github`, `npm`, `crates`, `pkg.go.dev`,
  `hackernews` or `arxiv` directly. Requests carry an honest `ggrun/<version>`
  User-Agent; a source that answers with a block page, captcha or rate limit is
  skipped and the answer says why. `fetch_content` returns a page's readable
  text, size-capped, and refuses local and private network addresses; it
  connects directly and ignores `HTTP(S)_PROXY`, because through a proxy that
  check could not see the destination.
  `SEARCH_BACKEND` (`auto`, `searxng`, `ddg`, `apis`, `off`) narrows the chain.
  Before wiring it, ggrun sends one real query through that chain and wires the
  MCP only if a source returns real results; the launch line says which source
  answered. `--no-claude-search` or `GGRUN_CLAUDE_SEARCH=off` skips the check and
  wires no search MCP. Prefer another provider? Add it with `claude mcp add …`,
  or launch `claude` yourself from the printed recipe and drop/replace the
  `--mcp-config` line.
- **Auto works locally and remains fail-closed.** ggrun detects Claude Code's
  exact security-monitor requests and routes them to a pinned local companion.
  The default `auto` profile is Qwen3.5-4B and also handles explicit
  `local-fast` cheap-tier work. `--claude-reviewer qwen2b` selects the smaller
  review-only Qwen3.5-2B; it is not a worker, but `local-fast` prompts that
  fit its context still go to it rather than queueing behind the main model,
  and larger ones fall back to the admitted main model. `nanbeige` is an
  explicit larger worker/reviewer choice, and `off` seats no companion and
  visibly self-reviews on the main model. The companion's reservation is part
  of main placement, and its measured VRAM replaces the conservative initial
  reservation. This is Auto, not `bypassPermissions`. The first launch
  downloads and verifies the selected pinned GGUF and serves one independent
  64k slot. GPU visibility is isolated to its selected physical device; an
  unplanned fallback may try CPU when no GPU seat succeeds. Override the
  artifact with `GGRUN_CLAUDE_REVIEWER_MODEL=/path/model.gguf`; custom artifacts
  are fail-closed to the review-only lane because ggrun has not verified their
  general worker capability. Each launch verifies both the Anthropic gateway and
  the actual XML safety-verdict route before activating the profile. A reviewer
  4xx/5xx, empty 200, thinking-only answer, tool call, or malformed verdict is
  withheld and retried through the admitted main route. Choose another
  permission mode with `GGRUN_CLAUDE_PERMISSION_MODE=acceptEdits`, or use
  `inherit` to preserve your global Claude setting. See Claude Code's
  [permission-mode requirements](https://code.claude.com/docs/en/permission-modes#eliminate-prompts-with-auto-mode).

### Progress display

- **Live local progress:** while a local request is queued, ingesting its prompt, or
  generating, ggrun adds a session-only Claude status line with the active slot,
  prompt progress bar, token counts, tok/s, active requests, and queue depth. It uses
  llama-server's structured slot/metrics endpoints and exact prompt-progress logs.
  If structured telemetry stalls during a long prefill, the backend health check
  and passive log lifecycle remain authoritative, the last request stays visible as
  `status delayed`, and endpoint polling backs off instead of creating cancellation
  pressure. Prompt contents are never stored. Existing custom Claude status lines are preserved,
  with progress shown in the terminal title instead. Set `GGRUN_CLAUDE_PROGRESS=off`
  to disable the display.

Quality depends on the local model: pick a tool-capable coder. Main-model
fan-out is still bounded by its slots and ggrun's admission policy; a separate
worker/reviewer only accelerates requests explicitly addressed to its lane.
