#!/usr/bin/env bash
# Regression tests for MoE placement decisions that do not require real GPUs.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GO_BIN="${LLM_SERVER_GO_BIN:-$ROOT/go/ggrun}"
if [[ ! -x "$GO_BIN" ]]; then
    (cd "$ROOT/go" && go build -o ggrun ./cmd/ggrun)
fi
TMP="$(mktemp -d -t ggrun-moe-placement.XXXXXX)"
trap 'rm -rf "$TMP"' EXIT

mkdir -p "$TMP/bin" "$TMP/models" "$TMP/cache"
: >"$TMP/empty.conf"

cat >"$TMP/llama-server" <<'EOF'
#!/usr/bin/env bash
case "${1:-}" in
    --help|-h) echo "usage: llama-server [--help] [--version] --reasoning --n-cpu-moe --kv-unified"; exit 0 ;;
    --version) echo "fake 0.0.0"; exit 0 ;;
esac
exit 0
EOF
chmod +x "$TMP/llama-server"

# KV-Heavy-MoE is a minimax-m2, and ggrun refuses that architecture on mainline
# llama.cpp. detectBackend classifies a binary from its --help text, so the
# KV-placement cases need a stub that advertises an ik_llama marker; the stub
# above deliberately does not, because the Kimi cases must stay on mainline.
cat >"$TMP/ik-llama-server" <<'EOF'
#!/usr/bin/env bash
case "${1:-}" in
    --help|-h) echo "usage: llama-server [--help] [--version] --reasoning --n-cpu-moe --kv-unified --split-mode-graph"; exit 0 ;;
    --version) echo "fake-ik 0.0.0"; exit 0 ;;
esac
exit 0
EOF
chmod +x "$TMP/ik-llama-server"

# The field list must track detect.go's query exactly. It is matched as a
# literal substring, so when memory.free was added to the query this stub
# stopped matching, fell through to the catch-all, and reported no GPUs at all.
# Detect() then fell back to Vulkan -- which finds the real cards on a developer
# box and nothing on a CI runner, so the suite passed locally and failed in CI
# with a CPU-only "does not fit in RAM" for a 512G model. Columns are
# index, bus, name, total, used, free, driver, compute_cap.
cat >"$TMP/bin/nvidia-smi" <<'EOF'
#!/usr/bin/env bash
case "$*" in
    *"--query-gpu=index,pci.bus_id,name,memory.total,memory.used,memory.free,driver_version,compute_cap"*)
        # Prove the stub was actually consumed, so a future query change fails
        # here instead of quietly degrading the suite to a CPU-only run.
        touch "$(dirname "$0")/../gpu-query-matched"
        # 32 GB cards: this suite checks placement shape, not the 1024 MiB
        # margin a never-measured device reserves. On 24 GB cards that margin
        # leaves no room for one whole Kimi expert layer plus its compute buffer.
        echo "0, 00000000:01:00.0, RTX 5090, 32607, 0, 32607, 580.0, 12.0"
        echo "1, 00000000:02:00.0, RTX 5090, 32607, 0, 32607, 580.0, 12.0"
        echo "2, 00000000:03:00.0, RTX 5090, 32607, 0, 32607, 580.0, 12.0"
        exit 0
        ;;
    *"--query-gpu=pcie.link.gen.current,pcie.link.width.current,pcie.link.gen.max,pcie.link.width.max"*)
        echo "4, 16, 4, 16"
        echo "4, 16, 4, 16"
        echo "4, 16, 4, 16"
        exit 0
        ;;
    *) exit 0 ;;
esac
EOF
chmod +x "$TMP/bin/nvidia-smi"

python3 "$ROOT/tests/build_synthetic_gguf.py" \
    --out "$TMP/models/Kimi-K2.6-IQ3_K.gguf" \
    --arch kimi-linear --name 'Kimi-K2.6-IQ3_K' \
    --layers 61 --hkv 8 --kl 128 --vl 128 --embd 4096 --ff 14336 \
    --experts 384 --exp-used 8 --exp-ff 2048 --ctx-train 262144 \
    --tokenizer-pre kimi-k2 \
    --tensor 'blk.0.ffn_down_exps.weight:290000000000:138' \
    --tensor 'blk.0.ffn_down_shexp.weight:7000000000:138'

# Make the apparent file size larger than the RAM budget without consuming disk.
# This exercises the large-MoE mmap path used by Kimi-class user reports.
# Such a plan needs --mmap: without it a dry run refuses, as a launch does.
truncate -s 512G "$TMP/models/Kimi-K2.6-IQ3_K.gguf"

if ! out=$(PATH="$TMP/bin:$PATH" LLAMA_SERVER="$TMP/llama-server" \
    LLM_CONFIG="$TMP/empty.conf" \
    LLM_ASSUME_YES=1 LLM_SERVER_UPDATE_CHECKED=1 \
    LLM_CACHE_DIR="$TMP/cache" LLM_MODEL_DIR="$TMP/models" \
    "$GO_BIN" --dry-run --server-bin "$TMP/llama-server" --ram-budget 64000 --mmap \
    "$TMP/models/Kimi-K2.6-IQ3_K.gguf" 2>&1); then
    echo "Kimi-style MoE dry-run failed"
    echo "$out"
    exit 1
fi

# These are placement tests for a three-GPU machine. If the stub was not
# consumed, Detect() falls back to Vulkan and the whole suite silently becomes a
# CPU-only run: it still passes on a developer box with real cards and fails in
# CI for reasons that have nothing to do with placement.
if [[ ! -f "$TMP/gpu-query-matched" ]]; then
    echo "nvidia-smi stub was never matched: detect.go's --query-gpu field list has changed"
    echo "update the stub in this file to match it exactly, including column order"
    exit 1
fi

# Oversized MoE must enter the offload path: --n-cpu-moe with a value plus the
# exps=CPU catch-all. (Exact count is set by the per-GPU ledger and is not
# asserted here — the exact-ledger placer fills VRAM with the experts that fit
# and offloads the rest, rather than dumping all layers to CPU.)
if [[ "$out" != *"--n-cpu-moe "* || "$out" != *"exps=CPU"* ]]; then
    echo "expected Kimi-style model to enter MoE offload path"
    echo "$out"
    exit 1
fi

cmd_section="$out"
if [[ "$cmd_section" == *"--no-mmap"* ]]; then
    echo "oversized mmap-safe MoE dry-run must not pass --no-mmap"
    echo "$out"
    exit 1
fi

if [[ "$cmd_section" != *"ffn_(("*"_(ch|)exps"* ]]; then
    echo "expected routed expert tensors in -ot regex"
    echo "$out"
    exit 1
fi

if [[ "$cmd_section" != *"_shexp"* ]]; then
    echo "expected shared expert tensors in -ot regex"
    echo "$out"
    exit 1
fi

if [[ "$cmd_section" != *"gate_tid2eid"* || "$cmd_section" != *"exp_probs_b"* ]]; then
    echo "expected hash-routing tensors to follow their expert placement"
    echo "$out"
    exit 1
fi

python3 "$ROOT/tests/build_synthetic_gguf.py" \
    --out "$TMP/models/KV-Heavy-MoE.gguf" \
    --arch minimax-m2 --name 'KV-Heavy-MoE' \
    --layers 20 --hkv 64 --kl 128 --vl 128 --embd 3072 --ff 1536 \
    --experts 64 --exp-used 8 --exp-ff 1536 --ctx-train 196608 \
    --tokenizer-pre minimax-m2 \
    --tensor 'blk.0.ffn_down_exps.weight:40000000000:138'
truncate -s 64G "$TMP/models/KV-Heavy-MoE.gguf"

# The budgets below are larger than the RAM of a small test host:
# --cgroup-headroom 0 turns off the refusal a launch would give there.

# The three cards hold this KV cache when expert layers move to RAM.
if ! out=$(PATH="$TMP/bin:$PATH" LLAMA_SERVER="$TMP/ik-llama-server" \
    LLM_CONFIG="$TMP/empty.conf" \
    LLM_ASSUME_YES=1 LLM_SERVER_UPDATE_CHECKED=1 \
    LLM_CACHE_DIR="$TMP/cache-kv-gpu" LLM_MODEL_DIR="$TMP/models" \
    "$GO_BIN" --dry-run --server-bin "$TMP/ik-llama-server" \
    --ram-budget 128000 --cgroup-headroom 0 \
    --ctx-size 196608 --kv-quality mid "$TMP/models/KV-Heavy-MoE.gguf" 2>&1); then
    echo "KV-heavy MoE dry-run failed"
    echo "$out"
    exit 1
fi

if [[ "$out" == *"--no-kv-offload"* || "$out" != *"--n-cpu-moe"* ]]; then
    echo "a requested context should keep its KV cache on the GPUs that hold it"
    echo "$out"
    exit 1
fi

# Two of them do not.
if ! out_two=$(PATH="$TMP/bin:$PATH" LLAMA_SERVER="$TMP/ik-llama-server" \
    LLM_CONFIG="$TMP/empty.conf" \
    LLM_ASSUME_YES=1 LLM_SERVER_UPDATE_CHECKED=1 \
    LLM_CACHE_DIR="$TMP/cache-kv-two" LLM_MODEL_DIR="$TMP/models" \
    "$GO_BIN" --dry-run --server-bin "$TMP/ik-llama-server" --gpus 0,1 \
    --ram-budget 128000 --cgroup-headroom 0 \
    --ctx-size 196608 --kv-quality mid "$TMP/models/KV-Heavy-MoE.gguf" 2>&1); then
    echo "KV-heavy MoE dry-run on two GPUs failed"
    echo "$out_two"
    exit 1
fi

if [[ "$out_two" != *"--no-kv-offload"* ]]; then
	echo "generic oversized MoE should move an enormous KV cache to CPU"
	echo "$out_two"
	exit 1
fi

if [[ "$out" != *"--ctx-size 196608"* ]]; then
    echo "expected requested context size to be preserved"
    echo "$out"
    exit 1
fi

python3 "$ROOT/tests/build_synthetic_gguf.py" \
    --out "$TMP/models/DeepSeek4-KV-MoE.gguf" \
    --arch deepseek4 --name 'DeepSeek4-KV-MoE' \
    --layers 20 --hkv 1 --kl 512 --vl 512 --embd 3072 --ff 1536 \
    --experts 64 --exp-used 8 --exp-ff 1536 --ctx-train 196608 \
    --tokenizer-pre deepseek-v3 \
    --tensor 'blk.0.ffn_down_exps.weight:40000000000:138'
truncate -s 64G "$TMP/models/DeepSeek4-KV-MoE.gguf"

if ! out_dsv4=$(PATH="$TMP/bin:$PATH" LLAMA_SERVER="$TMP/llama-server" \
    LLM_CONFIG="$TMP/empty.conf" LLM_ASSUME_YES=1 LLM_SERVER_UPDATE_CHECKED=1 \
    LLM_CACHE_DIR="$TMP/cache-kv-dsv4" LLM_MODEL_DIR="$TMP/models" \
    "$GO_BIN" --dry-run --server-bin "$TMP/llama-server" \
    --ram-budget 128000 --cgroup-headroom 0 \
    --ctx-size 196608 --kv-quality mid "$TMP/models/DeepSeek4-KV-MoE.gguf" 2>&1); then
    echo "DeepSeek4 GPU-KV dry-run failed"
    echo "$out_dsv4"
    exit 1
fi
if [[ "$out_dsv4" == *"--no-kv-offload"* ]]; then
    echo "DeepSeek4 must keep KV on GPU so Flash Attention remains available"
    echo "$out_dsv4"
    exit 1
fi

if ! out_cpu=$(PATH="$TMP/bin:$PATH" LLAMA_SERVER="$TMP/ik-llama-server" \
    LLM_CONFIG="$TMP/empty.conf" \
    LLM_ASSUME_YES=1 LLM_SERVER_UPDATE_CHECKED=1 \
    LLM_CACHE_DIR="$TMP/cache-kv-cpu" LLM_MODEL_DIR="$TMP/models" \
    "$GO_BIN" --dry-run --server-bin "$TMP/ik-llama-server" \
    --ram-budget 128000 --cgroup-headroom 0 --ctx-size 196608 --kv-quality mid --kv-placement cpu \
    "$TMP/models/KV-Heavy-MoE.gguf" 2>&1); then
    echo "KV-heavy MoE CPU-KV dry-run failed"
    echo "$out_cpu"
    exit 1
fi

if [[ "$out_cpu" != *"--no-kv-offload"* ]]; then
    echo "expected explicit CPU KV placement to pass --no-kv-offload"
    echo "$out_cpu"
    exit 1
fi

if [[ "$out_cpu" == *"GPU KV reserve first"* ]]; then
    echo "CPU KV placement must not reserve GPU KV"
    echo "$out_cpu"
    exit 1
fi

printf 'LLM_KV_PLACEMENT="cpu"\n' > "$TMP/kv-placement.conf"
if ! out_settings=$(PATH="$TMP/bin:$PATH" LLAMA_SERVER="$TMP/ik-llama-server" \
    LLM_CONFIG="$TMP/kv-placement.conf" LLM_ASSUME_YES=1 LLM_SERVER_UPDATE_CHECKED=1 \
    LLM_CACHE_DIR="$TMP/cache-kv-settings" LLM_MODEL_DIR="$TMP/models" \
    "$GO_BIN" --dry-run --server-bin "$TMP/ik-llama-server" \
    --ram-budget 128000 --cgroup-headroom 0 --ctx-size 196608 --kv-quality mid "$TMP/models/KV-Heavy-MoE.gguf" 2>&1); then
    echo "KV-heavy MoE settings dry-run failed"
    echo "$out_settings"
    exit 1
fi

if [[ "$out_settings" != *"--no-kv-offload"* ]]; then
    echo "expected LLM_KV_PLACEMENT setting to apply CPU KV placement"
    echo "$out_settings"
    exit 1
fi

echo "MoE placement regression: shared experts, mmap path, and KV-first placement covered"
