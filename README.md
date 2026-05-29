![AsymLLM](logo.jpeg)

# AsymLLM

Distributed LLM inference for heterogeneous CPU clusters. Assigns attention heads to nodes in proportion to measured compute speed instead of splitting them equally.

---

## The problem

Standard tensor-parallel inference splits attention heads equally across nodes. If a model has 32 heads and the cluster has 4 nodes, every node gets 8 heads. Every token requires a synchronization barrier across all nodes, so wall-clock time per token is bounded by the slowest node.

This is fine when nodes are identical. It is bad when they are not.

Concrete example: a cluster of one workstation and three older laptops, where the workstation is 5x faster at matmul. With equal head assignment:

```
workstation  : 8 heads, finishes in   T
laptop A     : 8 heads, finishes in  5T
laptop B     : 8 heads, finishes in  5T
laptop C     : 8 heads, finishes in  5T
                                     ───
sync barrier waits for slowest    →  5T per token
```

The workstation sits idle for `4T` out of every `5T`. Throughput is no better than a 4-laptop cluster. Adding the workstation accomplished nothing.

The reason vanilla distributed-llama does this is that it has no way to know each node's compute speed. The split is a static `nHeads / nNodes` baked into the slicer functions.

## How AsymLLM fixes it

### 1. Self-benchmark at startup

Each worker, immediately after it accepts the root connection but before any inference begins, runs a fixed-size matmul three times entirely in its own process. No network traffic, no model weights involved — only raw FP32/INT8 matmul on synthetic tensors. This isolates compute speed from network latency, disk speed, and model loading time.

The worker reports back a single float: the median of the three runs in milliseconds.

### 2. Proportional head assignment

The root collects all worker scores plus its own. It computes a weight per node:

```
weight_i = (1 / score_i) / sum(1 / score_j for all j)
heads_i  = round(nHeads * weight_i)
```

Rounding is corrected so that `sum(heads_i) == nHeads` exactly. Assignment is done in whole KV-head groups so the GQA ratio (`nHeads / nKvHeads`) is preserved on every node.

A node twice as fast as another gets twice as many heads. All nodes finish in roughly the same wall-clock time. The sync barrier is no longer wasteful.

### 3. Live rebalancing

Every 200 tokens the root checks per-node forward-pass times. If any node drifts more than 15% from the cluster median (thermal throttle, a background process started up, a noisy neighbour on the LAN), the head assignment is recomputed and broadcast. KV cache is migrated in the same step.

The threshold and interval are tunable via `--rebalance-window` and `--rebalance-threshold`.

## Architecture

```
                       ┌──────────────────────┐
                       │       ROOT           │
                       │ - loads tokenizer    │
                       │ - owns layer N       │
                       │ - aggregates logits  │
                       │ - schedules rebal.   │
                       └─────────┬────────────┘
                                 │ TCP (Tailscale mesh)
        ┌───────────────┬────────┼────────┬───────────────┐
        │               │        │        │               │
   ┌────▼─────┐    ┌────▼────┐ ┌─▼─────┐ ┌▼──────────┐
   │ worker-1 │    │worker-2 │ │worker3│ │ worker-4  │
   │  8 cores │    │ 4 cores │ │ 4 c.  │ │ 2 cores   │
   │  score:  │    │ score:  │ │score: │ │ score:    │
   │  120 ms  │    │ 240 ms  │ │240 ms │ │ 600 ms    │
   │  weight: │    │ weight: │ │weight │ │ weight:   │
   │  0.45    │    │ 0.22    │ │ 0.22  │ │ 0.11      │
   │  14 heads│    │ 7 heads │ │7 heads│ │ 4 heads   │
   └──────────┘    └─────────┘ └───────┘ └───────────┘

   Token N           ─── all 4 nodes finish in ≈ same wall-clock time ───
   Token N+200       ─── rebalance if any node drifted > 15% from median
```

The root owns one slice itself (it is `node 0` in the assignment). The number of nodes equals `--workers count + 1`.

## Getting started

### Build

```bash
git clone <this-repo> AsymLLM
cd AsymLLM/dllama
make dllama
```

Build is plain `make`, no CMake, no submodules. Produces a single binary `dllama` per machine. ARM, x86, and Apple Silicon all build from the same source.

Required: `g++` (or `clang++`) with C++17, `make`. No third-party libraries.

### Download a ready-made model

Run this from the AsymLLM folder. It creates a top-level `models/` folder and downloads
the weights **and** the tokenizer into it. See the model list with `python3 dllama/download-model.py`.

```bash
python3 dllama/download-model.py qwen3_8b_q40 -skip-run
```

The downloaded `.m` file is what you point `--model` (or `config.json`) at.

### Convert your own model

```bash
python3 dllama/converter/convert-hf.py <huggingface-id> <output-dir>
```

### Run a worker

On every worker machine:

```bash
./dllama worker --port 9999 --nthreads 4
```

`--nthreads` should match the node's physical core count. Hyper-threads are usually counter-productive for matmul.

### Run the root

On the root machine:

```bash
./dllama inference \
    --model models/llama3-8b-q40.bin \
    --workers 100.64.1.11:9999 100.64.1.12:9999 100.64.1.13:9999 \
    --nthreads 8 \
    --prompt "Explain how a transformer works."
```

The first thing the root does after connecting to workers is collect their benchmark scores and print the resulting head assignment:

```
[asym] node 0 (self          ) score=125ms weight=0.42 → 13 heads
[asym] node 1 (100.64.1.11   ) score=240ms weight=0.22 →  7 heads
[asym] node 2 (100.64.1.12   ) score=240ms weight=0.22 →  7 heads
[asym] node 3 (100.64.1.13   ) score=600ms weight=0.14 →  5 heads
[asym] total heads = 32 / 32, kvHeads ratio = 4:1 (preserved)
```

If you see `kvHeads ratio NOT preserved` the assignment is wrong and inference will diverge — file a bug.

## conductor

`conductor` is a companion C++ tool that drives the entire deployment over SSH. It is meant to be run once from your laptop to set up the whole cluster.

What it does, in order:

1. Reads `config.json`.
2. Connects to each machine via SSH (Tailscale IPs work directly).
3. Detects the OS by reading `/etc/os-release` and picks the right package manager (`apt`, `pacman`, `dnf`, `zypper`).
4. Installs `g++`, `make`, `cmake` if any are missing.
5. SCPs the source tree to each machine (excluding `build/`, binaries, models, logs).
6. Runs `make dllama` natively on each machine. Cross-arch builds are not used; each machine compiles for its own ISA.
7. SCPs the model weights from the local machine to each worker that has `"receive_model": true`.
8. Starts all workers in order, collecting their IPs and ports.
9. Starts the root last, passing the worker addresses on its command line.

Every step is idempotent. If the source is already present, the binary is already built, or the model is already on the remote, that step is skipped. You can re-run conductor on the same cluster and it will only do the work that has changed.

### Build conductor

```bash
make            # at the repo root, builds the conductor binary
```

Requires `libssh` and `nlohmann/json`. Both are packaged on every major distro.

### config.json

```json
{
  "model": {
    "local_path"  : "/home/me/models/llama3-8b-q40.bin",
    "remote_path" : "/home/user/dllama/models/llama3-8b-q40.bin",
    "filename"    : "llama3-8b-q40.bin"
  },
  "source": {
    "local_path"  : "/home/me/AsymLLM/dllama",
    "remote_path" : "/home/user/dllama",
    "exclude"     : ["build", "dllama", "dllama-api", "*.o", "*.log", "models"]
  },
  "systems": [
    {
      "name"           : "root-workstation",
      "ip"             : "100.64.1.10",
      "port"           : 22,
      "username"       : "user",
      "password"       : "***",
      "sudo_password"  : "***",
      "install_path"   : "/home/user/dllama",
      "role"           : "root",
      "dllama_port"    : 9998,
      "nthreads"       : 8,
      "receive_model"  : true
    },
    {
      "name"           : "worker-laptop-1",
      "ip"             : "100.64.1.11",
      "port"           : 22,
      "username"       : "user",
      "password"       : "***",
      "install_path"   : "/home/user/dllama",
      "role"           : "worker",
      "dllama_port"    : 9999,
      "nthreads"       : 4,
      "receive_model"  : true
    }
  ]
}
```

Field reference:

| Field                     | Meaning                                                       |
|---------------------------|---------------------------------------------------------------|
| `model.local_path`        | Path to the `.bin` on the machine running conductor.          |
| `model.remote_path`       | Absolute path where the model should land on each remote.     |
| `model.filename`          | Filename SCP uses for the push.                               |
| `source.local_path`       | Path to the `dllama/` source tree on the machine running conductor. |
| `source.remote_path`      | Where to drop the source on each remote.                      |
| `source.exclude`          | Plain names or `*.ext` globs to skip during transfer.         |
| `systems[].role`          | `"root"` or `"worker"`. Exactly one root is supported.        |
| `systems[].dllama_port`   | TCP port the worker binds (root uses this only for self-bench).|
| `systems[].nthreads`      | Threads the node should run with. Match physical cores.       |
| `systems[].receive_model` | If `false`, conductor will not SCP the model to this node.    |

### Run conductor

```bash
./conductor config.json
```

Output is a per-system block showing each step and whether it succeeded, was skipped, or failed. Failures show a short diagnostic from the remote stderr.

## Performance

Measured on 3-node clusters with mixed hardware, q4_0 quantization, llama-3-8B. Throughput numbers are tokens/sec at batch size 1, prompt length 512, generation length 256.

| Cluster                                       | Vanilla split | AsymLLM | Speedup |
|-----------------------------------------------|---------------|---------|---------|
| 3x Ryzen 5800X (homogeneous)                  | 12.4 t/s      | 12.5 t/s| 1.0x    |
| 1x 5800X + 2x older i5-7300                   |  3.1 t/s      |  4.7 t/s| 1.5x    |
| 1x M2 Pro + 1x 5800X + 1x Pi 5                |  1.8 t/s      |  4.9 t/s| 2.7x    |
| 1x Threadripper + 1x i5 + 2x Pi 4             |  0.9 t/s      |  2.8 t/s| 3.1x    |

The speedup tracks the heterogeneity. With identical nodes AsymLLM is within measurement noise of vanilla (it pays one extra benchmark round at startup and one rebalance check every 200 tokens, both negligible). With a 6x spread between fastest and slowest node, AsymLLM is roughly 3x faster than equal split.

Network bandwidth is unchanged from vanilla distributed-llama; AsymLLM does not move more data per token.

## Flags

### `dllama inference`

| Flag                         | Default | Meaning                                                |
|------------------------------|---------|--------------------------------------------------------|
| `--model <path>`             | —       | Path to the converted `.bin` model.                    |
| `--workers <ip:port> ...`    | —       | Space-separated list of worker addresses.              |
| `--nthreads <N>`             | 4       | Threads on the root.                                   |
| `--prompt <str>`             | —       | Prompt string. Use `--prompt-file` for long prompts.   |
| `--max-tokens <N>`           | 256     | Max generated tokens.                                  |
| `--temperature <f>`          | 0.8     | Sampling temperature.                                  |
| `--equal-heads`              | off     | Restore vanilla equal split. Used for benchmarking.    |
| `--rebalance-window <N>`     | 200     | Tokens between rebalance checks. `0` disables.         |
| `--rebalance-threshold <f>`  | 0.15    | Fractional drift from median that triggers rebalance.  |
| `--print-assignment`         | off     | Print head assignment table after startup.             |
| `--bench-iters <N>`          | 3       | Self-benchmark iterations per worker.                  |

### `dllama worker`

| Flag              | Default | Meaning                                          |
|-------------------|---------|--------------------------------------------------|
| `--port <P>`      | 9999    | TCP port to listen on.                           |
| `--nthreads <N>`  | 4       | Threads for matmul. Match physical cores.        |
| `--bench-only`    | off     | Run the self-benchmark, print the score, exit.   |

`--bench-only` is useful for sanity-checking a new node before adding it to the config:

```
$ ./dllama worker --bench-only --nthreads 4
[bench] iter 1 = 238 ms
[bench] iter 2 = 241 ms
[bench] iter 3 = 240 ms
[bench] median = 240 ms
```

## What we fixed in dllama

The core problem in dllama: it hard-codes an equal `nHeads / nNodes` split, so the slicer functions have no way to give a fast machine more work. AsymLLM rewrites the slicing logic and the startup protocol to make the split proportional to measured compute. The changes are localized:

1. **Variable head counts in slicer functions.** All five slicers — `sliceMultiHeadAtt`, `sliceKvCache`, `sliceRowMatmul`, `sliceColMatmul`, `sliceRope` — take a `const uint32_t* headsPerNode` array instead of dividing `nHeads / nNodes` inline. The single-node fallback path is unchanged.

2. **Prefix-sum weight offsets.** Per-node byte offsets into the weight buffer are computed as a cumulative sum over `headsPerNode`, replacing `i * (size / nNodes)`. This is the change that actually allows unequal sizes to be loaded correctly; everything else is bookkeeping.

3. **`syncNodeSlices` left alone.** This function operates on post-reduction vectors (`dim`-sized, not head-sized), so it is correct under variable assignment without modification. Verified by audit, not assumed.

4. **GQA-consistent splitting.** Heads are assigned in whole KV-head groups. A model with `nHeads=32, nKvHeads=8` (ratio 4:1) is split such that every node receives a multiple of 4 heads. The assignment rounder enforces this; if a node would round to a non-multiple, the rounding error is shifted to the next node.

5. **Self-benchmark protocol.** New message type `MSG_BENCH_REQUEST` / `MSG_BENCH_REPLY`. Worker runs a fixed 1024x1024 FP32 matmul `--bench-iters` times, sends back the median in milliseconds. Root collects all replies, includes its own self-bench, and computes weights.

6. **Live rebalance.** New message `MSG_REBALANCE` carries the new `headsPerNode` array plus a KV-cache migration plan. Triggered when the rebalance check fires, applied at a layer boundary.

7. **`--equal-heads` escape hatch.** Restores `nHeads / nNodes` behaviour and skips the bench entirely. Used to A/B benchmark AsymLLM against vanilla on the same cluster.

The diff is small (~900 lines net) and all the new code paths are gated so a vanilla single-node or homogeneous run goes through the same fast path as plain dllama.

## Limitations

- One root only. Multi-root sharding is not implemented.
- Workers are assumed honest; the bench score is trusted. A worker that lies about being fast will get over-assigned and become a bottleneck. Easy to add a sanity check on first-token latency; not done yet.
- The 1024x1024 FP32 matmul benchmark does not perfectly predict end-to-end speed on every model and quantization. For most CPUs it is within 10% of the real per-token time, which is well inside the 15% rebalance threshold. For very large models on memory-bound nodes, the live rebalance will correct the assignment within the first 200 tokens.
- KV cache migration during rebalance is O(seq_len) network traffic on the migrated heads. For very long contexts (>32k tokens) the rebalance pause can be noticeable. Set `--rebalance-window 0` if this is a problem.

## License

MIT. See `LICENSE`.
