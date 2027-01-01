# Seppia Turing

**Local LLM inference for NVIDIA Turing GPUs with compute capability 7.5 (SM75).** This community fork of [Seppia](https://github.com/sfumato-ai/seppia) runs Qwen4-35B-A3B on a Dell G5 5590 with a 6 GB RTX 2060 by sharing expert computation between the GPU and CPU.

For **RTX 30, 40 or 50 series**, use [upstream Seppia](https://github.com/sfumato-ai/seppia). This fork builds native SM75 code only. The RTX 2060 is the tested device. Other SM75 cards may need different memory and worker settings.

## Quick start on Windows

The tested laptop has an i7-9750H, 64 GB of system RAM and an NVMe SSD. The 6 GB figure covers GPU memory only. In the tested Q5_K_M configuration, experts occupied about 22.5 GiB of pinned host RAM and the memory-mapped PLE table spanned another 14.3 GiB. Hybrid decode requires AVX2, FMA and F16C.

Use x64 Developer PowerShell for Visual Studio 2022 with the Windows SDK, CUDA Toolkit 12.8 or 12.9, CMake 3.28+, Ninja, Git and Node.js 24. Build from this branch. Upstream installers fetch a different binary.

```powershell
git clone --branch turing --recurse-submodules https://github.com/nagaozen/seppia-turing.git
Set-Location seppia-turing
node .\tools\build_sm75.mjs --check-kquant --check-spill --check-memory
```

The first build can take several hours. After the checks pass, point `$model` at your local GGUF. The launcher prints the memory plan before loading weights.

```powershell
$model = 'C:\Models\gguf\nokeepai_Qwen4-35B-A3B-Unbound-Q5_K_M.gguf'
node .\tools\qwen4_sm75.mjs "$model" --plan-only
node .\tools\qwen4_sm75.mjs "$model" --serve
```

Open [the chat UI](http://127.0.0.1:18075) or connect an OpenAI-compatible client to `http://127.0.0.1:18075/v1` with model ID `qwen4-sm75`. The launcher binds to loopback and disables cache isolation. Use it with one trusted local client.

For FP32 CPU activations, stop the server and run the following command. The worker count, reserve and cache policy stay the same.

```powershell
node .\tools\qwen4_sm75.mjs "$model" --serve-fp32
```

## What changed for Turing

| Component | Behavior in the Dell launcher |
|---|---|
| GPU prefill | Native Q5_K, Q6_K and Q8_0 MoE projections handle the tested mixed GGUF without the BF16 dequantization fallback. Prefill uses 256-token chunks. |
| Hybrid decode | The GPU runs resident experts. Six CPU workers compute misses directly from host weights using AVX2. Q5_K and Q6_K use Q8_K activations by default. Q8_0 retains FP32 activations. |
| Expert cache | Retain mode keeps resident experts across the prefill-to-decode transition and skips the extra warmup copy. The GPU reserve is 512 MiB. |
| Windows memory | The planner checks physical RAM and commit headroom before pinning. PLE uses memory-mapped weights and dynamically sized staging buffers. |
| Context | Elastic INT8 KV, 2,048 tokens, one request at a time. Vision, drafting and CUDA graphs are disabled. |

These defaults belong to the [Dell launcher](tools/qwen4_sm75.mjs). The underlying CLI still supports manual tuning. See the [SM75 guide](docs/SM75.md) for CMake builds, memory checks, GPU-only comparisons and worker sweeps.

## Measured performance

One idle Dell ABBA run used four fresh servers in FP32, Q8_K, Q8_K, FP32 order. Each served three timed copy requests with 228 input and 128 generated tokens. Both configurations used six workers, a 512 MiB reserve and a 1,634 MiB expert cache. The harness verified full KV residency before and after every timed request.

| CPU activation | Median first text | Median decode | Pooled end-to-end |
|---|---:|---:|---:|
| FP32 | 2.414 s | 17.88 tok/s | 12.96 tok/s |
| Q8_K | 2.426 s | 22.53 tok/s | 15.91 tok/s |

Q8_K improved median decode by 26% and pooled throughput by 23% in this run. The greedy copies matched. Activation rounding can change other outputs. Background load affected repeat runs, and these timings predate the latest CUDA spill changes.

To reproduce the comparison, stop the interactive server and run the benchmark with the same model.

```powershell
node .\tools\tune_sm75.mjs "$model" abba idle
```

The harness writes `report.json` and per-server logs under `build/sm75/`. The label `idle` records the test condition. Close other GPU workloads yourself before measuring.

## CUDA audit status

The [CUDA 12.8 audit](https://github.com/nagaozen/seppia-turing/actions/runs/53094445978) inspected 18,026 kernel entries. [Four selected changes](https://github.com/nagaozen/seppia-turing/commit/7d0c32f1841d6a8256a48406005b650858d37dcd) cleared 12 of 15 hot register spills. We excluded a fifth change that introduced two new spills. Comparing the selected objects leaves three expected hot entries in attention prefill. A clean strict audit is still outstanding.

## Reference

[CLI](docs/CLI.md) · [Design](DESIGN.md) · [Modules](docs/MODULES.md) · [Performance](docs/PERF_ENGINEERING.md)

Shared documentation describes upstream capabilities too. For GPU support and build presets in this fork, follow this README and the [SM75 guide](docs/SM75.md).

## License
Licensed by **ScrapeGraphAI Inc.** under **[BUSL-1.1](LICENSE)**, converting to Apache-2.0 after 4 years; free under **$1M** revenue/funding. Commercial licenses at `>= $1M` or for hosted APIs: [enterprise@scrapegraphai.com](mailto:enterprise@scrapegraphai.com) · [Book a call](https://calendly.com/lorenzo-padoan-scrapegraphai/sfumato-ai-license) · [CONTRIBUTING.md](CONTRIBUTING.md) · [CLA.md](CLA.md).
