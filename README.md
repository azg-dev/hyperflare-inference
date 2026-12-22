# Hyperflare KV staging on RTX 5090

**Iteration 0 | 2026-12-22 | 5090 test pending**

The RTX 5090 already has a native Hyperflare target (GB202 / SM120). The work is to make the **two-part KV-staging patch** fit and pass on 32 GB of VRAM, then measure whether it improves worst-client time to first token (TTFT) when attention history spills into RAM. There is no 5090 performance claim yet. The Reddit benchmark's 96 GB RTX PRO 6000 is not a proxy for a 32 GB RTX 5090. Do not aim for eight million aggregate tokens out of the gate.

## Provenance and pins

| Component | Pin | Purpose |
| --- | --- | --- |
| [NVIDIA Hyperflare engine](https://github.com/NVIDIA/hyperflare-inference) | `e6ec8ebc0601c218cd01148a430903c5cbec4835` | Exact parent of the benchmark engine patch; do not substitute current main. |
| [Hiyazakite staged engine](https://github.com/hiyazakite/hyperflare-inference/commit/8abaf591a1b2a589366a212b8964594b8c88eb1d) | `8abaf591a1b2a589366a212b8964594b8c88eb1d` | Engine-side CUDA virtual-memory mapping, cache-budget reservation and ABI contract; no speedup by itself. |
| [Hiyazakite recipes](https://github.com/hiyazakite/hyperflare-recipes/commit/f8cc79b4c05bf235b807f18a16faa8eb3fc75e27) | `f8cc79b4c05bf235b807f18a16faa8eb3fc75e27` | Paired Mistral 5 / Qwen 3.8 copy and page-table logic. Recipe base: `e9c79ae373e193ab8a59cdbc861ba41e884e68f7`. |

[Original benchmark](https://www.reddit.com/r/BlackwellPerformance/s/HfPmCAbiRt) | [RTX 5090 specs](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5090/) | [CUDA capability](https://developer.nvidia.com/cuda-gpus) | [Official checkpoint](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | [Basalt community 5090 measurements](https://github.com/jesdga95/basalt/pull/3194)

The author measured 2,520 to 9,379 aggregate prefill tok/s at C8 × 950K and 737–810 s TTFT with staging, versus 2,844–3,016 s unstaged. This is one author-run workload at a 300 W limit. The recipe series also pins Mistral's sparse indexer planes in VRAM; hold that constant in a staged/unstaged control. Published community Basalt results establish a comparison lead, not equal-context evidence. Primary controls should use the same engine, model and recipe with staging off/on. An unstaged core is compatible with the staging-aware engine; do not load a staged core on an older engine that ignores the new contract field.

## What has to fit

The recipe copies host-backed history pages into reusable GPU storage, remaps the prefill page table for those copies, and leaves excess pages on the host if the arena fills. The Mistral recipe reserves a granularity-rounded arena sized for one context on a single rank. Check actual use: planner assignment is in row order, so staging saturation might hurt the last streams instead of helping them. Measure it directly, including under concurrent decode. Keep sparse-indexer planes and graph workspaces in the VRAM budget. Host RAM must hold host experts, KV and guest overhead; the Proxmox host's physical RAM is not the guest allocation. Even a lower-bound 95B × 4-bit dense weight payload is ~44.2 GiB before metadata and higher-precision tensors, so don't plan on an all-VRAM model. Read actual tensor groups and page sizes rather than budgeting from model parameter count.

## Static supply-chain verdict: source reference only

Both staged repos are Apache-2.0 forks, with no releases at review time. The engine staging delta adds no binary or dependency file; the tree contains small test fixtures, not a runnable model. The recipe delta switches `ignition` to a moving community branch and also inherits a moving FlashInfer `main` dependency. Build paths inherit container tags and installers that fetch third-party code; CI includes a remote Rust bootstrap piped to a shell and downloads a TLA+ JAR without a digest check in that step. Source inspection is not proof of safety. Do not use community prebuilt `.flare` cores as if they were weights-only: prepared cores can execute GPU code. Review exact dependency revisions, hash artifacts, build from pinned source, and export a fresh core from a reviewed official checkpoint in an isolated unprivileged guest. Do not enable inherited workflows or expose a server. No dependency install, model/core download, workflow run, or benchmark was performed for this checkpoint. The patch author records Claude-written Triton kernels that the upstream project's authorship rules disallow for contributions. Keep this downstream and do not open an upstream PR. No hub entry until vetting passes.

## One month, through 2027-01-22

| Checkpoint | Work and gate |
| --- | --- |
| Week 1: reproduce the build | Pin the engine, recipes, FlashInfer, PyTorch/Triton, CUDA driver/toolkit and checkpoint; record lockfiles/digests. Confirm 5090 passthrough, SM120, PCIe negotiated width/speed and guest free RAM. Run manifest/parsing and alignment tests, then a single-rank CUDA staging fixture. Ship a rollback path with staging off. |
| Week 2: qualify correctness and fit | Export matching cores with sparse indexer policy fixed; confirm the unstaged engine path, no-spill parity, spill parity and graph replay. Exercise stage overflow, mixed prefill/decode, cancellation, cache reuse and sleep/wake. Derive a no-swap budget and cap staging before tuning. A failed load, wrong output or stabilization that relies on swapping blocks scale-up. |
| Week 3: instrument and compare | Start at 32K/64K/128K per stream with C1/C2/C4, progressing to C8 only if budget and prior parity allow. Compare no spill, first spill and sustained spill. Record per-client TTFT p50/p95/max and spread, aggregate prefill, per-client and aggregate decode, preempts, completed requests, peak VRAM/RAM, host KV share and PCIe traffic. Keep quant, seed, prompts, power cap, output length (384 tokens), and prefix-cache state fixed. Randomize pair order and repeat at least three times; warm prefix reuse is a separate experiment. |
| Week 4: publish reproducible results | Cross-engine Basalt A/B only on a common model/quant and common workload; otherwise label it context only. Publish manifests, raw per-request metrics, failure modes, setup and rollback. Proposed decision bar: correct outputs and no missing requests, better worst-client spill TTFT across paired repetitions, no more than a 5% no-spill regression, no guest swap/OOM. Record the tested context/concurrency ceiling, even if lower than the Reddit run. |

Until a test runs on physical hardware or an equivalent passthrough guest, all throughput and capacity targets above are unverified.

---

## Original project README

<p align="center">
  <img src="docs/images/hyperflare.png" alt="Flare — ASCII wordmark above a supermassive solar flare" width="912">
</p>

> **Coding agents:** skip this README and read [AGENTS.md](AGENTS.md) directly.

Hyperflare is a local inference server for NVIDIA SM103/SM120/SM121 GPUs, built for
long conversations, coding agents, and repeated tool use. Its goal is to make
the memory, bandwidth, and compute in workstations and compact systems such
as DGX Spark go further, while keeping generation responsive.

This is a research prototype, and is made available via open-source to enable
technical collaboration and collect early feedback.

**Run a prepared model:** follow the [serving quickstart](QUICKSTART.md) for a
single machine or a cluster managed through Orbit. Serving requires no Python
or Ignition.

The design rests on a few principles:

- **Embrace the standard PyTorch ecosystem at build time; serve from Rust.**
  Ignition uses PyTorch, Transformers, and FlashInfer/b12x to load models,
  tune kernels, compile forwards, and capture CUDA graphs into a runtime core.
  Helios, the Rust runtime, serves that core without Python. Compilation and
  graph capture finish before serving.

- **Build on the model ecosystem.** Reuse canonical model implementations
  wherever their dataflow fits, and specialize the parts that need different
  layouts or execution. Model development keeps the tools and libraries that
  make the Python ecosystem productive.

- **Make memory and state explicit.** Plan buffers and execution capacities
  ahead of time. Treat conversation state—including recurrent state alongside
  KV caches—as a whole, so reuse, branching, and resuming preserve it correctly.

- **Keep the runtime small and shared.** Model recipes own model computation;
  the runtime owns scheduling, cache storage, and request handling. Core
  Ignition in this repository provides the recipe-free preparation library and
  CLI runner; official model recipes and reusable b12x model components live in
  [local-inference-lab/hyperflare-recipes](https://github.com/local-inference-lab/hyperflare-recipes).
  A focused hardware and kernel stack keeps those boundaries manageable.

[vLLM](https://docs.vllm.ai/en/latest/) covers a much broader range of models,
hardware, and deployment patterns. Hyperflare trades that breadth for a focused
serving contract around selected models and local workloads. Hyperflare is not, and
will never be, a replacement for production inference engines like vLLM.

Think of Hyperflare as a specialized option when its hardware and model coverage
fit your machine.

To prepare a core from a checkpoint, follow [model preparation](docs/model-preparation.md)
and the official model recipes in
[local-inference-lab/hyperflare-recipes](https://github.com/local-inference-lab/hyperflare-recipes).
For native Windows development and serving prebuilt model cores, follow
[Windows serving](docs/windows.md#build-and-test-on-windows).
See the [CLI guide](docs/cli-design.md) for configuration, the
[core principles](docs/core-principles.md) for the architectural boundary, and
[runtime core design](docs/runtime-core-design.md) and
[GPU prefix cache](docs/gpu-prefix-cache.md) for runtime architecture.

## Licensing and contributions

Hyperflare's project code is licensed under [Apache 2.0](LICENSE). Contributions
require the sign-off described in [CONTRIBUTING.md](CONTRIBUTING.md).
Third-party attributions are listed in [NOTICE](NOTICE); upstream terms remain
applicable to third-party code and assets.

The PyTorch-derived image resizing implementation in `helios/` retains the
[PyTorch BSD-style license](helios/licenses/PyTorch.txt), also distributed with
[Heliopause](heliopause/licenses/PyTorch.txt). The DeepSeek recipe assets in
[local-inference-lab/hyperflare-recipes](https://github.com/local-inference-lab/hyperflare-recipes)
retain their MIT license. The
`heliopause/LICENSE` and `heliopause/NOTICE` symlinks refer to the root files for
Python package distribution.

Upstream chat templates are fetched with the model checkpoints and annotated
locally using bundled insertion patches. Gemma uses pinned Google sources.
The custom Kimi segmented renderer is included as project code. Downloaded
model assets and exported model cores retain their upstream terms; see
[frontend preparation](docs/model-development.md#sampling-and-frontend-metadata).
