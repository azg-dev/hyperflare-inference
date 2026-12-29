# Build lock and on-box kit

**Locked 2026-12-29.** Source-only: no model weights, no prepared cores, no releases, nothing built or run.

The port is only as good as the exact stack it was measured on. Upstream ships no lock file and points its build at two moving git branches, so this directory holds the pins and the scripts that enforce them.

## Files

| File | What it does | Touches the network |
| --- | --- | --- |
| `pins.json` | The lock: engine, recipes, FlashInfer and the provenance base, each with commit and git tree hash, plus the two known floating dependencies. | no |
| `scripts/verify-pins.sh` | Asserts every pinned commit still resolves to the pinned tree; reports branch heads as drift warnings. Exit 1 on a moved pin. | GitHub API, read only |
| `scripts/fetch-pins.sh` | Fetches exactly those commits into `src/` and verifies each tree hash after checkout. | source downloads only |
| `scripts/preflight-5090.sh` | Read-only box report: GPU, compute capability, negotiated PCIe link, power cap, host RAM, swap, disk, CUDA/torch/triton. Prints JSON. | no |
| `scripts/staging-budget.py` | Turns the VRAM budget into staging pages and remaining KV, per context length, so the fit question gets answered before a run. | no |

## Apply the lock before any build

```bash
scripts/verify-pins.sh          # pins still valid, and how far the branches drifted
scripts/fetch-pins.sh           # source at exactly the pinned commits
```

Then substitute the two floating dependencies when building the recipes environment: `ignition` must resolve to the staged-engine commit in `pins.json`, not to the `kv-staging` branch, and `flashinfer-python` must resolve to `040a51d9`, not to `main`. Record the resolved environment (`uv pip freeze`, or the exported core's build metadata) next to the run log, because that record is the only thing that makes a later comparison meaningful.

## Gates, in order

1. `verify-pins.sh` exits 0.
2. `preflight-5090.sh` reports compute capability 12.0, swap at 0, and the negotiated PCIe generation and width.
3. The SM120 staging CUDA tests from the pinned recipes tree pass on the 5090 (`tests/components/test_staged_history_cuda.py`, `tests/components/test_selected_row_staging_cuda.py`; upstream reports 12/12 with bit-exact parity on SM120).
4. `staging-budget.py` with the real `bytes_per_page` from the pinned recipe shows a staging arena that leaves usable device KV at the target concurrency.
5. Only then export a core and A/B staged against unstaged on the same workload.

## Decision bar for the A/B

Correct outputs and no missing requests; better worst-client TTFT under spill across paired repetitions; no more than 5% regression with no spill; no guest swap and no OOM. Report the context and concurrency ceiling actually reached, even when it is below the 96 GB reference run.

## Still unverified

- No RTX 5090 result exists from anyone, including upstream: every published number is one 96 GB RTX PRO 6000 at 300 W.
- `bytes_per_page` for the target checkpoint has not been read on this side; the budget script needs it as an input.
- The staging alignment (`--align-pages`) comes from the mapping granularity and plane unit sizes at export time; the default of 1 is a lower bound on the arena, not a measurement.
- Static review only. No dependency install, model download, core export, server start, or benchmark has been performed for this port.
