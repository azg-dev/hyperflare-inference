#!/usr/bin/env python3
"""Staging-arena budget for a fixed VRAM budget (RTX 5090, 32 GB).

Pure arithmetic: no model download, no CUDA, no torch. Everything it needs is
either a CLI flag or a constant read from the pinned recipes source.

Model of the cost, as the pinned recipe implements it
(hyperflare_recipes/recipes/mistral5/bootstrap.py, _history_staging_range):
  * a logical KV page covers PAGE_TOKENS = 64 tokens;
  * bytes_per_page is the summed footprint of one page across every cached
    plane (hyperflare_recipes/recipes/mistral5/pool.py: page_bytes);
  * the staging arena holds one context of pages, rounded up to the mapping
    alignment, placed above the admissible device-page extent;
  * admissible device pages are capped below the staging range, so staging
    VRAM comes out of the KV budget rather than sitting on top of it.

Get bytes_per_page from the pinned recipe on the box that has the config:
    python -c "from hyperflare_recipes.recipes.mistral5.pool import page_bytes; ..."
or from the export log, which prints the per-page footprint it planned with.
"""
import argparse, math

PAGE_TOKENS = 64  # hyperflare_recipes/recipes/mistral5/pool.py


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vram-gib", type=float, required=True,
                    help="usable VRAM for the guest, not the card's sticker size (32 GB card usually shows ~31.x)")
    ap.add_argument("--reserve-gib", type=float, required=True,
                    help="VRAM the run needs outside KV: resident weights, graph workspaces, indexer planes")
    ap.add_argument("--bytes-per-page", type=int, required=True,
                    help="bytes of one 64-token logical page across all cached planes")
    ap.add_argument("--align-pages", type=int, default=1,
                    help="staging range alignment in pages (lcm of granularity and plane units); 1 if unknown")
    ap.add_argument("--contexts", default="32768,65536,131072,262144,524288,1048576",
                    help="comma-separated per-request context lengths to budget")
    ap.add_argument("--concurrency", default="1,2,4,8", help="comma-separated concurrency levels")
    args = ap.parse_args()

    gib = 1024 ** 3
    budget = int((args.vram_gib - args.reserve_gib) * gib)
    if budget <= 0:
        print(f"reserve {args.reserve_gib} GiB already exceeds {args.vram_gib} GiB: no room for KV at all")
        return 1
    per_page_gib = args.bytes_per_page / gib
    align = max(1, args.align_pages)
    print(f"VRAM {args.vram_gib} GiB - reserve {args.reserve_gib} GiB = {budget / gib:.2f} GiB for KV")
    print(f"one page = {PAGE_TOKENS} tokens = "
          f"{per_page_gib * 1024:.3f} MiB; staging alignment {align} pages\n")
    print(f"{'context':>9} {'ctx pages':>10} {'stage pages':>12} {'stage GiB':>10} "
          f"{'KV pages left':>14} {'KV tok left':>12} {'max conc':>9}")
    for ctx in [int(c) for c in args.contexts.split(",") if c.strip()]:
        ctx_pages = math.ceil(ctx / PAGE_TOKENS)
        stage_pages = math.ceil(ctx_pages / align) * align
        stage_bytes = stage_pages * args.bytes_per_page
        left = budget - stage_bytes
        if left <= 0:
            print(f"{ctx:>9} {ctx_pages:>10} {stage_pages:>12} {stage_bytes / gib:>10.2f} "
                  f"{'none':>14} {'0':>12} {'0':>9}")
            continue
        kv_pages = left // args.bytes_per_page
        max_conc = kv_pages // ctx_pages if ctx_pages else 0
        print(f"{ctx:>9} {ctx_pages:>10} {stage_pages:>12} {stage_bytes / gib:>10.2f} "
              f"{kv_pages:>14} {kv_pages * PAGE_TOKENS:>12} {max_conc:>9}")
    print("\nReading it: 'max conc' is how many full-context requests fit in device KV once the staging")
    print("arena is reserved. Anything beyond that spills to host RAM, which is the case staging exists")
    print("to make fast. Compare the same table with staging disabled: that run pays no staging VRAM")
    print("but reads spilled history across PCIe per query, which is what the A/B measures.")
    print(f"\nconcurrency levels to test: {args.concurrency}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
