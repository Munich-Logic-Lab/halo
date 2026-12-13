#!/usr/bin/env python3
"""Reproducible builder for the clean 1-epoch SFT v5 dataset (`mc-sft-verified-mix-v5`).

Combines:
  - Real Paper gameplay rows (2,204) + clean audited QA rows (715 train / 20 val) from v3
  - 18 live-Paper verified `portal_frame_drill` episodes (16 train = 272 rows / 2 val = 34 rows)
  - ZERO templated synthetic rows
  - Uniform 15-tool `TOOL_SCHEMAS` JSON string
  - Places a 17th-turn `portal_frame_drill` row last in `train.jsonl` so `sft_row_check.py`
    directly verifies our longest portal target against Halo's tokenizer & loss masking.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mcgame.actions import TOOL_SCHEMAS


def main() -> None:
    parser = argparse.ArgumentParser(description="Build clean SFT v5 dataset mix.")
    parser.add_argument("--portal-weight", type=int, default=1, help="Total exposures per training portal row.")
    parser.add_argument(
        "--base-mix",
        type=Path,
        default=Path("/tmp/mc-sft-knowledge-mix-v3/train.jsonl"),
        help="Path to the non-portal gameplay+QA train.jsonl mix.",
    )
    parser.add_argument(
        "--demo-dir",
        type=Path,
        default=Path("competition/minecraft/runs/verified-portal-demos-2026-12-13"),
        help="Directory containing verified_portal_demos.jsonl and stats outputs.",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/mc-sft-verified-mix-v5"))
    parser.add_argument("--stats-name", type=str, default="mix_v5_stats.json")
    args = parser.parse_args()
    assert args.portal_weight >= 1, "--portal-weight must be >= 1"
    if not args.base_mix.exists():
        raise FileNotFoundError(
            f"Base mix not found at {args.base_mix}. Pass --base-mix <path/to/train.jsonl>."
        )

    demo_dir = args.demo_dir
    portal_rows = [json.loads(line) for line in (demo_dir / "verified_portal_demos.jsonl").open()]
    seeds = sorted({r["seed"] for r in portal_rows})
    biomes = Counter()
    for r in portal_rows:
        if r["step"] == 0:
            m = re.search(r"in overworld \(([^)]+)\)", r["prompt"][1]["content"])
            biomes[m.group(1) if m else "unknown"] += 1

    v3_train = [json.loads(line) for line in args.base_mix.open()]
    tools_15 = json.dumps(TOOL_SCHEMAS)

    gameplay_rows = []
    qa_rows = []
    for r in v3_train:
        r["tools"] = tools_15
        if r.get("task") == "minecraft_qa":
            qa_rows.append(r)
        else:
            assert int(r["seed"]) < 1_000_000, f"Test seed in v3 gameplay: {r['seed']}"
            gameplay_rows.append(r)

    val_portal_seeds = set(seeds[-2:])
    train_portal = [r for r in portal_rows if r["seed"] not in val_portal_seeds]
    val_portal = [r for r in portal_rows if r["seed"] in val_portal_seeds]

    rng = random.Random(42)
    qa_shuffled = list(qa_rows)
    rng.shuffle(qa_shuffled)
    val_qa = qa_shuffled[:20]
    train_qa = qa_shuffled[20:]

    # Replicate training portal rows to exact `portal_weight` total exposures (no dedup).
    weighted_portal = [dict(r) for _ in range(args.portal_weight) for r in train_portal]
    # Keep a 17th-turn (step=16) portal_frame_drill row at index -1 for sft_row_check.py
    portal_check_idx = next(i for i, r in enumerate(weighted_portal) if r["step"] == 16)
    portal_check_row = weighted_portal[portal_check_idx]
    rest_portal = [r for i, r in enumerate(weighted_portal) if i != portal_check_idx]

    train_all = gameplay_rows + train_qa + rest_portal
    rng.shuffle(train_all)
    train_all.append(portal_check_row)
    val_all = val_qa + val_portal

    # Verify exact portal multiplicity (no dedup cancelled weighting)
    portal_counts = Counter(
        (r["seed"], r["step"]) for r in train_all if r.get("task") == "portal_frame_drill"
    )
    assert len(portal_counts) == len(train_portal), f"Expected {len(train_portal)} unique portal rows"
    assert set(portal_counts.values()) == {args.portal_weight}, f"Unexpected multiplicities: {set(portal_counts.values())}"

    # Verify ZERO (task, seed) overlap on non-QA rows between train and val
    train_ts = {(r["task"], r["seed"]) for r in train_all if r["task"] != "minecraft_qa"}
    val_ts = {(r["task"], r["seed"]) for r in val_all if r["task"] != "minecraft_qa"}
    assert not (train_ts & val_ts), f"Train/val overlap: {train_ts & val_ts}"

    # Verify ZERO exact QA overlap against mc-qa-heldout-50.json and mc-qa-100.json
    held50 = json.loads(open("competition/minecraft/runs/mc-qa-heldout-50/mc-qa-heldout-50.json").read())
    dev100 = json.loads(open("competition/minecraft/runs/sft-knowledge-qa-100__2026-12-11/mc-qa-100.json").read())
    eval_qs = {q["question"].strip().lower() for q in held50["rubric_30"] + dev100["rubric_30"] + dev100["held_out_70"]}
    for r in train_qa:
        for m in r["prompt"]:
            if m["role"] == "user":
                assert m["content"].strip().lower() not in eval_qs, f"QA leak: {m['content'][:80]}"

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "train.jsonl").open("w") as f:
        for r in train_all:
            f.write(json.dumps(r) + "\n")
    with (out_dir / "test.jsonl").open("w") as f:
        for r in val_all:
            f.write(json.dumps(r) + "\n")

    hashes = {
        name: hashlib.sha256((out_dir / name).read_bytes()).hexdigest()
        for name in ("train.jsonl", "test.jsonl")
    }
    stats = {
        "builder": "competition/minecraft/halo_env/build_verified_mix_v5.py",
        "portal_weight": args.portal_weight,
        "base_checkpoint": "/vol/checkpoints/sft-v2-merged",
        "sft_seed": 42,
        "sft_learning_rate": 2e-5,
        "train_total": len(train_all),
        "train_gameplay": len(gameplay_rows),
        "train_qa": len(train_qa),
        "train_verified_portal_unique": len(train_portal),
        "train_verified_portal_weighted": len(weighted_portal),
        "train_verified_portal_multiplicity_verified": args.portal_weight,
        "train_verified_portal_episodes": len(seeds) - len(val_portal_seeds),
        "train_templated_synthetic": 0,
        "val_total": len(val_all),
        "val_qa": len(val_qa),
        "val_verified_portal": len(val_portal),
        "val_verified_portal_seeds": sorted(val_portal_seeds),
        "portal_biomes": dict(biomes),
        "portal_axis_limitation": "All 18 collected verified portal_frame_drill demos align along the Z axis (Mineflayer place() consistently chose spawnX+1 as the pedestal spot).",
        "zero_train_val_task_seed_overlap": True,
        "zero_exact_eval_qa_leak": True,
        "tools_count": 15,
        "sha256": hashes,
    }
    (out_dir / "mix_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    (demo_dir / args.stats_name).write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
