"""Dual-GPU (Kaggle T4 x2) and single-GPU subprocess launcher for Phase 1 runs.

Spawns one worker subprocess per requested GPU with ``CUDA_VISIBLE_DEVICES``
pinned per shard, splits seeds (or configs) evenly across shards, streams logs,
merges shard Parquet files into the root output directory, and preserves both
per-shard and merged ``run_meta.json`` files.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
from typing import Iterable

if os.environ.get("MPLBACKEND", "").startswith("module://"):
    os.environ["MPLBACKEND"] = "Agg"

import pyarrow as pa
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parent.parent


def _resolve_repo_path(path_str: str) -> Path:
    p = Path(path_str)
    if p.is_absolute() or p.exists():
        return p
    candidate = REPO_ROOT / p
    return candidate if candidate.exists() else p


def parse_gpus(gpus_arg: str) -> list[str]:
    """Parse comma-separated GPU IDs (e.g. '0,1' or '0')."""
    gpus = [g.strip() for g in gpus_arg.split(",") if g.strip() != ""]
    if not gpus:
        raise ValueError("--gpus must specify at least one GPU index (e.g. '0' or '0,1').")
    return gpus


def parse_seeds(seeds_arg: str) -> list[int]:
    """Parse seed specification like '0-49' or '0,1,2,3' into sorted unique ints."""
    seeds: list[int] = []
    for token in seeds_arg.split(","):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            parts = token.split("-", 1)
            start, end = int(parts[0]), int(parts[1])
            if end < start:
                raise ValueError(f"Invalid seed range '{token}': end < start.")
            seeds.extend(range(start, end + 1))
        else:
            seeds.append(int(token))
    if not seeds:
        raise ValueError("--seeds produced an empty seed list.")
    # Preserve order while deduplicating
    seen: set[int] = set()
    unique: list[int] = []
    for s in seeds:
        if s not in seen:
            seen.add(s)
            unique.append(s)
    return unique


def chunk_items(items: list, n_chunks: int) -> list[list]:
    """Split ``items`` into ``n_chunks`` balanced contiguous chunks."""
    if n_chunks <= 0:
        raise ValueError("n_chunks must be positive.")
    k, rem = divmod(len(items), n_chunks)
    chunks: list[list] = []
    idx = 0
    for i in range(n_chunks):
        size = k + (1 if i < rem else 0)
        chunks.append(items[idx : idx + size])
        idx += size
    return [c for c in chunks if len(c) > 0]


def _stream_pipe(pipe, prefix: str, log_lines: list[str]) -> None:
    try:
        for line in iter(pipe.readline, ""):
            text = line.rstrip("\r\n")
            log_lines.append(text)
            print(f"{prefix} {text}", flush=True)
    finally:
        pipe.close()


def build_shard_specs(
    *,
    gpus: list[str],
    seeds: list[int],
    configs: list[str],
    split_mode: str,
    script: str,
    python_exe: str,
    output_dir: Path,
    extra_args: list[str],
) -> list[dict]:
    """Construct shard execution specifications across GPUs."""
    shards: list[dict] = []

    effective_mode = split_mode
    if effective_mode == "auto":
        effective_mode = "configs" if len(configs) > 1 else "seeds"

    if effective_mode == "configs":
        if not configs:
            raise ValueError("split_mode='configs' requires at least one --config.")
        config_chunks = chunk_items(configs, len(gpus))
        for shard_idx, (gpu_id, cfg_list) in enumerate(zip(gpus, config_chunks)):
            for cfg_idx, cfg_path in enumerate(cfg_list):
                sub_idx = f"{shard_idx}_{cfg_idx}" if len(cfg_list) > 1 else f"{shard_idx}"
                shard_dir = output_dir / "shards" / f"gpu_{gpu_id}_shard_{sub_idx}"
                cmd = [
                    python_exe,
                    script,
                    "--config",
                    cfg_path,
                    "--seeds",
                    ",".join(str(s) for s in seeds),
                    "--output-dir",
                    str(shard_dir),
                    "--device",
                    "cuda",
                    *extra_args,
                ]
                shards.append(
                    {
                        "shard_id": f"gpu_{gpu_id}_shard_{sub_idx}",
                        "gpu_id": gpu_id,
                        "configs": [cfg_path],
                        "seeds": list(seeds),
                        "shard_dir": shard_dir,
                        "cmd": cmd,
                    }
                )
        return shards

    # Default: split seeds across GPUs
    seed_chunks = chunk_items(seeds, len(gpus))
    for shard_idx, (gpu_id, seed_chunk) in enumerate(zip(gpus, seed_chunks)):
        shard_dir = output_dir / "shards" / f"gpu_{gpu_id}_shard_{shard_idx}"
        cmd = [python_exe, script]
        if configs:
            cmd.extend(["--config", configs[0]])
        cmd.extend(
            [
                "--seeds",
                ",".join(str(s) for s in seed_chunk),
                "--output-dir",
                str(shard_dir),
                "--device",
                "cuda",
                *extra_args,
            ]
        )
        shards.append(
            {
                "shard_id": f"gpu_{gpu_id}_shard_{shard_idx}",
                "gpu_id": gpu_id,
                "configs": configs[:1],
                "seeds": seed_chunk,
                "shard_dir": shard_dir,
                "cmd": cmd,
            }
        )
    return shards


def merge_parquet_shards(shard_dirs: Iterable[Path], output_dir: Path) -> list[str]:
    """Merge shard Parquet files grouped by relative filename into ``output_dir``."""
    grouped: dict[Path, list[Path]] = {}
    for sdir in shard_dirs:
        if not sdir.exists():
            continue
        for pq_file in sorted(sdir.rglob("*.parquet")):
            rel = pq_file.relative_to(sdir)
            grouped.setdefault(rel, []).append(pq_file)

    merged_paths: list[str] = []
    for rel_path, files in sorted(grouped.items()):
        tables = [pq.read_table(f) for f in files]
        merged = (
            tables[0]
            if len(tables) == 1
            else pa.concat_tables(tables, promote_options="permissive")
        )
        dest = output_dir / rel_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(merged, dest)
        merged_paths.append(str(dest))
    return merged_paths


def preserve_run_meta(
    shards: list[dict],
    output_dir: Path,
    merged_parquets: list[str],
    extra_args: list[str],
) -> Path:
    """Preserve per-shard run_meta.json files and write aggregated output run_meta.json."""
    shard_metas: list[dict] = []
    for shard in shards:
        sdir: Path = shard["shard_dir"]
        meta_path = sdir / "run_meta.json"
        meta_payload = None
        if meta_path.exists():
            meta_payload = json.loads(meta_path.read_text(encoding="utf-8"))
        shard_metas.append(
            {
                "shard_id": shard["shard_id"],
                "gpu_id": shard["gpu_id"],
                "seeds": shard["seeds"],
                "configs": shard["configs"],
                "shard_dir": str(sdir),
                "run_meta_path": str(meta_path) if meta_path.exists() else None,
                "meta": meta_payload,
            }
        )

    # Carry forward top-level fields from the first shard meta if available
    base_meta: dict = {}
    for item in shard_metas:
        if isinstance(item["meta"], dict):
            base_meta = dict(item["meta"])
            break

    aggregated = {
        **base_meta,
        "launcher": "scripts/launch_dual_t4.py",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "gpus": [s["gpu_id"] for s in shards],
        "num_shards": len(shards),
        "all_seeds": sorted({seed for s in shards for seed in s["seeds"]}),
        "extra_args": extra_args,
        "merged_parquet_files": merged_parquets,
        "shards": shard_metas,
    }
    out_meta_path = output_dir / "run_meta.json"
    out_meta_path.parent.mkdir(parents=True, exist_ok=True)
    out_meta_path.write_text(json.dumps(aggregated, indent=2), encoding="utf-8")

    # Preserve non-parquet summary JSONs if single-shard or copy shard_0 meta fallback
    if len(shards) == 1:
        single_dir = shards[0]["shard_dir"]
        for json_file in single_dir.glob("*.json"):
            if json_file.name == "run_meta.json":
                continue
            shutil.copy2(json_file, output_dir / json_file.name)

    return out_meta_path


def parse_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description="Launch Phase 1 reproduction across 1 or 2 GPUs and merge shard Parquet outputs."
    )
    parser.add_argument(
        "--script",
        default="scripts/run_phase1_repro.py",
        help="Worker Python script to run per shard (default: scripts/run_phase1_repro.py).",
    )
    parser.add_argument(
        "--gpus",
        default="0,1",
        help="Comma-separated CUDA device IDs (e.g. '0,1' for Kaggle T4x2, '0' for single GPU).",
    )
    parser.add_argument(
        "--config",
        dest="configs",
        action="append",
        default=[],
        help="Experiment config path (can be passed multiple times when splitting by config).",
    )
    parser.add_argument(
        "--seeds",
        default="0-49",
        help="Seed range or comma-separated list (e.g. '0-49' or '0,1,2,3').",
    )
    parser.add_argument(
        "--split-mode",
        choices=["auto", "seeds", "configs"],
        default="auto",
        help="How to shard work across GPUs (default: auto).",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/phase1_repro",
        help="Root output directory for shards, merged Parquet files, and run_meta.json.",
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python interpreter to invoke for worker subprocesses.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print shard commands and output paths without executing workers.",
    )
    return parser.parse_known_args(argv)


def main(argv: list[str] | None = None) -> int:
    args, extra_args = parse_args(argv)
    gpus = parse_gpus(args.gpus)
    seeds = parse_seeds(args.seeds)
    script_path = str(_resolve_repo_path(args.script))
    raw_out = Path(args.output_dir)
    output_dir = raw_out if raw_out.is_absolute() else (REPO_ROOT / raw_out)

    shards = build_shard_specs(
        gpus=gpus,
        seeds=seeds,
        configs=args.configs,
        split_mode=args.split_mode,
        script=script_path,
        python_exe=args.python,
        output_dir=output_dir,
        extra_args=extra_args,
    )

    if args.dry_run:
        plan = {
            "dry_run": True,
            "gpus": gpus,
            "split_mode": args.split_mode,
            "output_dir": str(output_dir),
            "shards": [
                {
                    "shard_id": s["shard_id"],
                    "CUDA_VISIBLE_DEVICES": s["gpu_id"],
                    "seeds": s["seeds"],
                    "configs": s["configs"],
                    "shard_dir": str(s["shard_dir"]),
                    "cmd": s["cmd"],
                }
                for s in shards
            ],
            "expected_merged_meta": str(output_dir / "run_meta.json"),
        }
        print(json.dumps(plan, indent=2))
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    procs: list[tuple[dict, subprocess.Popen, threading.Thread, list[str]]] = []

    for shard in shards:
        shard_dir: Path = shard["shard_dir"]
        shard_dir.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = shard["gpu_id"]
        env.setdefault("PYTHONUNBUFFERED", "1")
        if env.get("MPLBACKEND", "").startswith("module://"):
            env["MPLBACKEND"] = "Agg"

        print(
            f"[launch_dual_t4] Starting {shard['shard_id']} "
            f"(CUDA_VISIBLE_DEVICES={shard['gpu_id']}, seeds={len(shard['seeds'])}): "
            f"{' '.join(shard['cmd'])}",
            flush=True,
        )
        proc = subprocess.Popen(
            shard["cmd"],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        log_lines: list[str] = []
        reader = threading.Thread(
            target=_stream_pipe,
            args=(proc.stdout, f"[gpu{shard['gpu_id']}]", log_lines),
            daemon=True,
        )
        reader.start()
        procs.append((shard, proc, reader, log_lines))

    failures: list[tuple[str, int]] = []
    for shard, proc, reader, log_lines in procs:
        rc = proc.wait()
        reader.join(timeout=5.0)
        (shard["shard_dir"] / "worker.log").write_text(
            "\n".join(log_lines) + "\n", encoding="utf-8"
        )
        if rc != 0:
            failures.append((shard["shard_id"], rc))

    if failures:
        print(f"[launch_dual_t4] ERROR: shard failures: {failures}", file=sys.stderr)
        return 1

    merged_parquets = merge_parquet_shards([s["shard_dir"] for s in shards], output_dir)
    out_meta = preserve_run_meta(shards, output_dir, merged_parquets, extra_args)
    print(
        f"[launch_dual_t4] Completed {len(shards)} shard(s). "
        f"Merged parquets={merged_parquets}, run_meta={out_meta}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
