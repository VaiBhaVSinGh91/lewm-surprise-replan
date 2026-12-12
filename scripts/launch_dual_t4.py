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


def _rewrite_extra_args_for_shard(
    extra_args: list[str], shard_idx: int, num_shards: int, script: str
) -> list[str]:
    """Run full diagnostic suite on shard 0 only; restrict shards >= 1 to baseline."""
    if num_shards <= 1 or shard_idx == 0:
        return list(extra_args)

    rewritten: list[str] = []
    saw_suite = False
    i = 0
    while i < len(extra_args):
        arg = extra_args[i]
        if arg == "--suite" and i + 1 < len(extra_args):
            saw_suite = True
            val = extra_args[i + 1]
            rewritten.extend(["--suite", "baseline" if "all" in val or "," in val or val != "baseline" else val])
            i += 2
            continue
        if arg.startswith("--suite="):
            saw_suite = True
            val = arg.split("=", 1)[1]
            rewritten.append("--suite=baseline" if val != "baseline" else arg)
            i += 1
            continue
        rewritten.append(arg)
        i += 1

    if not saw_suite and Path(script).name == "run_phase1_repro.py":
        rewritten.extend(["--suite", "baseline"])
    return rewritten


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
                shard_extra = _rewrite_extra_args_for_shard(
                    extra_args, shard_idx, len(gpus), script
                )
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
                    *shard_extra,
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
        shard_extra = _rewrite_extra_args_for_shard(
            extra_args, shard_idx, len(gpus), script
        )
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
                *shard_extra,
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


def _pool_eval_summary_parts(parts: list[dict]) -> dict:
    """Pool per-shard evaluation summary dicts into a single summary dict."""
    all_seeds: list[int] = []
    all_succ: list[bool] = []
    total_eps = 0
    weighted_cem = 0.0
    weighted_pred = 0.0
    weighted_ms = 0.0
    total_records = 0
    max_wall = 0.0
    sum_wall = 0.0
    max_vram = 0.0

    for p in parts:
        n_ep = int(p.get("num_episodes", 0))
        total_eps += n_ep
        all_seeds.extend(p.get("seeds", []))
        all_succ.extend(bool(x) for x in p.get("episode_successes", []))
        weighted_cem += n_ep * float(p.get("mean_cem_calls_per_ep", 0.0))
        weighted_pred += n_ep * float(p.get("mean_pred_passes_per_ep", 0.0))
        weighted_ms += n_ep * float(p.get("mean_cem_solve_ms", 0.0))
        total_records += int(p.get("num_step_records", 0))
        w = float(p.get("wall_time_s", 0.0))
        max_wall = max(max_wall, w)
        sum_wall += w
        max_vram = max(max_vram, float(p.get("peak_vram_mb", 0.0)))

    p0 = parts[0]
    pooled = dict(p0)
    pooled.update(
        {
            "env_name": p0.get("env_name"),
            "dtype": p0.get("dtype"),
            "num_episodes": total_eps,
            "seeds": all_seeds,
            "horizon": p0.get("horizon"),
            "receding_horizon": p0.get("receding_horizon"),
            "action_block": p0.get("action_block"),
            "success_rate_pct": (
                float(sum(all_succ) / len(all_succ) * 100.0) if all_succ else 0.0
            ),
            "episode_successes": all_succ,
            "mean_cem_calls_per_ep": weighted_cem / max(total_eps, 1),
            "mean_pred_passes_per_ep": weighted_pred / max(total_eps, 1),
            "mean_cem_solve_ms": weighted_ms / max(total_eps, 1),
            "wall_time_s": max_wall,
            "sum_shard_wall_time_s": sum_wall,
            "eps_per_min": float(total_eps / max(max_wall / 60.0, 1e-9)),
            "peak_vram_mb": max_vram,
            "num_step_records": total_records,
        }
    )
    return pooled


def merge_phase1_summaries(shards: list[dict], output_dir: Path) -> dict | None:
    """Pool ``phase1_summary.json`` across shards and write merged summary JSON."""
    shard_summaries: list[tuple[dict, dict]] = []
    for shard in shards:
        sdir: Path = shard["shard_dir"]
        sum_path = sdir / "phase1_summary.json"
        if sum_path.exists():
            shard_summaries.append((shard, json.loads(sum_path.read_text(encoding="utf-8"))))

    if not shard_summaries:
        return None

    first = shard_summaries[0][1]
    merged: dict = {
        "config": first.get("config"),
        "envs": first.get("envs", []),
        "seeds": sorted({s for _, sm in shard_summaries for s in sm.get("seeds", [])}),
        "dtype": first.get("dtype"),
        "num_envs": first.get("num_envs"),
        "num_shards": len(shard_summaries),
    }

    # Pool baseline metrics per env across all shards
    baseline_envs: dict[str, list[dict]] = {}
    for _, sm in shard_summaries:
        for env_key, env_sum in sm.get("baseline", {}).items():
            baseline_envs.setdefault(env_key, []).append(env_sum)

    if baseline_envs:
        merged["baseline"] = {
            env_key: _pool_eval_summary_parts(parts)
            for env_key, parts in baseline_envs.items()
        }

    for diag_key in ("fp16_parity", "batchnorm", "voe", "horizon8"):
        for _, sm in shard_summaries:
            if diag_key in sm:
                merged[diag_key] = sm[diag_key]
                break

    merged["shard_summaries"] = {
        shard["shard_id"]: sm for shard, sm in shard_summaries
    }
    out_sum = output_dir / "phase1_summary.json"
    out_sum.parent.mkdir(parents=True, exist_ok=True)
    out_sum.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    return merged


def merge_generic_summaries(
    shards: list[dict], output_dir: Path
) -> tuple[Path | None, dict | None]:
    """Merge non-run_meta JSON summaries across shards (supports Phase 1 and Phase 2+)."""
    p1 = merge_phase1_summaries(shards, output_dir)
    if p1 is not None:
        return output_dir / "phase1_summary.json", p1

    # Discover common JSON filenames (e.g. eval_summary.json) across shards
    grouped: dict[str, list[tuple[dict, dict]]] = {}
    for shard in shards:
        sdir: Path = shard["shard_dir"]
        if not sdir.exists():
            continue
        for json_file in sorted(sdir.glob("*.json")):
            if json_file.name == "run_meta.json":
                continue
            grouped.setdefault(json_file.name, []).append(
                (shard, json.loads(json_file.read_text(encoding="utf-8")))
            )

    if not grouped:
        return None, None

    primary_path: Path | None = None
    primary_summary: dict | None = None
    for filename, items in sorted(grouped.items()):
        parts = [sm for _, sm in items]
        if all(isinstance(p, dict) and "num_episodes" in p for p in parts):
            merged = _pool_eval_summary_parts(parts)
            merged["num_shards"] = len(items)
            merged["shard_summaries"] = {
                shard["shard_id"]: sm for shard, sm in items
            }
        else:
            merged = dict(parts[0]) if isinstance(parts[0], dict) else {"shards": parts}
            merged["num_shards"] = len(items)
            merged["shard_summaries"] = {
                shard["shard_id"]: sm for shard, sm in items
            }
        dest = output_dir / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(merged, indent=2), encoding="utf-8")
        if primary_path is None or filename == "eval_summary.json":
            primary_path = dest
            primary_summary = merged

    return primary_path, primary_summary


def preserve_run_meta(
    shards: list[dict],
    output_dir: Path,
    merged_parquets: list[str],
    extra_args: list[str],
    merged_summary: dict | None = None,
    merged_summary_path: Path | None = None,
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

    total_steps_logged = sum(
        int(item["meta"].get("num_steps_logged", 0))
        for item in shard_metas
        if isinstance(item["meta"], dict)
    )
    all_seeds = sorted({seed for s in shards for seed in s["seeds"]})

    aggregated = {
        **base_meta,
        "launcher": "scripts/launch_dual_t4.py",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "gpus": [s["gpu_id"] for s in shards],
        "num_shards": len(shards),
        "seeds": all_seeds,
        "all_seeds": all_seeds,
        "num_steps_logged": total_steps_logged or base_meta.get("num_steps_logged", 0),
        "extra_args": extra_args,
        "merged_parquet_files": merged_parquets,
        "shards": shard_metas,
    }
    if merged_summary is not None:
        aggregated["summary"] = merged_summary
        aggregated["merged_summary_path"] = str(
            merged_summary_path or (output_dir / "phase1_summary.json")
        )

    out_meta_path = output_dir / "run_meta.json"
    out_meta_path.parent.mkdir(parents=True, exist_ok=True)
    out_meta_path.write_text(json.dumps(aggregated, indent=2), encoding="utf-8")

    # Preserve any other non-parquet JSONs if single-shard
    if len(shards) == 1:
        single_dir = shards[0]["shard_dir"]
        for json_file in single_dir.glob("*.json"):
            if json_file.name in ("run_meta.json", "phase1_summary.json"):
                continue
            shutil.copy2(json_file, output_dir / json_file.name)

    return out_meta_path


def parse_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description="Launch Phase 1 reproduction across 1 or 2 GPUs and merge shard Parquet outputs."
    )
    parser.add_argument(
        "--worker-script",
        "--script",
        dest="worker_script",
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
    script_path = str(_resolve_repo_path(args.worker_script))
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
        if env.get("MPLBACKEND", "").startswith("module://") or sys.platform != "win32":
            env["MPLBACKEND"] = "Agg"
        if sys.platform != "win32":
            env.setdefault("SDL_VIDEODRIVER", "dummy")
            env.setdefault("SDL_AUDIODRIVER", "dummy")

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
    merged_summary_path, merged_summary = merge_generic_summaries(shards, output_dir)
    out_meta = preserve_run_meta(
        shards,
        output_dir,
        merged_parquets,
        extra_args,
        merged_summary=merged_summary,
        merged_summary_path=merged_summary_path,
    )
    print(
        f"[launch_dual_t4] Completed {len(shards)} shard(s). "
        f"Merged parquets={merged_parquets}, run_meta={out_meta}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
