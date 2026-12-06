#!/usr/bin/env python
"""Run this repository's heavy steps inside a Kaggle notebook.

Subcommands:
    verify     run the full-data regression tests and print a PASS/FAIL table
               of every number in README "Verified numbers"
    pipeline   run the full pipeline, export the artifacts, and zip them to
               <out>/artifacts.zip for download
    features-smoke
               build detection windows at L = 24/48/72 on the full data and
               report edges, accounts, laundering edges, build time, memory
               and tensor sizes, plus a full-batch GNN memory estimate
    evaluate-scorers
               run the oracle and random sanity scorers on the full data and
               report recall, precision, false alarms, lead times and CIs,
               with tau chosen on validation, plus recall and lead time at
               fixed false-alarm budgets
    oracle-diagnose
               explain every campaign the oracle misses, and what its
               false-alarm clusters actually are
    make-sample
               build the 1% development sample for download
    gpu-check  (stage 3.4.0) report the GPU, RAM and PyG install, and run a
               GINEConv forward+backward at the real feature widths
    gpu-probe-windows
               (stage 3.4.1 evidence) run the real largest training and
               evaluation windows through the real model on one GPU and
               report peak memory and step time
    train-gnn  (stage 3.4) train the centralized GNN, full-batch and
               resumable; needs a GPU
    evaluate-gnn
               (stage 3.4) score the trained GNNs window-major; runs on CPU
               in a separate session
    train      train the XGBoost baseline, one model per lookback
    evaluate   score the trained baseline: tau on validation, then the
               horizons, against the oracle ceiling
    compare-models
               (stage 3.4.5) compare two models directly from their saved
               per-campaign records: earliness paired over the campaigns
               both detect, coverage each way, edge-level average precision
               and false-alarm cluster shape, at the F1-chosen taus and at
               every alert budget

Everything it writes goes to --out (default /kaggle/working), which is the
only directory Kaggle persists. Each step prints its elapsed time and peak
memory.

See run_on_kaggle.md in this directory for the notebook cells to paste.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
from types import SimpleNamespace
import os
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

BACKEND = Path(__file__).resolve().parent.parent.parent
SRC = BACKEND / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

_NEWLINE = chr(10)
DEFAULT_OUT = Path("/kaggle/working")


# --------------------------------------------------------------------------
# step timing / memory
# --------------------------------------------------------------------------


def memory_mb(include_children: bool = False) -> tuple[float | None, bool]:
    """Resident memory in MB, and whether it is a true high-water mark.

    Kaggle is Linux, where `resource` gives the real peak. Windows has no
    `resource`, so this falls back to the *current* RSS via psutil, which is
    reported as such rather than being passed off as a peak.
    """
    try:
        import resource

        usage = resource.getrusage(
            resource.RUSAGE_CHILDREN if include_children else resource.RUSAGE_SELF
        )
        peak = usage.ru_maxrss
        # Linux reports kilobytes; macOS reports bytes.
        return (peak / 1024 if sys.platform != "darwin" else peak / (1024 * 1024)), True
    except ImportError:
        pass
    try:
        import psutil

        return psutil.Process().memory_info().rss / (1024 * 1024), False
    except ImportError:
        return None, False


STEPS: list[dict[str, object]] = []


@contextmanager
def step(name: str, children: bool = False):
    print(f"\n=== {name} ===", flush=True)
    started = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - started
        memory, is_peak = memory_mb(include_children=children)
        if memory is None:
            memory_text = "memory unavailable"
        elif is_peak:
            memory_text = f"peak memory {memory:,.0f} MB"
        else:
            memory_text = f"memory {memory:,.0f} MB (current, not peak - no `resource` module)"
        print(f"--- {name}: {elapsed:,.1f}s, {memory_text}", flush=True)
        STEPS.append(
            {
                "step": name,
                "seconds": round(elapsed, 1),
                "memory_mb": memory,
                "is_peak": is_peak,
            }
        )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def visibility_hashes(artifacts_dir: Path) -> dict[str, str]:
    """SHA-256 of each visibility/seed_*.parquet.

    The point is comparing two independent Kaggle sessions: the visibility
    search is seeded, so identical seeds must produce identical bytes. If
    these digests differ between sessions, the build is not reproducible.
    """
    visibility = artifacts_dir / "visibility"
    if not visibility.is_dir():
        return {}
    return {path.name: sha256(path) for path in sorted(visibility.glob("seed_*.parquet"))}


def steps_markdown() -> str:
    lines = ["| Step | Seconds | Memory | True peak |", "|---|---:|---:|---|"]
    for entry in STEPS:
        memory = entry["memory_mb"]
        text = f"{memory:,.0f} MB" if isinstance(memory, (int, float)) else "unavailable"
        lines.append(
            f"| {entry['step']} | {entry['seconds']:,.1f} | {text} | "
            f"{'yes' if entry['is_peak'] else 'no (current RSS)'} |"
        )
    return "\n".join(lines)


# --------------------------------------------------------------------------
# verify
# --------------------------------------------------------------------------


def command_verify(args: argparse.Namespace) -> int:
    from fraudcamp import regression

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    actuals_path = out / "regression_actuals.json"
    if actuals_path.exists():
        actuals_path.unlink()

    env = {**_base_env(), "FRAUDCAMP_REGRESSION_OUT": str(actuals_path)}

    with step("pytest -m fulldata", children=True):
        completed = subprocess.run(
            [sys.executable, "-m", "pytest", "-m", "fulldata", "-v", "tests/"],
            cwd=BACKEND,
            env=env,
        )

    if not actuals_path.exists():
        print(
            "\nNo regression numbers were produced. The full-data tests were "
            "skipped, which almost always means the dataset is not where "
            f"{BACKEND / 'configs' / 'kaggle.yaml'} expects it.\n"
            "Check the path with:  !ls /kaggle/input/datasets/ealtman2019/"
            "ibm-transactions-for-anti-money-laundering-aml/",
            flush=True,
        )
        return 2

    payload = json.loads(actuals_path.read_text(encoding="utf-8"))
    comparisons = regression.compare(payload["actuals"])
    table = regression.format_table(comparisons)

    print("\n" + "=" * 72)
    print("PHASE 2 REGRESSION CHECK")
    print("=" * 72)
    print(table, flush=True)

    failed = [c for c in comparisons if c.is_failure]
    run_info = payload.get("run", {})

    report = out / "verify_report.md"
    report.write_text(
        "\n".join(
            [
                "# Phase 2 verification on the full dataset",
                "",
                f"- pytest exit code: `{completed.returncode}`",
                f"- pandas: `{run_info.get('pandas_version', 'unknown')}`",
                f"- transactions file: `{run_info.get('trans_csv', 'unknown')}`",
                f"- date range: `{run_info.get('date_range', 'unknown')}`",
                f"- institution loads (K={run_info.get('k_institutions')}): "
                f"`{run_info.get('institution_loads')}`",
                f"- group counts after the unfragmentable relabel: "
                f"`{run_info.get('group_counts')}`",
                f"- unfragmentable campaigns: **{run_info.get('unfragmentable')}**",
                "",
                "## Regression numbers",
                "",
                regression.format_markdown(comparisons),
                "",
                "## Timing",
                "",
                steps_markdown(),
                "",
                (
                    "**All regression numbers match.**"
                    if not failed
                    else f"**{len(failed)} regression number(s) FAILED — see the table.**"
                ),
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"\nWrote {report}")
    print(f"Wrote {actuals_path}")

    if failed or completed.returncode != 0:
        print("\nVERIFY FAILED", flush=True)
        return 1
    print("\nVERIFY PASSED — every regression number matches.", flush=True)
    return 0


def _base_env() -> dict[str, str]:
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SRC}{';' if sys.platform == 'win32' else ':'}{existing}".rstrip(
        ":;"
    )
    return env


# --------------------------------------------------------------------------
# pipeline
# --------------------------------------------------------------------------


def command_pipeline(args: argparse.Namespace) -> int:
    from fraudcamp import export, load_data, pipeline, regression, splits

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    config_path = Path(args.config)

    with step("build pipeline"):
        result = pipeline.build(config_path)

    camp = result.camp
    reassignable = splits.reassignable_mask(camp)
    print(f"  rows: {len(result.full_df):,}")
    print(f"  campaigns: {len(camp):,} ({int(camp['eval_ok'].sum())} eval_ok)")
    print(f"  reassignable: {int(reassignable.sum())}")
    print(f"  institution loads: {result.loads}")

    config = load_data.load_config(config_path)
    artifacts_dir = load_data.resolve_path(config_path, config["artifacts_dir"])

    with step("export artifacts"):
        written = export.export_all(result, artifacts_dir)

    total_kb = 0.0
    for name, path in written.items():
        size_kb = path.stat().st_size / 1024
        total_kb += size_kb
        print(f"  {name}: {size_kb:,.1f} KB")
    print(f"  total: {total_kb / 1024:,.2f} MB")

    with step("zip artifacts"):
        archive = shutil.make_archive(
            str(out / "artifacts"), "zip", root_dir=str(artifacts_dir)
        )
    print(f"  {archive}: {Path(archive).stat().st_size / (1024 * 1024):,.2f} MB")

    hashes = visibility_hashes(artifacts_dir)
    print("\n=== SHA-256 of the visibility files ===")
    print("Compare these across two independent sessions: the search is")
    print("seeded, so identical seeds must give identical bytes.")
    for name, digest in hashes.items():
        print(f"  {digest}  {name}")

    # The same numbers verify prints, so a pipeline run is self-checking --
    # but only against the real dataset. On the 1% sample every row would
    # read FAIL for no useful reason, so say that instead.
    actuals = regression.compute_actuals(result)
    full_dataset = regression.is_full_dataset(actuals)
    comparisons = regression.compare(actuals)
    failed = [c for c in comparisons if c.is_failure] if full_dataset else []

    if full_dataset:
        print("\n" + regression.format_table(comparisons), flush=True)
    else:
        print(
            f"\nSkipping the regression table: this run has "
            f"{actuals['total_rows']:,} rows, not the full dataset's "
            f"{regression.EXPECTED['total_rows']:,}. The table only means "
            "something against the real HI-Small file.",
            flush=True,
        )

    report = out / "pipeline_report.md"
    report.write_text(
        "\n".join(
            [
                "# Pipeline run",
                "",
                f"- artifacts: `{artifacts_dir}`",
                f"- archive: `{archive}`",
                f"- rows: {actuals['total_rows']:,}",
                "",
                "## Regression numbers",
                "",
                (
                    regression.format_markdown(comparisons)
                    if full_dataset
                    else f"Not checked: this run had {actuals['total_rows']:,} rows, not "
                    f"the full dataset's {regression.EXPECTED['total_rows']:,}."
                ),
                "",
                "## Visibility file digests (SHA-256)",
                "",
                "Compare these across two independent sessions; the seeded",
                "search must reproduce identical bytes.",
                "",
                "| File | SHA-256 |",
                "|---|---|",
                *(f"| `{name}` | `{digest}` |" for name, digest in hashes.items()),
                "",
                "## Timing",
                "",
                steps_markdown(),
                "",
            ]
        ),
        encoding="utf-8",
    )
    json_path = out / "visibility_hashes.json"
    json_path.write_text(
        json.dumps(
            {
                "unfragmentable_campaigns": actuals.get("unfragmentable_campaigns"),
                "visibility_sha256": hashes,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nWrote {report}")
    print(f"Wrote {json_path}")
    print(f"Download: {archive}")

    if failed:
        print(f"\nWARNING: {len(failed)} regression number(s) do not match.", flush=True)
        return 1
    return 0


# --------------------------------------------------------------------------
# features-smoke
# --------------------------------------------------------------------------

# September 2022: the 1st is a Thursday, so the 3rd/4th and 10th/11th are
# weekends. One weekday and one weekend detection time per split, except
# validation, which spans only Mon Sept 5 -> Tue Sept 6 and so has no
# weekend time to sample. That gap is reported rather than papered over.
SMOKE_PROBES: list[tuple[str, str, str]] = [
    ("train", "weekday (Fri)", "2022-09-02 12:00"),
    ("train", "weekend (Sun)", "2022-09-04 12:00"),
    ("val", "weekday (Mon)", "2022-09-05 12:00"),
    ("test", "weekday (Wed)", "2022-09-07 12:00"),
    ("test", "weekend (Sat)", "2022-09-10 12:00"),
]


def estimate_gine_memory_mb(
    n_nodes: int, n_edges: int, d_node: int, d_edge: int, hidden: int = 64, layers: int = 3
) -> dict[str, float]:
    """Rough full-batch GPU memory for a 3-layer GINEConv edge classifier.

    An estimate from tensor shapes, not a measurement. Counts the forward
    activations that autograd must retain, which dominate: per layer a node
    hidden state, the GINE MLP's inner layer (2x hidden), and two
    per-edge tensors (the projected edge features and the messages being
    aggregated). Then the edge readout MLP over [h_src, h_dst, edge_feats].
    PyTorch's allocator and the backward pass add overhead on top, so a
    multiplier is applied and reported separately.
    """
    f = 4  # float32

    inputs = (n_nodes * d_node + n_edges * d_edge) * f
    per_layer = (
        n_nodes * hidden  # node hidden state
        + n_nodes * 2 * hidden  # GINE MLP inner layer
        + n_edges * hidden  # edge features projected to hidden
        + n_edges * hidden  # messages awaiting aggregation
    ) * f
    activations = per_layer * layers
    readout = (n_edges * (2 * hidden + d_edge) + n_edges * hidden) * f

    forward_mb = (inputs + activations + readout) / 1e6
    # gradients roughly mirror the retained activations; the allocator
    # fragments and cuBLAS needs workspace, hence the headroom factor.
    with_backward_mb = forward_mb * 2.0
    return {
        "forward_activations_mb": round(forward_mb, 1),
        "with_backward_mb": round(with_backward_mb, 1),
        "recommended_headroom_mb": round(with_backward_mb * 1.3, 1),
    }


def _markdown_table(table) -> str:
    """Markdown table without pandas.to_markdown, which needs tabulate."""
    columns = list(table.columns)
    lines = ["| " + " | ".join(columns) + " |",
             "|" + "|".join("---" for _ in columns) + "|"]
    for _, row in table.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in columns) + " |")
    return "\n".join(lines)


def scan_window_sizes(
    full_df,
    lookbacks: tuple[int, ...],
) -> list[dict]:
    """Edge and account counts for EVERY usable detection time, per (L, split).

    Deliberately cheap: no features are built. Timestamps are sorted once and
    each window is located with two binary searches, laundering counts come
    from a prefix sum, and only the distinct-account count needs real work.

    This exists because sampling a handful of detection times is not enough
    to find the largest window. The first version of this command sampled
    Sept 2 12:00, whose L=48 lookback reaches before the data starts, so it
    reported a clamped 1.5M-edge window as the "largest" and missed the
    genuinely biggest valid ones.
    """
    import numpy as np
    import pandas as pd

    from fraudcamp import constants, windows

    ordered = full_df.sort_values("ts", kind="stable")
    ts = ordered["ts"].to_numpy()
    src = ordered["src"].to_numpy()
    dst = ordered["dst"].to_numpy()
    laundering_prefix = np.concatenate(
        [[0], np.cumsum(ordered["Is Laundering"].to_numpy(dtype=np.int64))]
    )

    rows: list[dict] = []
    for lookback in lookbacks:
        # Training times are rule-3 filtered; evaluation horizons all start
        # days after DATA_START and so are always valid.
        per_split: dict[str, list] = {"train": windows.training_detection_times(lookback)}
        for split in constants.EVALUATION_HORIZONS:
            per_split[split] = windows.evaluation_detection_times(split)

        for split, times in per_split.items():
            for t in times:
                lower = t - pd.Timedelta(hours=lookback)
                lo = int(np.searchsorted(ts, np.datetime64(lower), side="left"))
                hi = int(np.searchsorted(ts, np.datetime64(t), side="left"))
                n_edges = hi - lo
                n_accounts = (
                    len(pd.unique(np.concatenate([src[lo:hi], dst[lo:hi]])))
                    if n_edges
                    else 0
                )
                rows.append(
                    {
                        "lookback_h": lookback,
                        "excluded": lookback in constants.EXCLUDED_LOOKBACKS_H,
                        "split": split,
                        "t": str(t),
                        "n_edges": n_edges,
                        "n_accounts": n_accounts,
                        "n_laundering": int(
                            laundering_prefix[hi] - laundering_prefix[lo]
                        ),
                    }
                )
    return rows


def summarise_scan(scan_rows: list[dict]):
    """min / median / max per (lookback, split), with the time of the max."""
    import pandas as pd

    frame = pd.DataFrame(scan_rows)
    summary = []
    for (lookback, split), group in frame.groupby(["lookback_h", "split"], sort=True):
        peak = group.loc[group["n_edges"].idxmax()]
        summary.append(
            {
                "lookback_h": int(lookback),
                "excluded": bool(group["excluded"].iloc[0]),
                "split": split,
                "n_times": int(len(group)),
                "edges_min": int(group["n_edges"].min()),
                "edges_median": int(group["n_edges"].median()),
                "edges_max": int(group["n_edges"].max()),
                "accounts_min": int(group["n_accounts"].min()),
                "accounts_median": int(group["n_accounts"].median()),
                "accounts_max": int(group["n_accounts"].max()),
                "laundering_max": int(group["n_laundering"].max()),
                "t_of_max_edges": str(peak["t"]),
                "accounts_at_max": int(peak["n_accounts"]),
            }
        )
    return pd.DataFrame(summary), frame


def command_features_smoke(args: argparse.Namespace) -> int:
    import gc

    import pandas as pd

    from fraudcamp import constants, features, pipeline, windows

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    with step("build pipeline"):
        result = pipeline.build(Path(args.config))
    full_df = result.full_df
    print(f"  rows: {len(full_df):,}")

    # Rule 3: a training detection time is usable only when its whole
    # lookback lies inside the data.
    usable = windows.usable_training_times_per_lookback()
    grid_total = len(windows.detection_times_for_split("train"))
    print("\n=== usable training detection times (rule 3: full lookback) ===")
    print(f"  unfiltered training grid: {grid_total}")
    for lookback, count in usable.items():
        times = windows.training_detection_times(lookback)
        span = f"{times[0]} .. {times[-1]}" if times else "none"
        tag = "  [EXCLUDED]" if lookback in constants.EXCLUDED_LOOKBACKS_H else ""
        print(
            f"  L={lookback:>2}h: {count:>2} usable, {grid_total - count:>2} dropped"
            f"   {span}{tag}"
        )

    # The spec is fitted on ONE training window, which must itself be
    # rule-3 valid. Fitting across all training windows would concatenate
    # overlapping windows into tens of millions of rows for no benefit here.
    fit_t = windows.training_detection_times(constants.DEFAULT_LOOKBACK_H)[0]
    with step(f"fit feature spec on the {fit_t} {constants.DEFAULT_LOOKBACK_H}h training window"):
        fit_window = windows.build_window(full_df, fit_t, lookback_h=constants.DEFAULT_LOOKBACK_H)
        spec = features.fit_feature_spec([fit_window], lookback_h=constants.DEFAULT_LOOKBACK_H)
    print(f"  edge dims: {len(spec.edge_feature_names)}")
    print(f"  node dims: {len(spec.node_feature_names)}")
    print(
        f"  payment currencies: {len(spec.payment_currencies)}, "
        f"receiving: {len(spec.receiving_currencies)}, formats: {len(spec.payment_formats)}"
    )
    del fit_window
    gc.collect()

    d_edge = len(spec.edge_feature_names)
    d_node = len(spec.node_feature_names)

    # --- cheap full scan of every usable detection time -------------------
    with step("scan every usable detection time (counts only, no features)"):
        scan_rows = scan_window_sizes(full_df, constants.MEASURED_LOOKBACKS_H)
        scan_summary, scan_frame = summarise_scan(scan_rows)

    print("\n=== window sizes across ALL usable detection times ===")
    print(
        f"  {'L':>3} {'split':<7} {'times':>5} {'edges min':>10} {'median':>10} "
        f"{'max':>10} {'accounts max':>13}  time of max"
    )
    for row in scan_summary.itertuples():
        tag = " [EXCL]" if row.excluded else ""
        print(
            f"  {row.lookback_h:>3} {row.split:<7} {row.n_times:>5} "
            f"{row.edges_min:>10,} {row.edges_median:>10,} {row.edges_max:>10,} "
            f"{row.accounts_max:>13,}  {row.t_of_max_edges}{tag}"
        )

    # --- detailed featurisation at the sampled probes ---------------------
    rows: list[dict] = []
    print("\n=== featurised sample windows ===")
    for split, day_kind, t_text in SMOKE_PROBES:
        t = pd.Timestamp(t_text)
        actual_split = windows.split_of_detection_time(t)
        if actual_split != split:
            print(
                f"  WARNING: {t} is in split {actual_split!r}, expected {split!r}; skipping.",
                flush=True,
            )
            continue

        for lookback in constants.MEASURED_LOOKBACKS_H:
            # Rule 3 applies to training windows only. Featurising an
            # invalid one would silently measure a clamped, short window -
            # which is exactly the bug this guard was added for.
            if split == "train" and not windows.has_full_lookback(t, lookback):
                lower = t - pd.Timedelta(hours=lookback)
                print(
                    f"  {split:<5} L={lookback:<2} {t_text}  SKIPPED: rule 3 - the "
                    f"lookback would start {lower}, before the data begins "
                    f"({constants.DATA_START}). First valid training time at this "
                    f"L is {windows.training_detection_times(lookback)[0]}.",
                    flush=True,
                )
                continue

            started = time.perf_counter()
            window = windows.build_window(full_df, t, lookback_h=lookback)
            slice_s = time.perf_counter() - started

            if window.n_transactions == 0:
                print(f"  {split:<5} L={lookback:<2} {t_text}  empty window", flush=True)
                continue

            started = time.perf_counter()
            wf = features.build_window_features(window, spec)
            build_s = time.perf_counter() - started

            tensors = (
                wf.node_features.nbytes
                + wf.edge_features.nbytes
                + wf.edge_index.nbytes
                + wf.labels.nbytes
            )
            memory, _ = memory_mb()
            excluded = lookback in constants.EXCLUDED_LOOKBACKS_H
            rows.append(
                {
                    "split": split,
                    "day": day_kind,
                    "t": t_text,
                    "lookback_h": lookback,
                    "excluded": excluded,
                    "n_edges": wf.n_edges,
                    "n_accounts": wf.n_nodes,
                    "n_laundering": int(wf.labels.sum()),
                    "laundering_rate": round(wf.positive_rate, 6),
                    "class_weight": round(wf.class_weight(), 1),
                    "slice_s": round(slice_s, 2),
                    "build_s": round(build_s, 2),
                    "tensors_mb": round(tensors / 1e6, 1),
                    "xgb_matrix_mb": round(wf.n_edges * (d_edge + 2 * d_node) * 4 / 1e6, 1),
                    "peak_rss_mb": round(memory, 0) if memory else None,
                }
            )
            print(
                f"  {split:<5} L={lookback:<2} {t_text}  "
                f"edges={wf.n_edges:>9,}  accounts={wf.n_nodes:>8,}  "
                f"laundering={int(wf.labels.sum()):>5,}  "
                f"build={build_s:>5.1f}s  tensors={tensors / 1e6:>7.1f} MB"
                f"{'  [EXCLUDED]' if excluded else ''}",
                flush=True,
            )
            del wf, window
            gc.collect()

    # --- GPU estimates from the TRUE maxima found by the scan -------------
    print("\n=== estimated full-batch GPU memory from the TRUE largest valid window ===")
    print("    (3-layer GINEConv, hidden 64; shapes, not measurements)")
    estimates: list[dict] = []
    for lookback in constants.MEASURED_LOOKBACKS_H:
        per_lookback = scan_summary[scan_summary["lookback_h"] == lookback]
        if per_lookback.empty:
            continue
        excluded = bool(per_lookback["excluded"].iloc[0])

        overall = per_lookback.loc[per_lookback["edges_max"].idxmax()]
        training = per_lookback[per_lookback["split"] == "train"]
        training_peak = (
            training.loc[training["edges_max"].idxmax()] if not training.empty else None
        )

        for label, row in (("inference (any split)", overall), ("training", training_peak)):
            if row is None:
                continue
            estimate = estimate_gine_memory_mb(
                n_nodes=int(row["accounts_at_max"]),
                n_edges=int(row["edges_max"]),
                d_node=d_node,
                d_edge=d_edge,
            )
            estimates.append(
                {
                    "lookback_h": int(lookback),
                    "excluded": excluded,
                    "scope": label,
                    "split_of_max": row["split"],
                    "t_of_max": row["t_of_max_edges"],
                    "n_edges": int(row["edges_max"]),
                    "n_accounts": int(row["accounts_at_max"]),
                    **estimate,
                }
            )
            print(
                f"  L={lookback:>2}h {label:<22} {int(row['edges_max']):>9,} edges "
                f"@ {row['t_of_max_edges']} ({row['split']}) -> "
                f"{estimate['recommended_headroom_mb']:>9,.0f} MB with headroom"
                f"{'  [EXCLUDED]' if excluded else ''}"
            )

    estimates_frame = pd.DataFrame(estimates)
    candidate_estimates = estimates_frame[~estimates_frame["excluded"]]
    worst = (
        candidate_estimates.loc[candidate_estimates["recommended_headroom_mb"].idxmax()]
        if not candidate_estimates.empty
        else None
    )
    if worst is not None:
        print(
            f"\n  worst candidate case: L={int(worst['lookback_h'])}h "
            f"{worst['scope']}, {int(worst['n_edges']):,} edges -> "
            f"{worst['recommended_headroom_mb']:,.0f} MB. Kaggle GPUs have "
            "16 GB (16,384 MB)."
        )
        if worst["recommended_headroom_mb"] > 16384:
            print(
                "  => full-batch does not fit; neighbour sampling is required, "
                "which the Phase 3 design permits."
            )

    # --- reports -----------------------------------------------------------
    sample_table = pd.DataFrame(rows)
    scan_summary.to_csv(out / "features_smoke_scan.csv", index=False)
    scan_frame.to_csv(out / "features_smoke_scan_full.csv", index=False)
    if not sample_table.empty:
        sample_table.to_csv(out / "features_smoke.csv", index=False)

    (out / "features_smoke.json").write_text(
        json.dumps(
            {
                "edge_dims": d_edge,
                "node_dims": d_node,
                "vocabularies": {
                    "payment_currencies": len(spec.payment_currencies),
                    "receiving_currencies": len(spec.receiving_currencies),
                    "payment_formats": len(spec.payment_formats),
                },
                "spec_fitted_on": spec.fitted_on,
                "lookback_candidates": list(constants.LOOKBACKS_H),
                "lookbacks_excluded": list(constants.EXCLUDED_LOOKBACKS_H),
                "usable_training_times_per_lookback": {str(k): v for k, v in usable.items()},
                "training_grid_total": grid_total,
                "scan_summary": scan_summary.to_dict(orient="records"),
                "sample_windows": rows,
                "gpu_estimates": estimates,
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    (out / "features_smoke.md").write_text(
        "\n".join(
            [
                "# Feature smoke test on the full dataset",
                "",
                f"- edge features: {d_edge} dims "
                f"({len(spec.payment_currencies)} payment currencies, "
                f"{len(spec.receiving_currencies)} receiving, "
                f"{len(spec.payment_formats)} formats)",
                f"- node features: {d_node} dims",
                f"- lookback candidates: {list(constants.LOOKBACKS_H)}; "
                f"excluded but measured: {list(constants.EXCLUDED_LOOKBACKS_H)}",
                f"- spec fitted on: `{spec.fitted_on}`",
                "",
                "## Usable training detection times (rule 3: full lookback)",
                "",
                f"Unfiltered training grid: {grid_total}.",
                "",
                "| Lookback | Usable | Dropped |",
                "|---|---:|---:|",
                *(
                    f"| {lookback}h | {count} | {grid_total - count} |"
                    for lookback, count in usable.items()
                ),
                "",
                "## Window sizes across ALL usable detection times",
                "",
                "Counts only, no features. This is the authoritative source for",
                "the largest window: sampling a few detection times is not",
                "enough to find it.",
                "",
                _markdown_table(scan_summary),
                "",
                "## Featurised sample windows",
                "",
                "Training probes that would violate rule 3 are skipped, not",
                "silently clamped to a shorter window.",
                "",
                _markdown_table(sample_table) if not sample_table.empty else "_none_",
                "",
                "## Estimated full-batch GPU memory",
                "",
                "3-layer GINEConv, hidden 64, from the true largest valid window",
                "per lookback. Estimated from tensor shapes, not measured.",
                "",
                _markdown_table(estimates_frame) if not estimates_frame.empty else "_none_",
                "",
                "## Timing",
                "",
                steps_markdown(),
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"\nWrote {out / 'features_smoke.md'} (+ .json, .csv, scan csvs)")
    return 0


def command_evaluate_scorers(args: argparse.Namespace) -> int:
    """Validate the evaluation module on the FULL data with the oracle and
    random scorers, before any model exists to blame.

    The oracle's numbers are also the *ceiling*: the best lead time
    achievable under the frozen matching rule **using only laundering
    edges**. It is a reference, not an upper bound - a model keeps whatever
    scores above tau, which is neither a subset nor a superset of the
    laundering edges, so it can occasionally detect a campaign the oracle
    declines.
    """
    import numpy as np
    import pandas as pd

    from fraudcamp import constants, evaluation, pipeline
    from fraudcamp.evaluation import scorers

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    lookbacks = [int(v) for v in args.lookbacks.split(",")] if args.lookbacks else list(
        constants.LOOKBACKS_H
    )
    tau_grid = (
        tuple(float(v) for v in args.tau_grid.split(","))
        if args.tau_grid
        else evaluation.DEFAULT_TAU_GRID
    )

    with step("build pipeline"):
        result = pipeline.build(Path(args.config))
    print(f"  rows: {len(result.full_df):,}, campaigns: {len(result.camp):,}")

    def oracle(window, t):
        return scorers.oracle_scores(window["Is Laundering"].to_numpy())

    def make_random(seed: int):
        def scorer(window, t):
            # seeded per detection time so each window differs but the whole
            # run reproduces exactly
            return scorers.random_scores(len(window), seed + int(t.value % 100_000))

        return scorer

    summary_rows: list[dict] = []
    curve_rows: list[dict] = []
    breakdown_rows: list[dict] = []
    tau_choices: list[dict] = []
    budget_rows: list[dict] = []
    operating_rows: list[dict] = []

    for lookback in lookbacks:
        print(f"\n{'=' * 78}\nL = {lookback}h\n{'=' * 78}")

        # --- tau, chosen on validation only -----------------------------
        # The oracle's scores are exactly 0 or 1, so every tau in (0, 1]
        # keeps precisely the laundering edges and the choice is vacuous.
        # It is still run through the same selection so the two scorers are
        # treated identically and the curve is on record.
        chosen: dict[str, float] = {}
        for name, scorer in (("oracle", oracle), ("random", make_random(args.seed))):
            with step(f"select tau on validation: {name}, L={lookback}h"):
                tau, curve = evaluation.select_tau(
                    result.full_df, result.camp, result.pattern_df,
                    result.accounts_by_campaign, scorer,
                    tau_grid=tau_grid, lookback_h=lookback, seed=args.seed,
                    scorer_name=name,
                )
            chosen[name] = tau
            for row in curve:
                curve_rows.append({"scorer": name, **row})
            tau_choices.append(
                {
                    "scorer": name,
                    "lookback_h": lookback,
                    "chosen_tau": tau,
                    "selected_on": "val",
                    "criterion": (
                        "max campaign-level F1; ties by higher precision, then "
                        "fewer false alarms, then higher tau"
                    ),
                    "grid": list(tau_grid),
                    "seed": args.seed,
                }
            )
            print(f"  chosen tau = {tau} (campaign-F1 on validation)")
            print(
                f"  {'tau':>6} {'precision':>10} {'recall':>8} {'F1':>8} "
                f"{'hits':>7} {'FA':>10} {'FA/day':>10}"
            )
            for row in curve:
                print(
                    f"  {row['tau']:>6} {row['campaign_precision']:>10.3f} "
                    f"{row['campaign_recall']:>8.3f} {row['campaign_f1']:>8.3f} "
                    f"{row['hits']:>7,} {row['false_alarms']:>10,} "
                    f"{row['false_alarms_per_day']:>10,.1f}"
                )

            # the operating curve, saved for plotting
            for point in evaluation.recall_vs_false_alarms(curve):
                operating_rows.append({"scorer": name, **point})

            # --- alert budgets ------------------------------------------
            # Recall alone can be bought by alerting more, so recall and
            # lead time are also reported at thresholds an analyst could
            # actually live with.
            for budget in evaluation.FALSE_ALARM_BUDGETS:
                budget_tau = evaluation.select_tau_for_budget(curve, budget)
                if budget_tau is None:
                    cheapest = min(row["false_alarms_per_day"] for row in curve)
                    print(
                        f"  budget {budget}/day: UNREACHABLE on this grid "
                        f"(cheapest tau gives {cheapest:,.1f}/day)"
                    )
                    budget_rows.append(
                        {
                            "scorer": name, "lookback_h": lookback,
                            "budget_per_day": budget, "tau": None,
                            "reachable": False, "split": None,
                            "campaign_recall": None, "median_lead_time_h": None,
                            "false_alarms_per_day": None,
                            "note": f"cheapest tau on the grid gives {cheapest:,.1f}/day",
                        }
                    )
                    continue

                print(f"  budget {budget}/day: tau = {budget_tau}")
                for split in splits:
                    with step(
                        f"{name} at budget {budget}/day on {split}, L={lookback}h"
                    ):
                        at_budget = evaluation.evaluate_split(
                            result.full_df, result.camp, result.pattern_df,
                            result.accounts_by_campaign, split, scorer,
                            tau=budget_tau, lookback_h=lookback, seed=args.seed,
                            scorer_name=name,
                        )
                    summary = evaluation.summarize(
                        at_budget, subset="all", bootstrap_seed=args.seed,
                        n_resamples=args.bootstrap,
                    )
                    budget_rows.append(
                        {
                            "scorer": name, "lookback_h": lookback,
                            "budget_per_day": budget, "tau": budget_tau,
                            "reachable": True, "split": split,
                            "campaign_recall": summary["campaign_recall"],
                            "median_lead_time_h": summary["median_lead_time_h"],
                            "median_normalized_lead_time": summary[
                                "median_normalized_lead_time"
                            ],
                            "median_frac_observed_at_detection": summary[
                                "median_frac_observed_at_detection"
                            ],
                            "false_alarms_per_day": summary["false_alarms_per_day"],
                            "n_campaigns": summary["n_campaigns"],
                            "n_detected": summary["n_detected"],
                            "note": "",
                        }
                    )

        # --- the ceiling first -------------------------------------------
        # Every scorer is reported on `oracle_reachable` as well, which is
        # the set of campaigns the oracle detects at this lookback and
        # split, and against the oracle's recall on the same subset. So the
        # oracle has to be evaluated before anything can be compared to it.
        # Kept and reused below rather than evaluated twice.
        oracle_evaluated: dict[tuple[int, str], object] = {}
        oracle_reachable: dict[tuple[int, str], list[int]] = {}
        oracle_recall: dict[tuple[int, str, str], float | None] = {}
        for split in splits:
            with step(f"ceiling: oracle on {split}, L={lookback}h"):
                evaluated = evaluation.evaluate_split(
                    result.full_df, result.camp, result.pattern_df,
                    result.accounts_by_campaign, split, oracle,
                    tau=chosen["oracle"], lookback_h=lookback, seed=args.seed,
                    scorer_name="oracle",
                )
            oracle_evaluated[(lookback, split)] = evaluated
            reachable = [o.campaign_id for o in evaluated.outcomes if o.detected]
            oracle_reachable[(lookback, split)] = reachable
            for subset in constants.TEST_SUBSETS:
                oracle_recall[(lookback, split, subset)] = evaluation.summarize(
                    evaluated, subset=subset, bootstrap_seed=args.seed,
                    n_resamples=args.bootstrap, oracle_reachable=reachable,
                )["campaign_recall"]
            print(
                f"  {split}: oracle reaches {len(reachable)}/"
                f"{len(evaluated.outcomes)} campaigns; that set is the "
                f"`oracle_reachable` denominator"
            )

        # --- evaluate each horizon at the frozen tau ---------------------
        for name, scorer in (("oracle", oracle), ("random", make_random(args.seed))):
            tau = chosen[name]
            for split in splits:
                if name == "oracle":
                    evaluated = oracle_evaluated[(lookback, split)]
                else:
                    with step(f"evaluate {name} on {split}, L={lookback}h, tau={tau}"):
                        evaluated = evaluation.evaluate_split(
                            result.full_df, result.camp, result.pattern_df,
                            result.accounts_by_campaign, split, scorer,
                            tau=tau, lookback_h=lookback, seed=args.seed,
                            scorer_name=name,
                        )
                for subset in constants.TEST_SUBSETS:
                    summary_rows.append(
                        {
                            "lookback_h": lookback,
                            **evaluation.summarize(
                                evaluated, subset=subset,
                                bootstrap_seed=args.seed, n_resamples=args.bootstrap,
                                oracle_reachable=oracle_reachable[(lookback, split)],
                                oracle_recall=oracle_recall[
                                    (lookback, split, subset)
                                ],
                            ),
                        }
                    )
                if name == "oracle":
                    for attribute in ("base_type", "group"):
                        for row in evaluation.summarize_by(evaluated, attribute):
                            breakdown_rows.append(
                                {
                                    "lookback_h": lookback, "split": split,
                                    "attribute": attribute,
                                    "value": row[attribute],
                                    **{k: v for k, v in row.items() if k != attribute},
                                }
                            )

    # --- report ---------------------------------------------------------
    def fmt(value, spec=".2f"):
        return format(value, spec) if value is not None else "-"

    print("\n" + "=" * 126)
    print(
        f"{'L':>3} {'split':<7}{'scorer':<8}{'subset':<20}{'tau':>5}{'camp':>5}{'det':>5}"
        f"{'recall':>8}{'vs ceil':>9}{'prec':>7}{'FA/day':>8}{'other':>7}{'ambig':>7}"
        f"{'lead_h':>9}{'norm':>7}{'frac':>7}"
    )
    print(
        "  'vs ceil' is recall as a fraction of the oracle's on the same subset: "
        "the honest denominator, since the oracle itself is well below 1.0."
    )
    print("-" * 126)
    for row in summary_rows:
        print(
            f"{row['lookback_h']:>3} {row['split']:<7}{row['scorer']:<8}"
            f"{row['test_subset']:<20}{row['tau']:>5}{row['n_campaigns']:>5}"
            f"{row['n_detected']:>5}{fmt(row['campaign_recall']):>8}"
            f"{fmt(row['recall_relative_to_ceiling'], '.3f'):>9}"
            f"{fmt(row['campaign_precision']):>7}{row['false_alarms_per_day']:>8.1f}"
            f"{row['other_split_hits']:>7}{row['ambiguous']:>7}"
            f"{fmt(row['median_lead_time_h'], '.1f'):>9}"
            f"{fmt(row['median_normalized_lead_time']):>7}"
            f"{fmt(row['median_frac_observed_at_detection']):>7}"
        )
    print("=" * 126)

    print("\nbootstrap 95% CIs (subset = all):")
    for row in summary_rows:
        if row["test_subset"] != "all":
            continue
        rl, rh = row["recall_ci"]
        ll, lh = row["median_lead_time_h_ci"]
        print(
            f"  L={row['lookback_h']:>2} {row['split']:<7}{row['scorer']:<8}"
            f" recall {fmt(row['campaign_recall'], '.3f')} "
            f"[{fmt(rl, '.3f')}, {fmt(rh, '.3f')}]"
            f"   median lead {fmt(row['median_lead_time_h'], '.1f')}h "
            f"[{fmt(ll, '.1f')}, {fmt(lh, '.1f')}]"
        )

    # --- the oracle ceiling ---------------------------------------------
    ceiling = [
        r for r in summary_rows
        if r["scorer"] == "oracle" and r["test_subset"] == "all"
    ]
    print(
        "\n=== ORACLE CEILING (best achievable from the laundering edges alone) ==="
    )
    for row in ceiling:
        print(
            f"  L={row['lookback_h']:>2}h {row['split']:<7} "
            f"recall {fmt(row['campaign_recall'], '.3f')}  "
            f"median lead {fmt(row['median_lead_time_h'], '.1f')}h  "
            f"median normalized {fmt(row['median_normalized_lead_time'], '.3f')}  "
            f"median frac observed {fmt(row['median_frac_observed_at_detection'], '.3f')}"
        )
    print(
        "  A reference, not an upper bound. The rule needs 3 of a campaign's"
    )
    print(
        "  accounts before a cluster can hit it, and the oracle reaches that"
    )
    print(
        "  from the laundering edges alone - but it keeps ALL of them, which"
    )
    print(
        "  can merge a campaign into a cluster too impure to match. A model"
    )
    print(
        "  keeping a different edge set can win those back; one does."
    )

    print("\n=== sanity verdict ===")
    ok = True
    for lookback in lookbacks:
        for split in splits:
            o = next(
                (r for r in summary_rows if r["scorer"] == "oracle"
                 and r["split"] == split and r["lookback_h"] == lookback
                 and r["test_subset"] == "all"), None,
            )
            r = next(
                (x for x in summary_rows if x["scorer"] == "random"
                 and x["split"] == split and x["lookback_h"] == lookback
                 and x["test_subset"] == "all"), None,
            )
            if not o or not r:
                continue
            o_recall = o["campaign_recall"] or 0.0
            r_recall = r["campaign_recall"] or 0.0
            verdict = "OK" if o_recall > 0.5 and o_recall > r_recall + 0.2 else "SUSPICIOUS"
            ok &= verdict == "OK"
            print(
                f"  L={lookback:>2} {split:<7} oracle {o_recall:.2f} vs "
                f"random {r_recall:.2f}  -> {verdict}"
            )
    if not ok:
        print(
            "  SUSPICIOUS means the evaluation code needs a look before any "
            "model is trained on top of it."
        )

    if budget_rows:
        print("\n" + "=" * 110)
        print("AT FIXED FALSE-ALARM BUDGETS (tau chosen on validation)")
        print("=" * 110)
        print(
            f"  {'L':>3} {'scorer':<8}{'budget/day':>11}{'tau':>7}  {'split':<8}"
            f"{'recall':>8}{'lead_h':>9}{'FA/day':>10}"
        )
        for row in budget_rows:
            if not row["reachable"]:
                print(
                    f"  {row['lookback_h']:>3} {row['scorer']:<8}"
                    f"{row['budget_per_day']:>11}  unreachable - {row['note']}"
                )
                continue
            print(
                f"  {row['lookback_h']:>3} {row['scorer']:<8}"
                f"{row['budget_per_day']:>11}{row['tau']:>7}  {row['split']:<8}"
                f"{fmt(row['campaign_recall']):>8}"
                f"{fmt(row['median_lead_time_h'], '.1f'):>9}"
                f"{row['false_alarms_per_day']:>10,.1f}"
            )
        print("=" * 110)
        print(
            "  Recall alone can be bought by alerting more; these rows are what "
            "an analyst could actually work with."
        )

    summary_frame = pd.DataFrame(summary_rows)
    summary_frame.to_csv(out / "evaluate_scorers.csv", index=False)
    if budget_rows:
        pd.DataFrame(budget_rows).to_csv(out / "evaluate_scorers_budgets.csv", index=False)
    if operating_rows:
        pd.DataFrame(operating_rows).to_csv(
            out / "evaluate_scorers_recall_vs_fa.csv", index=False
        )
    pd.DataFrame(curve_rows).to_csv(out / "evaluate_scorers_tau_curve.csv", index=False)
    pd.DataFrame(breakdown_rows).to_csv(out / "evaluate_scorers_breakdown.csv", index=False)

    (out / "evaluate_scorers.json").write_text(
        json.dumps(
            {
                "lookbacks": lookbacks,
                "splits": splits,
                "seed": args.seed,
                "bootstrap_resamples": args.bootstrap,
                "tau_selection": tau_choices,
                "tau_curve": curve_rows,
                "false_alarm_budgets": list(evaluation.FALSE_ALARM_BUDGETS),
                "budget_results": budget_rows,
                "recall_vs_false_alarms": operating_rows,
                "summary": summary_rows,
                "oracle_breakdown": breakdown_rows,
                "oracle_ceiling": ceiling,
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    (out / "evaluate_scorers.md").write_text(
        "\n".join(
            [
                "# Sanity scorers on the full dataset",
                "",
                "The oracle scores each edge with its true label; random scores",
                "uniformly. They validate the evaluation code before any model",
                "exists to blame for a bad number.",
                "",
                f"- seed: {args.seed}",
                f"- lookbacks: {lookbacks}",
                f"- bootstrap resamples: {args.bootstrap}",
                "",
                "## How tau was chosen",
                "",
                "On **validation only**, maximising campaign-level F1. Ties are",
                "broken by higher precision, then fewer false alarms, then the",
                "higher tau. The oracle's scores are 0/1, so any tau in",
                "(0, 1] is equivalent for it; it is selected the same way anyway so",
                "both scorers are treated identically.",
                "",
                _markdown_table(pd.DataFrame(tau_choices)),
                "",
                "## Precision / recall vs tau (validation)",
                "",
                _markdown_table(pd.DataFrame(curve_rows)),
                "",
                "## Results at the primary tau",
                "",
                _markdown_table(summary_frame),
                "",
                "## At fixed false-alarm budgets",
                "",
                "Recall alone can be inflated by alerting more, so recall and",
                "lead time are also reported at thresholds an analyst could live",
                "with. Tau per budget is the lowest on the grid whose validation",
                "alarm rate stays inside it.",
                "",
                (
                    _markdown_table(pd.DataFrame(budget_rows))
                    if budget_rows else "_none_"
                ),
                "",
                "## Recall vs false alarms per day (validation)",
                "",
                "The operating curve, for plotting.",
                "",
                (
                    _markdown_table(pd.DataFrame(operating_rows))
                    if operating_rows else "_none_"
                ),
                "",
                "## Oracle ceiling",
                "",
                "The best lead time achievable under the frozen matching rule",
                "**from the laundering edges alone**: no cluster can hit a",
                "campaign before three of its accounts are visible. A reference,",
                "not an upper bound - the oracle keeps every laundering edge, so",
                "a model keeping fewer can occasionally form a cluster the",
                "oracle's merges away.",
                "",
                _markdown_table(pd.DataFrame(ceiling)),
                "",
                "## Oracle breakdown by base_type and group",
                "",
                _markdown_table(pd.DataFrame(breakdown_rows)),
                "",
                "## Timing",
                "",
                steps_markdown(),
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"\nWrote {out / 'evaluate_scorers.md'} (+ .json, .csv, tau curve, breakdown)")
    return 0 if ok else 1


def command_oracle_diagnose(args: argparse.Namespace) -> int:
    """Explain every campaign the oracle misses, and what its false alarms are.

    The oracle has perfect information, so a miss is never a scoring
    failure — it is a property of the campaign's shape in time, or of the
    matching rule meeting a graph that does not cooperate. This says which,
    per campaign, and changes nothing.
    """
    import pandas as pd

    from fraudcamp import constants, evaluation, pipeline
    from fraudcamp.evaluation import scorers

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    lookbacks = (
        [int(v) for v in args.lookbacks.split(",")] if args.lookbacks
        else list(constants.LOOKBACKS_H)
    )

    with step("build pipeline"):
        result = pipeline.build(Path(args.config))
    print(f"  rows: {len(result.full_df):,}, campaigns: {len(result.camp):,}")

    def oracle(window, t):
        return scorers.oracle_scores(window["Is Laundering"].to_numpy())

    unassigned = result.full_df[
        (result.full_df["Is Laundering"] == 1) & (result.full_df["campaign_id"] == -1)
    ]
    unassigned_accounts = set(unassigned["src"]) | set(unassigned["dst"])

    diagnoses: list[dict] = []
    outcomes_by: dict[tuple[int, str], list] = {}
    false_alarms: list[dict] = []
    coverage: list[dict] = []

    for lookback in lookbacks:
        for split in splits:
            with step(f"oracle on {split}, L={lookback}h"):
                evaluated = evaluation.evaluate_split(
                    result.full_df, result.camp, result.pattern_df,
                    result.accounts_by_campaign, split, oracle,
                    tau=scorers.SANITY_TAU["oracle"], lookback_h=lookback,
                    seed=args.seed, scorer_name="oracle",
                )
            outcomes_by[(lookback, split)] = evaluated.outcomes
            missed = [o.campaign_id for o in evaluated.outcomes if not o.detected]
            total = len(evaluated.outcomes)
            coverage.append(
                {
                    "lookback_h": lookback, "split": split,
                    "n_campaigns": total,
                    "n_detected": total - len(missed),
                    "n_missed": len(missed),
                    "miss_rate": round(len(missed) / total, 4) if total else None,
                }
            )
            print(
                f"  {split}: {total - len(missed)}/{total} detected, "
                f"{len(missed)} missed ({len(missed) / total:.1%})"
                if total else f"  {split}: no campaigns"
            )

            if missed:
                with step(f"diagnose {len(missed)} misses on {split}, L={lookback}h"):
                    diagnoses.extend(
                        evaluation.diagnose_misses(
                            result.full_df, result.camp,
                            result.accounts_by_campaign, missed, split, lookback,
                        )
                    )

            with step(f"characterise false alarms on {split}, L={lookback}h"):
                false_alarms.extend(
                    evaluation.diagnose_false_alarms(
                        result.full_df, result.accounts_by_campaign,
                        unassigned_accounts, split, lookback,
                        limit=args.false_alarm_limit,
                    )
                )

    paired: list[dict] = []
    paired_notes: list[str] = []
    for split in splits:
        for earlier, later in zip(lookbacks, lookbacks[1:]):
            a = outcomes_by.get((earlier, split))
            b = outcomes_by.get((later, split))
            if not a or not b:
                continue
            comparison = evaluation.paired_lead_time_comparison(
                a, b, f"L={earlier}h", f"L={later}h", split=split,
                bootstrap_seed=args.seed,
            )
            paired.append(comparison.as_dict())
            paired_notes.append(evaluation.describe_paired_comparison(comparison))

    if paired:
        print("\n" + "=" * 96)
        print("PAIRED LEAD-TIME COMPARISON BETWEEN LOOKBACKS")
        print("=" * 96)
        print("  Earliness is compared only on campaigns BOTH lookbacks detect.")
        print("  Comparing two median lead times is invalid: each median is taken")
        print("  over a different set of campaigns, and the extra campaigns a")
        print("  longer lookback reaches are the slow ones detected late, which")
        print("  drags its median down even when nothing got later. Coverage is")
        print("  reported separately, as the campaigns each one finds alone.")
        for row, note in zip(paired, paired_notes):
            print(
                f"\n  {row['split']}  {row['label_a']} vs {row['label_b']}  "
                f"(positive = {row['label_b']} earlier)"
            )
            print(f"    {note}")
            print(
                f"    sign counts: {row['label_b']} earlier {row['n_b_earlier']}, "
                f"{row['label_a']} earlier {row['n_a_earlier']}, tied {row['n_tied']}"
            )
            if row["only_b_campaigns"]:
                print(f"    only {row['label_b']}: {row['only_b_campaigns']}")
            if row["only_a_campaigns"]:
                print(f"    only {row['label_a']}: {row['only_a_campaigns']}")
        pd.DataFrame(paired).to_csv(out / "oracle_diagnose_paired.csv", index=False)
        print(f"\nWrote {out / 'oracle_diagnose_paired.csv'}")

    if not diagnoses:
        print("\nThe oracle missed nothing; there is nothing to diagnose.")
        return 0

    frame = pd.DataFrame(diagnoses)

    print("\n" + "=" * 96)
    print("MISSES BY REASON")
    print("=" * 96)
    by_reason = (
        frame.groupby(["lookback_h", "split", "reason"]).size().reset_index(name="n")
    )
    for row in by_reason.itertuples():
        print(f"  L={row.lookback_h:>2} {row.split:<7} {row.reason:<20} {row.n:>4}")

    print("\n--- by reason, pooled over splits ---")
    for row in frame.groupby(["lookback_h", "reason"]).size().reset_index(name="n").itertuples():
        print(f"  L={row.lookback_h:>2} {row.reason:<20} {row.n:>4}")

    print("\n--- by base_type ---")
    for row in (
        frame.groupby(["lookback_h", "base_type", "reason"]).size()
        .reset_index(name="n").itertuples()
    ):
        print(f"  L={row.lookback_h:>2} {row.base_type:<16} {row.reason:<20} {row.n:>4}")

    print("\n--- by group ---")
    for row in (
        frame.groupby(["lookback_h", "group", "reason"]).size()
        .reset_index(name="n").itertuples()
    ):
        print(f"  L={row.lookback_h:>2} {row.group:<16} {row.reason:<20} {row.n:>4}")

    disconnected = frame[frame["reason"] == "structurally_disconnected"]
    if not disconnected.empty:
        print("\n--- structurally disconnected: beyond ANY lookback ---")
        print(
            "  Pooling every own edge before the deadline, with no window at all,"
        )
        print(
            "  these never connect 3 accounts. No lookback can reach them, so they"
        )
        print("  are a property of the campaign and a hard floor on the ceiling.")
        print(
            f"  pooled connected accounts: median "
            f"{disconnected['max_connected_all_edges'].median():.1f}, "
            f"max {disconnected['max_connected_all_edges'].max()} "
            f"(the rule needs 3)"
        )
        print(
            f"  n_accounts: median {disconnected['n_accounts'].median():.1f}; "
            f"n_txn: median {disconnected['n_txn'].median():.1f}; "
            f"duration_h: median {disconnected['duration_h'].median():.1f}"
        )
        print("  by base_type:")
        for base_type, n in (
            disconnected.groupby("base_type").size().sort_values(ascending=False).items()
        ):
            print(f"    {base_type:<16} {n:>4}")
        print("  by group:")
        for group, n in disconnected.groupby("group").size().items():
            print(f"    {group:<16} {n:>4}")

    slow = frame[frame["reason"] == "slow"]
    if not slow.empty:
        print("\n--- slow: connects, but never inside one window ---")
        print(
            "  The evidence exists and arrives too spread out, so a longer lookback"
        )
        print("  may reach these. The transaction gap says whether it could.")
        print(
            f"  pooled connected accounts: median "
            f"{slow['max_connected_all_edges'].median():.1f} "
            f"(>= 3 by definition); best inside one window: median "
            f"{slow['max_connected_own_accounts'].median():.1f}"
        )
        print(
            f"  n_txn: median {slow['n_txn'].median():.1f}; "
            f"duration_h: median {slow['duration_h'].median():.1f}"
        )
        print(
            f"  largest transaction gap: median {slow['max_txn_gap_h'].median():.1f}h; "
            f"gap exceeds the lookback in "
            f"{int(slow['gap_exceeds_lookback'].sum())}/{len(slow)} cases"
        )
        print("  by base_type:")
        for base_type, n in (
            slow.groupby("base_type").size().sort_values(ascending=False).items()
        ):
            print(f"    {base_type:<16} {n:>4}")
        print("  by group:")
        for group, n in slow.groupby("group").size().items():
            print(f"    {group:<16} {n:>4}")

    impure = frame[frame["reason"] == "purity_failure"]
    if not impure.empty:
        print("\n--- purity failures: what did they merge with? ---")
        print(
            f"  best cluster purity: median "
            f"{impure['best_cluster_purity'].median():.3f}"
        )
        print(
            f"  merged with another campaign: "
            f"{int((impure['merged_with_campaigns'] > 0).sum())}/{len(impure)}"
        )
        print(
            f"  merged with unassigned laundering: "
            f"{int((impure['merged_with_unassigned'] > 0).sum())}/{len(impure)}"
        )
        both = impure[
            (impure["merged_with_campaigns"] > 0) & (impure["merged_with_unassigned"] > 0)
        ]
        print(f"  merged with both: {len(both)}/{len(impure)}")

    if false_alarms:
        fa_frame = pd.DataFrame(false_alarms)
        print("\n" + "=" * 96)
        print("WHAT THE ORACLE'S FALSE ALARMS ARE")
        print("=" * 96)
        print(
            "  Every cluster the oracle forms is made of real laundering edges, so a"
        )
        print(
            "  false alarm is laundering the matching rule could not attribute to a"
        )
        print("  campaign of the split being scored, and that was not majority")
        print("  unassigned either.")
        print(f"\n  sampled clusters: {len(fa_frame):,}")
        print(f"  cluster size: median {fa_frame['cluster_size'].median():.1f}, "
              f"max {fa_frame['cluster_size'].max()}")
        print(
            f"  accounts belonging to some campaign: median "
            f"{fa_frame['accounts_in_some_campaign'].median():.1f}"
        )
        print(
            f"  campaigns touched per cluster: median "
            f"{fa_frame['campaigns_touched'].median():.1f}, "
            f"max {fa_frame['campaigns_touched'].max()}"
        )
        print(
            "\n  The rule has two conditions and a false alarm fails at least one:"
        )
        print(
            "  purity, >= 0.50 of the CLUSTER's accounts belonging to one campaign,"
        )
        print(
            "  and coverage, >= 3 of that CAMPAIGN's accounts being in the cluster."
        )
        print("  Each is reported against its own threshold:")
        print(
            f"    best purity:   median "
            f"{fa_frame['best_purity_fraction'].median():.3f} (threshold 0.50)"
        )
        print(
            f"    best coverage: median "
            f"{fa_frame['best_coverage_accounts'].median():.1f} accounts "
            f"(threshold 3)"
        )
        print("  which condition was binding:")
        for condition, n in fa_frame.groupby("fails").size().items():
            meaning = {
                "coverage": "pure enough, too few of the campaign's accounts",
                "purity": "enough of the campaign, too diluted by other accounts",
                "both": "neither condition met",
                "no_campaign_accounts": "touches no campaign account at all",
            }.get(condition, "")
            print(
                f"    {condition:<22} {n:>4}  "
                f"({n / len(fa_frame):.0%})  {meaning}"
            )
        print(
            f"  unassigned-laundering accounts per cluster: median "
            f"{fa_frame['accounts_unassigned_laundering'].median():.1f}"
        )
    else:
        fa_frame = pd.DataFrame()
        print("\nNo oracle false alarms were found to characterise.")

    frame.to_csv(out / "oracle_diagnose.csv", index=False)
    if not fa_frame.empty:
        fa_frame.to_csv(out / "oracle_diagnose_false_alarms.csv", index=False)
    pd.DataFrame(coverage).to_csv(out / "oracle_diagnose_coverage.csv", index=False)

    (out / "oracle_diagnose.json").write_text(
        json.dumps(
            {
                "lookbacks": lookbacks,
                "splits": splits,
                "coverage": coverage,
                "paired_lead_time": paired,
                "paired_lead_time_notes": paired_notes,
                "reason_counts": by_reason.to_dict(orient="records"),
                "diagnoses": diagnoses,
                "false_alarm_sample": false_alarms,
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    (out / "oracle_diagnose.md").write_text(
        "\n".join(
            [
                "# Why the oracle misses campaigns",
                "",
                "The oracle scores every edge with its true label, so a miss is",
                "never a scoring failure. It is a property of the campaign's shape",
                "in time, or of the matching rule meeting a graph that does not",
                "cooperate. **Diagnosis only — the matching rule is unchanged.**",
                "",
                "## Coverage",
                "",
                _markdown_table(pd.DataFrame(coverage)),
                "",
                "## Paired lead-time comparison between lookbacks",
                "",
                "Earliness is compared **only on the campaigns both lookbacks",
                "detect**. Two median lead times cannot be compared directly:",
                "each median is over a different set of campaigns, and the extra",
                "campaigns a longer lookback reaches are the slow ones detected",
                "late, so its median falls even when no campaign got later.",
                "Coverage is a separate question, reported as the campaigns each",
                "lookback finds that the other misses. A positive difference",
                "means the second lookback was earlier.",
                "",
                _markdown_table(pd.DataFrame(paired)) if paired else "_not computed_",
                "",
                *(["- " + note for note in paired_notes] if paired_notes else []),
                "",
                "## Misses by reason",
                "",
                "| reason | meaning |",
                "|---|---|",
                "| `structurally_disconnected` | pooling every own edge before "
                "the deadline, with no window at all, its largest connected set of "
                "accounts is still under 3 - no lookback can ever detect it |",
                "| `slow` | pooled, its own edges do connect 3+ accounts, but never "
                "inside a single window before the deadline - a longer lookback "
                "may reach it |",
                "| `purity_failure` | a 3+ fragment did form, but the cluster it sat "
                "in was under half the campaign's own accounts |",
                "| `late_only` | a matching cluster existed, but only after the "
                "deadline — censoring, not sparsity |",
                "| `unexplained` | none of the above; would mean the diagnosis and "
                "the evaluation disagree |",
                "",
                _markdown_table(by_reason),
                "",
                "## By base_type",
                "",
                _markdown_table(
                    frame.groupby(["lookback_h", "base_type", "reason"]).size()
                    .reset_index(name="n")
                ),
                "",
                "## By group",
                "",
                _markdown_table(
                    frame.groupby(["lookback_h", "group", "reason"]).size()
                    .reset_index(name="n")
                ),
                "",
                "## Every missed campaign",
                "",
                _markdown_table(frame),
                "",
                "## What the false alarms are",
                "",
                _markdown_table(fa_frame) if not fa_frame.empty else "_none found_",
                "",
                "## Timing",
                "",
                steps_markdown(),
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"\nWrote {out / 'oracle_diagnose.md'} (+ .json and up to 4 CSVs)")
    return 0


def command_make_sample(args: argparse.Namespace) -> int:
    """Build the 1% development sample from the full data (runs on Kaggle).

    Keeps every transaction named in the pattern file plus a seeded random
    1% of the rest, and copies the pattern file unchanged. Download the two
    files into backend/data/sample/ afterwards.
    """
    sys.path.insert(0, str(BACKEND / "scripts"))
    from make_sample import build_sample

    from fraudcamp import load_data

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    config = load_data.load_config(Path(args.config))
    trans_csv = load_data.resolve_path(Path(args.config), config["data"]["trans_csv"])
    patterns_txt = load_data.resolve_path(Path(args.config), config["data"]["patterns_txt"])

    with step("build the 1% sample"):
        written = build_sample(trans_csv, patterns_txt, out)
    for path in written:
        print(f"  {path}: {path.stat().st_size / (1024 * 1024):,.2f} MB")
    print("\nDownload both files into backend/data/sample/.")
    return 0



# --------------------------------------------------------------------------
# stage 3.3: the XGBoost baseline
# --------------------------------------------------------------------------


def _model_dir(args: argparse.Namespace, variant: str, lookback: int, seed: int) -> Path:
    """Where one trained booster lives.

    Under `--out` so it survives in /kaggle/working between the `train` and
    `evaluate` steps of one session, and can be downloaded with the reports.
    """
    root = Path(args.model_dir) if args.model_dir else Path(args.out) / "models"
    return root / f"{variant}_L{lookback}_s{seed}"


def _requested(args: argparse.Namespace):
    """The (variants, lookbacks, seeds) this invocation covers."""
    from fraudcamp import constants
    from fraudcamp.models import xgb_baseline

    variants = (
        [v.strip() for v in args.variants.split(",") if v.strip()]
        if args.variants
        else list(xgb_baseline.MODEL_VARIANTS)
    )
    unknown = [v for v in variants if v not in xgb_baseline.MODEL_VARIANTS]
    if unknown:
        raise SystemExit(
            f"unknown variant(s) {unknown}; expected "
            f"{sorted(xgb_baseline.MODEL_VARIANTS)}"
        )
    lookbacks = (
        [int(v) for v in args.lookbacks.split(",")] if args.lookbacks
        else list(constants.LOOKBACKS_H)
    )
    seeds = (
        [int(v) for v in args.seeds.split(",") if v.strip()] if args.seeds
        else list(xgb_baseline.MODEL_SEEDS)
    )
    return variants, lookbacks, seeds


def command_train(args: argparse.Namespace) -> int:
    """Train the baseline: both variants, both lookbacks, five seeds.

    Training pools every rule-3-valid training detection time into one
    matrix - 13 windows at L = 24, 9 at L = 48. Rule 3 matters here more
    than anywhere else: a silently clamped short window would train the
    model on a distribution it never meets at evaluation time.

    The matrix is built **once per lookback** and the no-format variant is a
    column slice of it, so the two variants see byte-identical windows,
    labels and weights. That is exactly what an ablation has to hold fixed,
    and on the full data it also saves re-featurising millions of rows.

    No threshold is chosen here and no evaluation horizon is touched.
    """
    import pandas as pd

    from fraudcamp import pipeline
    from fraudcamp.models import xgb_baseline

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    variants, lookbacks, seeds = _requested(args)

    with step("build pipeline"):
        result = pipeline.build(Path(args.config))
    print(
        f"  rows: {len(result.full_df):,}, campaigns: {len(result.camp):,}, "
        f"laundering rate {result.full_df['Is Laundering'].mean():.4%}"
    )
    print(
        f"\ntraining {len(variants)} variant(s) x {len(lookbacks)} lookback(s) "
        f"x {len(seeds)} seed(s) = {len(variants) * len(lookbacks) * len(seeds)} "
        f"boosters"
    )
    print("hyperparameters, identical for every variant, lookback and seed")
    print("(tuning per configuration would confound the comparison with")
    print("tuning effort):")
    for key, value in vars(xgb_baseline.XGBParams()).items():
        if key != "seed":
            print(f"  {key:<18} {value}")

    report: list[dict] = []
    window_rows: list[dict] = []
    importance_rows: list[dict] = []

    for lookback in lookbacks:
        print(f"\n{'=' * 78}")
        print(f"L = {lookback}h")
        print("=" * 78)

        with step(f"build training matrix, L={lookback}h"):
            data = xgb_baseline.build_training_data(result.full_df, lookback)
        print(
            f"  {data.n_rows:,} rows x {data.matrix.shape[1]} features over "
            f"{len(data.times)} windows; {data.n_positive:,} positive "
            f"({data.positive_rate:.4%}); {data.memory_mb():,.0f} MB"
        )
        print("  per-window class weight (n_negative / n_positive):")
        for row in data.per_window:
            window_rows.append({"lookback_h": lookback, **row})
            print(
                f"    {row['t']}  {row['n_edges']:>9,} edges  "
                f"{row['n_positive']:>6,} pos  weight {row['class_weight']:>9,.1f}"
            )

        for variant in variants:
            variant_data = data.for_variant(variant)
            dropped = variant_data.dropped
            print(
                f"\n  --- {variant}: {variant_data.matrix.shape[1]} features"
                + (f", dropped {len(dropped)}: {', '.join(dropped)}" if dropped
                   else ", nothing dropped")
            )
            for seed in seeds:
                with step(f"train {variant}, L={lookback}h, seed={seed}"):
                    model = xgb_baseline.train_baseline(
                        result.full_df, lookback,
                        params=xgb_baseline.XGBParams(seed=seed),
                        data=variant_data, variant=variant,
                    )
                directory = _model_dir(args, variant, lookback, seed)
                model.save(directory)
                report.append(
                    {
                        "variant": variant, "lookback_h": lookback, "seed": seed,
                        "model_dir": str(directory),
                        **{
                            k: v for k, v in model.training.items()
                            if k not in ("per_window", "dropped_columns")
                        },
                        "n_dropped_columns": len(dropped),
                    }
                )
                if seed == seeds[0]:
                    top = xgb_baseline.feature_importance(model, top=20)
                    for row in top:
                        importance_rows.append(
                            {"variant": variant, "lookback_h": lookback,
                             "seed": seed, **row}
                        )
                    print("    top features by gain (seed "
                          f"{seed}, reported for one seed only):")
                    for row in top[:8]:
                        print(f"      {row['feature']:<30} {row['share']:>7.1%}")

    frame = pd.DataFrame(report)
    frame.to_csv(out / "train_baseline.csv", index=False)
    pd.DataFrame(window_rows).to_csv(out / "train_baseline_windows.csv", index=False)
    pd.DataFrame(importance_rows).to_csv(
        out / "train_baseline_importance.csv", index=False
    )
    (out / "train_baseline.json").write_text(
        json.dumps(
            {
                "params": vars(xgb_baseline.XGBParams()),
                "variants": variants,
                "lookbacks": lookbacks,
                "seeds": seeds,
                "models": report,
                "windows": window_rows,
                "importance": importance_rows,
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    (out / "train_baseline.md").write_text(
        _NEWLINE.join(
            [
                "# XGBoost baseline: training",
                "",
                "The non-graph control. Same windows, same causal bounds and the",
                "same features as the GNN will see; each transaction is an",
                "independent row. No threshold is chosen here.",
                "",
                "Two variants, identical in every respect except the columns the",
                "second drops: `xgboost_centralized` and",
                "`xgboost_centralized_no_format`, the latter without the payment",
                "format one-hots. In this synthetic data laundering is strongly",
                "linked to format, which is an allowed input but a shortcut a",
                "model can take instead of learning transactional structure, so",
                "every model is reported with and without it.",
                "",
                "## Hyperparameters",
                "",
                _markdown_table(
                    pd.DataFrame(
                        [
                            {"parameter": k, "value": v}
                            for k, v in vars(xgb_baseline.XGBParams()).items()
                        ]
                    )
                ),
                "",
                "## Models",
                "",
                _markdown_table(frame),
                "",
                "## Training windows",
                "",
                _markdown_table(pd.DataFrame(window_rows)),
                "",
                "## Feature importance (gain, one seed, report only)",
                "",
                "Never used to select features: that would make the variants'",
                "feature sets differ by something other than the ablation.",
                "",
                _markdown_table(pd.DataFrame(importance_rows)),
                "",
                "## Timing",
                "",
                steps_markdown(),
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"\nWrote {out / 'train_baseline.md'} (+ .json and 3 CSVs)")
    print("Next: `evaluate` in the same session, which reads these models.")
    return 0


def _ablation(variant: str) -> str:
    """Which arm of the payment-format ablation a variant is.

    A cross-model comparison has to pair like with like: the GNN trained
    without the format columns belongs against the XGBoost trained without
    them, not against the full one. The variant names differ between models
    by design - a results table has to say which model it is - so this is
    the common axis they are matched on.
    """
    return "no_format" if variant.endswith("no_format") else "full"


def _table_scorer(table: dict):
    """A `scorer(window, t)` reading precomputed scores for that window.

    The row-count check is not paranoia: the scores are positional, so a
    table built for one window and applied to another would silently score
    the wrong transactions and still produce a plausible number.
    """
    import pandas as pd

    def score(window, t):
        scores = table.get(pd.Timestamp(t))
        if scores is None:
            raise KeyError(f"no cached score for {t}")
        if len(scores) != len(window):
            raise ValueError(
                f"cached scores for {t} cover {len(scores)} rows, window has "
                f"{len(window)}"
            )
        return scores

    return score


def _edge_metric_rows(full_df, scorer, splits, lookback: int, **extra) -> list[dict]:
    """Edge-level scoring quality for one model, over the window sets that matter.

    Two sets, and the distinction is the point:

    * `val_detection` - the **validation detection split**, the four windows
      the GNN's early stopping is allowed to see. XGBoost is measured on
      exactly those four so the two models' edge rankings are compared on
      the same windows, which is what says whether a campaign-level
      difference comes from the scores or from the clustering step.
    * each requested evaluation horizon, for the same question on test.

    It is nearly free: both commands have already scored these windows and
    cache the scores, so this reads them rather than recomputing.
    """
    from fraudcamp import evaluation, windows

    rows: list[dict] = []
    sets = {"val_detection": windows.full_lookback_detection_times("val", lookback)}
    for split in splits:
        sets[split] = windows.evaluation_detection_times(split)
    for name, times in sets.items():
        rows.extend(
            evaluation.edge_metrics_over_times(
                full_df, scorer, times, lookback_h=lookback,
                window_set=name, **extra,
            )
        )
    return rows


def command_evaluate(args: argparse.Namespace) -> int:
    """Score the trained baselines: tau on validation, then the horizons.

    Tau comes from the **model** grid, which reaches down to 0.05 because a
    class-weighted probabilistic model spreads its scores across the unit
    interval, unlike the 0/1 sanity scorers the old grid was built for. If a
    chosen tau still lands on an edge of that grid, this reports it and
    **stops**: extending the grid silently would change how every later
    model is thresholded, and that is a decision, not a detail.

    Everything is reported against the oracle, because the oracle - not 1.0
    - is what the laundering edges can yield under the frozen matching rule.
    It is a reference rather than an upper bound, so
    `recall_relative_to_ceiling` can exceed 1. Earliness is
    compared by the paired method only; two median lead times are never
    subtracted.
    """
    import pandas as pd

    from fraudcamp import constants, evaluation, pipeline, windows
    from fraudcamp.evaluation import scorers
    from fraudcamp.models import xgb_baseline

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    variants, lookbacks, seeds = _requested(args)
    tau_grid = (
        tuple(float(v) for v in args.tau_grid.split(","))
        if args.tau_grid
        else evaluation.MODEL_TAU_GRID
    )

    wanted = [
        (variant, lookback, seed)
        for variant in variants
        for lookback in lookbacks
        for seed in seeds
    ]
    missing = [
        str(_model_dir(args, *key)) for key in wanted
        if not _model_dir(args, *key).exists()
    ]
    if missing:
        print(
            "No trained model at:" + _NEWLINE
            + _NEWLINE.join("  " + m for m in missing)
            + _NEWLINE + "Run `train` first, in this session.",
            file=sys.stderr,
        )
        return 2

    with step("build pipeline"):
        result = pipeline.build(Path(args.config))
    print(f"  rows: {len(result.full_df):,}, campaigns: {len(result.camp):,}")
    print(f"  tau grid: {list(tau_grid)}")

    def oracle(window, t):
        return scorers.oracle_scores(window["Is Laundering"].to_numpy())

    summary_rows: list[dict] = []
    curve_rows: list[dict] = []
    tau_choices: list[dict] = []
    budget_rows: list[dict] = []
    operating_rows: list[dict] = []
    paired_rows: list[dict] = []
    paired_notes: list[str] = []
    model_outcomes: dict[tuple[str, int, int, str], list] = {}
    ceilings: dict[tuple[int, str], object] = {}
    reachable_by: dict[tuple[int, str], list[int]] = {}
    edge_taus: list[dict] = []
    # per-campaign records, cluster shapes and edge-level scoring quality.
    # Stage 3.3 kept none of these, which is why its results could not be
    # compared directly with the GNN's and had to be regenerated.
    outcome_rows: list[dict] = []
    cluster_rows: list[dict] = []
    edge_rows: list[dict] = []

    # the ceiling first: every model is reported against it, and it does not
    # depend on the model, so it is computed once per lookback and split
    for lookback in lookbacks:
        for split in splits:
            with step(f"ceiling: oracle on {split}, L={lookback}h"):
                ceiling = evaluation.evaluate_split(
                    result.full_df, result.camp, result.pattern_df,
                    result.accounts_by_campaign, split, oracle,
                    tau=scorers.SANITY_TAU["oracle"], lookback_h=lookback,
                    seed=args.seed, scorer_name="oracle",
                )
            ceilings[(lookback, split)] = ceiling
            reachable = [o.campaign_id for o in ceiling.outcomes if o.detected]
            reachable_by[(lookback, split)] = reachable
            print(
                f"  {split}: oracle reaches {len(reachable)}/"
                f"{len(ceiling.outcomes)}; that set is `oracle_reachable`"
            )
            for subset in constants.TEST_SUBSETS:
                summary_rows.append(
                    {
                        **evaluation.summarize(
                            ceiling, subset=subset, bootstrap_seed=args.seed,
                            n_resamples=args.bootstrap,
                            oracle_reachable=reachable,
                            oracle_recall=evaluation.summarize(
                                ceiling, subset=subset,
                                bootstrap_seed=args.seed,
                                n_resamples=args.bootstrap,
                                oracle_reachable=reachable,
                            )["campaign_recall"],
                        ),
                        # last, so they are not overwritten by the summary's
                        # own `seed` - the ceiling has no model seed
                        "variant": "oracle",
                        "lookback_h": lookback,
                        "seed": None,
                    }
                )

    for variant in variants:
        for lookback in lookbacks:
            for seed in seeds:
                print(f"\n{'=' * 78}")
                print(f"{variant}  L = {lookback}h  seed = {seed}")
                print("=" * 78)
                model = xgb_baseline.TrainedBaseline.load(
                    _model_dir(args, variant, lookback, seed)
                )
                # one cache per model: scores are reused across the tau
                # sweep, the budgets and the final evaluation, so each
                # window is featurised once instead of ~20 times
                cached = evaluation.CachingScorer(model.scorer(), lookback)

                # Warm the cache before the sweep, so the per-tau seconds
                # below are clustering cost alone. Otherwise the first tau
                # silently carries every window's featurisation and the
                # cost of the low thresholds cannot be read off the table.
                with step(
                    f"featurise validation windows: {variant}, L={lookback}h, "
                    f"seed={seed}"
                ):
                    for t in windows.evaluation_detection_times("val"):
                        window = windows.window_slice(result.full_df, t, lookback)
                        if len(window):
                            cached(window, t)

                with step(f"select tau: {variant}, L={lookback}h, seed={seed}"):
                    tau, curve = evaluation.select_tau(
                        result.full_df, result.camp, result.pattern_df,
                        result.accounts_by_campaign, cached,
                        tau_grid=tau_grid, lookback_h=lookback, seed=seed,
                        scorer_name=variant, cache_scores=False,
                    )
                tau_choices.append(
                    {
                        "variant": variant, "lookback_h": lookback, "seed": seed,
                        "chosen_tau": tau, "selected_on": "val",
                        "grid": list(tau_grid),
                        "at_grid_edge": evaluation.tau_is_at_grid_edge(tau, tau_grid),
                        "criterion": (
                            "max campaign-level F1; ties by higher precision, "
                            "then fewer false alarms, then higher tau"
                        ),
                    }
                )
                for row in curve:
                    curve_rows.append(
                        {"variant": variant, "seed": seed, **row}
                    )
                for point in evaluation.recall_vs_false_alarms(curve):
                    operating_rows.append(
                        {"variant": variant, "seed": seed, **point}
                    )

                print(f"  chosen tau = {tau} (campaign-F1 on validation)")
                print(
                    f"  {'tau':>6} {'prec':>9} {'recall':>8} {'F1':>8} "
                    f"{'FA/day':>12} {'seconds':>9}"
                )
                for row in curve:
                    print(
                        f"  {row['tau']:>6} {row['campaign_precision']:>9.3f} "
                        f"{row['campaign_recall']:>8.3f} {row['campaign_f1']:>8.3f} "
                        f"{row['false_alarms_per_day']:>12,.1f} "
                        f"{row['seconds']:>9,.1f}"
                    )
                print(
                    f"  windows featurised once each: {cached.cached_windows} "
                    f"(cache hits {cached.hits}, misses {cached.misses})"
                )
                if evaluation.tau_is_at_grid_edge(tau, tau_grid):
                    edge_taus.append(
                        {"variant": variant, "lookback_h": lookback,
                         "seed": seed, "chosen_tau": tau}
                    )
                    print(
                        f"  *** tau {tau} is at an EDGE of the grid "
                        f"{list(tau_grid)}: the optimum may lie beyond it ***"
                    )

                for budget in evaluation.FALSE_ALARM_BUDGETS:
                    budget_tau = evaluation.select_tau_for_budget(curve, budget)
                    if budget_tau is None:
                        cheapest = min(r["false_alarms_per_day"] for r in curve)
                        print(
                            f"  budget {budget}/day: UNREACHABLE on this grid "
                            f"(cheapest tau gives {cheapest:,.1f}/day)"
                        )
                        budget_rows.append(
                            {
                                "variant": variant, "lookback_h": lookback,
                                "seed": seed, "budget_per_day": budget,
                                "tau": None, "reachable": False, "split": None,
                                "campaign_recall": None,
                                "median_lead_time_h": None,
                                "false_alarms_per_day": None,
                                "note": (
                                    f"cheapest tau on the grid gives "
                                    f"{cheapest:,.1f}/day"
                                ),
                            }
                        )
                        continue
                    print(f"  budget {budget}/day: tau = {budget_tau}")
                    for split in splits:
                        with step(
                            f"{variant} at budget {budget}/day on {split}, "
                            f"L={lookback}h, seed={seed}"
                        ):
                            at_budget = evaluation.evaluate_split(
                                result.full_df, result.camp, result.pattern_df,
                                result.accounts_by_campaign, split, cached,
                                tau=budget_tau, lookback_h=lookback, seed=seed,
                                scorer_name=variant,
                            )
                        summary = evaluation.summarize(
                            at_budget, subset="all", bootstrap_seed=args.seed,
                            n_resamples=args.bootstrap,
                        )
                        tagged = {
                            "model": "xgboost", "variant": variant,
                            "ablation": _ablation(variant),
                            "operating_point": f"budget_{budget}",
                        }
                        outcome_rows.extend(
                            evaluation.outcome_records(at_budget, **tagged)
                        )
                        cluster_rows.extend(
                            evaluation.cluster_size_rows(at_budget, **tagged)
                        )
                        budget_rows.append(
                            {
                                "variant": variant, "lookback_h": lookback,
                                "seed": seed, "budget_per_day": budget,
                                "tau": budget_tau, "reachable": True,
                                "split": split,
                                "campaign_recall": summary["campaign_recall"],
                                "median_lead_time_h": summary["median_lead_time_h"],
                                "median_frac_observed_at_detection": summary[
                                    "median_frac_observed_at_detection"
                                ],
                                "false_alarms_per_day": summary[
                                    "false_alarms_per_day"
                                ],
                                "n_campaigns": summary["n_campaigns"],
                                "n_detected": summary["n_detected"],
                                "note": "",
                            }
                        )

                for split in splits:
                    ceiling = ceilings[(lookback, split)]
                    reachable = reachable_by[(lookback, split)]
                    with step(
                        f"evaluate {variant} on {split}, L={lookback}h, "
                        f"seed={seed}, tau={tau}"
                    ):
                        evaluated = evaluation.evaluate_split(
                            result.full_df, result.camp, result.pattern_df,
                            result.accounts_by_campaign, split, cached,
                            tau=tau, lookback_h=lookback, seed=seed,
                            scorer_name=variant,
                        )
                    model_outcomes[(variant, lookback, seed, split)] = (
                        evaluated.outcomes
                    )
                    tagged = {
                        "model": "xgboost", "variant": variant,
                        "ablation": _ablation(variant), "operating_point": "f1",
                    }
                    outcome_rows.extend(
                        evaluation.outcome_records(evaluated, **tagged)
                    )
                    cluster_rows.extend(
                        evaluation.cluster_size_rows(evaluated, **tagged)
                    )
                    for subset in constants.TEST_SUBSETS:
                        ceiling_recall = evaluation.summarize(
                            ceiling, subset=subset, bootstrap_seed=args.seed,
                            n_resamples=args.bootstrap,
                            oracle_reachable=reachable,
                        )["campaign_recall"]
                        summary_rows.append(
                            {
                                **evaluation.summarize(
                                    evaluated, subset=subset,
                                    bootstrap_seed=args.seed,
                                    n_resamples=args.bootstrap,
                                    oracle_reachable=reachable,
                                    oracle_recall=ceiling_recall,
                                ),
                                "variant": variant,
                                "lookback_h": lookback,
                                "seed": seed,
                            }
                        )

                    paired = evaluation.paired_lead_time_comparison(
                        ceiling.outcomes, evaluated.outcomes,
                        "oracle", variant, split=split, bootstrap_seed=args.seed,
                    )
                    paired_rows.append(
                        {
                            "comparison": "model_vs_oracle", "lookback_h": lookback,
                            "seed": seed, **paired.as_dict(),
                        }
                    )
                    paired_notes.append(
                        f"[{split}, L={lookback}h, seed {seed}, vs the ceiling] "
                        + evaluation.describe_paired_comparison(paired)
                    )

                # every window these need is already in the cache, so this
                # reads scores rather than recomputing them
                with step(
                    f"edge metrics: {variant}, L={lookback}h, seed={seed}"
                ):
                    edge_rows.extend(
                        _edge_metric_rows(
                            result.full_df, cached, splits, lookback,
                            model="xgboost", variant=variant,
                            ablation=_ablation(variant), seed=seed,
                        )
                    )
                pooled = [
                    row for row in edge_rows
                    if row.get("window") == "pooled" and row.get("seed") == seed
                    and row.get("variant") == variant
                    and row.get("lookback_h") == lookback
                ]
                for row in pooled:
                    print(
                        f"  edge AP [{row['window_set']}]: "
                        f"{row['average_precision']:.4f} "
                        f"({row['ap_lift']:,.0f}x the positive rate "
                        f"{row['positive_rate']:.5f}), P@P "
                        f"{row['precision_at_n_positive']:.3f}"
                    )
                cached.clear()

    # paired: the model's own lookbacks, and the two variants against each
    # other, both at matched seeds so only one thing differs
    for variant in variants:
        for split in splits:
            for seed in seeds:
                for earlier, later in zip(lookbacks, lookbacks[1:]):
                    a = model_outcomes.get((variant, earlier, seed, split))
                    b = model_outcomes.get((variant, later, seed, split))
                    if not a or not b:
                        continue
                    paired = evaluation.paired_lead_time_comparison(
                        a, b, f"L={earlier}h", f"L={later}h", split=split,
                        bootstrap_seed=args.seed,
                    )
                    paired_rows.append(
                        {
                            "comparison": f"lookbacks[{variant}]",
                            "lookback_h": None, "seed": seed,
                            **paired.as_dict(),
                        }
                    )
                    paired_notes.append(
                        f"[{split}, {variant}, seed {seed}, lookbacks] "
                        + evaluation.describe_paired_comparison(paired)
                    )

    if len(variants) > 1:
        base, ablated = variants[0], variants[1]
        for lookback in lookbacks:
            for split in splits:
                for seed in seeds:
                    a = model_outcomes.get((base, lookback, seed, split))
                    b = model_outcomes.get((ablated, lookback, seed, split))
                    if not a or not b:
                        continue
                    paired = evaluation.paired_lead_time_comparison(
                        a, b, base, ablated, split=split, bootstrap_seed=args.seed,
                    )
                    paired_rows.append(
                        {
                            "comparison": "format_ablation",
                            "lookback_h": lookback, "seed": seed,
                            **paired.as_dict(),
                        }
                    )
                    paired_notes.append(
                        f"[{split}, L={lookback}h, seed {seed}, format ablation] "
                        + evaluation.describe_paired_comparison(paired)
                    )

    # --- report ---------------------------------------------------------
    def fmt(value, spec=".3f"):
        return format(value, spec) if value is not None else "-"

    summary = pd.DataFrame(summary_rows)
    print(_NEWLINE + "=" * 132)
    print("PER-SEED RESULTS")
    print("=" * 132)
    print(
        f"{'variant':<30}{'L':>3} {'split':<7}{'seed':>5} {'subset':<20}{'tau':>6}"
        f"{'camp':>5}{'det':>5}{'recall':>8}{'vs ceil':>9}{'prec':>7}"
        f"{'FA/day':>10}{'lead_h':>9}"
    )
    print("-" * 132)
    for row in summary_rows:
        print(
            f"{row['variant']:<30}{row['lookback_h']:>3} {row['split']:<7}"
            f"{str(row['seed']) if row['seed'] is not None else '-':>5} "
            f"{row['test_subset']:<20}{row['tau']:>6}{row['n_campaigns']:>5}"
            f"{row['n_detected']:>5}{fmt(row['campaign_recall']):>8}"
            f"{fmt(row['recall_relative_to_ceiling']):>9}"
            f"{fmt(row['campaign_precision']):>7}"
            f"{row['false_alarms_per_day']:>10,.1f}"
            f"{fmt(row['median_lead_time_h'], '.1f'):>9}"
        )
    print("=" * 132)
    print(
        "  'vs ceil' is recall as a fraction of the oracle's on the same subset."
    )

    # across seeds, so a difference is read against the spread
    across: list[dict] = []
    if not summary.empty:
        models_only = summary[summary["seed"].notna()]
        if not models_only.empty:
            grouped = models_only.groupby(
                ["variant", "lookback_h", "split", "test_subset"], dropna=False
            )
            for key, chunk in grouped:
                across.append(
                    {
                        "variant": key[0], "lookback_h": key[1], "split": key[2],
                        "test_subset": key[3], "n_seeds": len(chunk),
                        "recall_mean": round(chunk["campaign_recall"].mean(), 4),
                        "recall_min": round(chunk["campaign_recall"].min(), 4),
                        "recall_max": round(chunk["campaign_recall"].max(), 4),
                        "recall_std": round(chunk["campaign_recall"].std(ddof=0), 4),
                        "vs_ceiling_mean": round(
                            chunk["recall_relative_to_ceiling"].mean(), 4
                        ),
                        "median_lead_h_mean": round(
                            chunk["median_lead_time_h"].mean(), 2
                        ),
                        "fa_per_day_mean": round(
                            chunk["false_alarms_per_day"].mean(), 2
                        ),
                    }
                )
            print(_NEWLINE + "ACROSS SEEDS (mean [min, max] over the seeds run)")
            for row in across:
                if row["test_subset"] != "all":
                    continue
                print(
                    f"  {row['variant']:<30} L={row['lookback_h']:>2} "
                    f"{row['split']:<7} recall {row['recall_mean']:.3f} "
                    f"[{row['recall_min']:.3f}, {row['recall_max']:.3f}] "
                    f"(sd {row['recall_std']:.3f}), "
                    f"{row['vs_ceiling_mean']:.3f} of the ceiling, "
                    f"lead {row['median_lead_h_mean']:.1f}h, "
                    f"{row['fa_per_day_mean']:,.1f} FA/day"
                )

    print(_NEWLINE + "PAIRED COMPARISONS (earliness only on campaigns both detect)")
    for note in paired_notes:
        print(f"  {note}")

    print(_NEWLINE + "PER-TAU COST (clustering only: the cache is warmed first,")
    print("so featurisation is the separate step above and every tau here is")
    print("comparable. Clustering scales with the edges kept, so the low")
    print("thresholds are the expensive ones.)")
    if curve_rows:
        cost = pd.DataFrame(curve_rows).groupby(["lookback_h", "tau"])["seconds"]
        for (lookback, tau), seconds in cost.mean().items():
            print(f"  L={lookback:>2} tau={tau:<5} mean {seconds:>8,.1f}s")

    pd.DataFrame(summary_rows).to_csv(out / "evaluate_baseline.csv", index=False)
    pd.DataFrame(across).to_csv(out / "evaluate_baseline_across_seeds.csv", index=False)
    pd.DataFrame(curve_rows).to_csv(out / "evaluate_baseline_tau_curve.csv", index=False)
    pd.DataFrame(paired_rows).to_csv(out / "evaluate_baseline_paired.csv", index=False)
    pd.DataFrame(budget_rows).to_csv(out / "evaluate_baseline_budgets.csv", index=False)
    pd.DataFrame(operating_rows).to_csv(
        out / "evaluate_baseline_operating.csv", index=False
    )
    pd.DataFrame(outcome_rows).to_csv(out / "evaluate_outcomes.csv", index=False)
    pd.DataFrame(cluster_rows).to_csv(out / "evaluate_clusters.csv", index=False)
    pd.DataFrame(edge_rows).to_csv(out / "evaluate_edge_metrics.csv", index=False)
    (out / "evaluate_baseline.json").write_text(
        json.dumps(
            {
                "tau_grid": list(tau_grid),
                "variants": variants,
                "lookbacks": lookbacks,
                "seeds": seeds,
                "tau_choices": tau_choices,
                "tau_at_grid_edge": edge_taus,
                "summary": summary_rows,
                "across_seeds": across,
                "tau_curve": curve_rows,
                "paired": paired_rows,
                "paired_notes": paired_notes,
                "budgets": budget_rows,
                "operating_curve": operating_rows,
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    (out / "evaluate_baseline.md").write_text(
        _NEWLINE.join(
            [
                "# XGBoost baseline: results",
                "",
                "Tau chosen on validation only, by campaign-level F1, from the",
                "model grid. Every number is reported against the oracle, which",
                "is what the laundering edges alone can yield under the frozen",
                "matching rule and is well below 1.0. It is a reference, not an",
                "upper bound: `recall_relative_to_ceiling` can exceed 1, and a",
                "model detecting more campaigns than the oracle reaches shows up",
                "as `all` detections above `oracle_reachable` ones. Earliness is",
                "compared only by the paired method.",
                "",
                "## Chosen tau",
                "",
                _markdown_table(pd.DataFrame(tau_choices)),
                "",
                "## Across seeds",
                "",
                _markdown_table(pd.DataFrame(across)),
                "",
                "## Per seed",
                "",
                _markdown_table(pd.DataFrame(summary_rows)),
                "",
                "## Paired comparisons",
                "",
                *["- " + note for note in paired_notes],
                "",
                _markdown_table(pd.DataFrame(paired_rows)),
                "",
                "## At fixed false-alarm budgets",
                "",
                _markdown_table(pd.DataFrame(budget_rows)),
                "",
                "## Tau curve (validation), with the cost of each threshold",
                "",
                _markdown_table(pd.DataFrame(curve_rows)),
                "",
                "## Edge-level scoring quality (diagnostic, selects nothing)",
                "",
                "Average precision over the raw edge scores, before any",
                "threshold or clustering. `val_detection` is the four windows",
                "the GNN early-stops on, measured here so the two models are",
                "compared on the same windows. A random ranker's average",
                "precision is the positive rate, which is why `ap_lift` is",
                "given beside it.",
                "",
                _markdown_table(
                    pd.DataFrame(
                        [r for r in edge_rows if r.get("window") == "pooled"]
                    )
                ),
                "",
                "## False-alarm cluster shape",
                "",
                "How many false alarms is one question; how big they are is",
                "another. Two models at the same alerts per day can put very",
                "different work on an analyst.",
                "",
                _markdown_table(
                    pd.DataFrame(
                        [r for r in cluster_rows if r.get("kind") == "false_alarm"]
                    )
                ),
                "",
                "## Timing",
                "",
                steps_markdown(),
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"\nWrote {out / 'evaluate_baseline.md'} (+ .json and 9 CSVs)")
    print(
        "  evaluate_outcomes.csv carries one row per campaign per operating "
        "point:" + _NEWLINE
        + "  the input `compare-models` needs for a direct GNN comparison."
    )

    if edge_taus:
        print(_NEWLINE + "*" * 78)
        print("STOPPING: a chosen tau is at an edge of the model grid.")
        print("*" * 78)
        for row in edge_taus:
            print(
                f"  {row['variant']} L={row['lookback_h']}h seed={row['seed']}: "
                f"tau = {row['chosen_tau']}"
            )
        print(
            "The optimum may lie outside the grid, so these results are a"
        )
        print(
            "boundary rather than a maximum. The grid is frozen for every model,"
        )
        print(
            "and widening it silently would change how every later model and"
        )
        print(
            "condition is thresholded. Reports above are complete; send them back"
        )
        print("and decide the grid before using these numbers.")
        return 3
    return 0


# --------------------------------------------------------------------------
# stage 3.4.0: does this notebook have what the GNN needs?
# --------------------------------------------------------------------------

#: The real feature widths, measured on the full data by `features-smoke`.
#: The smoke test below uses them rather than round numbers, so what it
#: exercises is the shape stage 3.4 will actually run.
EDGE_DIMS = 54
NODE_DIMS = 6
#: Message passing goes both ways: every edge is also inserted reversed,
#: with a flag column saying which direction it is. So the graph the model
#: sees has 2E edges and EDGE_DIMS + 1 edge features.
DIRECTION_FLAG_DIMS = 1
HIDDEN = 64
LAYERS = 3

#: Optional PyG extensions. None of them is required - GINEConv and
#: neighbour sampling both work without - but `pyg-lib` and `torch-sparse`
#: make sampling considerably faster, so it is worth knowing which the
#: image will take. Wheels are published per (torch, CUDA, Python) and
#: often lag the newest Python, which is the thing this check exists to
#: find out before a training session is spent discovering it.
PYG_EXTENSIONS = ("pyg-lib", "torch-scatter", "torch-sparse", "torch-cluster")


def _run_pip(packages: list[str], index_url: str | None = None) -> dict:
    """One pip install attempt, reported rather than raised."""
    command = [sys.executable, "-m", "pip", "install", "-q", *packages]
    if index_url:
        command += ["-f", index_url]
    started = time.perf_counter()
    try:
        done = subprocess.run(
            command, capture_output=True, text=True, timeout=1800, check=False
        )
    except Exception as exc:  # noqa: BLE001 - a failed install is a result
        return {
            "packages": packages, "ok": False, "seconds": 0.0,
            "error": f"{type(exc).__name__}: {exc}",
        }
    output = (done.stdout or "") + (done.stderr or "")
    tail = [line for line in output.strip().splitlines() if line.strip()][-4:]
    return {
        "packages": packages,
        "index_url": index_url,
        "ok": done.returncode == 0,
        "returncode": done.returncode,
        "seconds": round(time.perf_counter() - started, 1),
        "output_tail": tail,
    }


def _system_memory_mb() -> dict:
    """Total and available system RAM, by whatever means the image offers."""
    try:
        import psutil

        memory = psutil.virtual_memory()
        return {
            "total_mb": round(memory.total / 1e6),
            "available_mb": round(memory.available / 1e6),
            "source": "psutil",
        }
    except Exception:  # noqa: BLE001
        pass
    try:  # Linux without psutil
        values = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, _, rest = line.partition(":")
            values[key] = int(rest.strip().split()[0]) / 1000  # kB -> MB
        return {
            "total_mb": round(values.get("MemTotal", 0)),
            "available_mb": round(values.get("MemAvailable", 0)),
            "source": "/proc/meminfo",
        }
    except Exception:  # noqa: BLE001
        return {"total_mb": None, "available_mb": None, "source": "unavailable"}


def ensure_torch_geometric(
    install: bool = True,
    extensions: bool = False,
    quiet: bool = False,
) -> dict:
    """Import torch_geometric, installing it first if the image lacks it.

    **Every GPU subcommand calls this**, not just `gpu-check`. A Kaggle
    session starts clean, so whichever GPU command runs first has to do the
    install; requiring one particular command to run first is a rule that
    will be forgotten, and was - `gpu-probe-windows` failed on a fresh
    session with "No module named 'torch_geometric'" because only
    `gpu-check` installed it. Any GPU command added later should call this
    too.

    `torch_geometric` itself is pure Python and installs anywhere. The
    optional extensions are published per (torch, CUDA, Python), often lag
    the newest Python, and are **not required** - GINEConv and neighbour
    sampling both work without them. They are only attempted when
    `extensions=True`, which `gpu-check` passes and the others do not: a
    command that needs to train should not spend minutes of a session
    installing wheels it can run without.

    Returns what happened, so the caller can report it.
    """
    report: dict = {
        "version": None, "installed_now": False, "installs": [],
        "extensions": {}, "wheel_index": None,
    }

    def say(message: str) -> None:
        if not quiet:
            print(message)

    try:
        import torch_geometric

        report["version"] = torch_geometric.__version__
        say(f"torch_geometric {torch_geometric.__version__} already present")
    except ImportError:
        if not install:
            say("torch_geometric is missing and installing was disabled")
            return report
        with step("install torch_geometric"):
            report["installs"].append(_run_pip(["torch_geometric"]))
        try:
            import torch_geometric

            report["version"] = torch_geometric.__version__
            report["installed_now"] = True
            say(f"torch_geometric {torch_geometric.__version__} installed")
        except ImportError as exc:
            print(
                f"torch_geometric is still unavailable after installing: {exc}",
                file=sys.stderr,
            )
            return report

    if extensions and install:
        import torch

        if torch.cuda.is_available():
            torch_tag = torch.__version__.split("+")[0]
            cuda_tag = "cu" + (torch.version.cuda or "").replace(".", "")
            index_url = (
                f"https://data.pyg.org/whl/torch-{torch_tag}+{cuda_tag}.html"
            )
            report["wheel_index"] = index_url
            say(f"\noptional PyG extensions, from {index_url}")
            for package in PYG_EXTENSIONS:
                with step(f"install {package}"):
                    result = _run_pip([package], index_url=index_url)
                report["installs"].append(result)
                say(
                    f"  {package:<16} "
                    f"{'installed' if result['ok'] else 'FAILED'}"
                )
                if not result["ok"] and not quiet:
                    for line in result.get("output_tail", [])[-2:]:
                        print(f"      {line[:110]}")

    for package in PYG_EXTENSIONS:
        module = package.replace("-", "_")
        try:
            imported = __import__(module)
            report["extensions"][package] = {
                "importable": True,
                "version": getattr(imported, "__version__", "unknown"),
            }
        except Exception as exc:  # noqa: BLE001
            report["extensions"][package] = {
                "importable": False, "error": f"{type(exc).__name__}: {exc}"
            }
    return report


def _build_smoke_model(
    torch, GINEConv, edge_dims: int = EDGE_DIMS, node_dims: int = NODE_DIMS
):
    """The stage 3.4 architecture in miniature, at the real feature widths.

    Three GINEConv layers at hidden 64 over a bidirectional graph, then an
    edge readout MLP on [h_src, h_dst, edge_features]. No account identity
    and no per-account embedding table: a node's only inputs are its six
    window features, which is what keeps the model from learning who an
    account is.
    """
    nn = torch.nn

    class SmokeGNN(nn.Module):
        def __init__(self):
            super().__init__()
            edge_dim = edge_dims + DIRECTION_FLAG_DIMS
            self.convs = nn.ModuleList()
            in_dim = node_dims
            for _ in range(LAYERS):
                self.convs.append(
                    GINEConv(
                        nn.Sequential(
                            nn.Linear(in_dim, HIDDEN),
                            nn.ReLU(),
                            nn.Linear(HIDDEN, HIDDEN),
                        ),
                        edge_dim=edge_dim,
                    )
                )
                in_dim = HIDDEN
            self.readout = nn.Sequential(
                nn.Linear(2 * HIDDEN + edge_dims, HIDDEN),
                nn.ReLU(),
                nn.Linear(HIDDEN, 1),
            )

        def forward(self, x, edge_index, edge_attr, target_edge_index, target_attr):
            for conv in self.convs:
                x = conv(x, edge_index, edge_attr).relu()
            src, dst = target_edge_index
            return self.readout(
                torch.cat([x[src], x[dst], target_attr], dim=1)
            ).squeeze(-1)

    return SmokeGNN()


def _smoke_graph(torch, n_nodes: int, n_edges: int, device, seed: int = 0):
    """A synthetic window: random edges at the real feature widths, with
    every edge also present reversed and flagged."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    edge_index = torch.randint(
        0, n_nodes, (2, n_edges), generator=generator, dtype=torch.long
    )
    edge_attr = torch.randn(n_edges, EDGE_DIMS, generator=generator)
    x = torch.randn(n_nodes, NODE_DIMS, generator=generator)
    labels = (torch.rand(n_edges, generator=generator) < 0.001).float()

    reversed_index = edge_index.flip(0)
    both_index = torch.cat([edge_index, reversed_index], dim=1)
    flag = torch.cat(
        [torch.zeros(n_edges, 1), torch.ones(n_edges, 1)], dim=0
    )
    both_attr = torch.cat([torch.cat([edge_attr, edge_attr], dim=0), flag], dim=1)

    return (
        x.to(device), both_index.to(device), both_attr.to(device),
        edge_index.to(device), edge_attr.to(device), labels.to(device),
    )


def command_gpu_check(args: argparse.Namespace) -> int:
    """Stage 3.4.0: can this notebook train the GNN at all?

    No model, no data, no training - this answers the questions that would
    otherwise be discovered halfway through a GPU session: what the
    accelerator is, how much memory it and the host have, which of PyG's
    pieces install on this image's Python, and whether a GINEConv forward
    and backward actually runs on the device at the widths stage 3.4 uses.

    Exits 2 if there is no usable CUDA GPU, after reporting everything it
    could still determine.
    """
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report: dict = {"stage": "3.4.0", "install_attempted": not args.no_install}

    print("=" * 78)
    print("STAGE 3.4.0 - GPU ENVIRONMENT CHECK")
    print("=" * 78)

    report["python"] = {
        "version": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
        "processor_count": os.cpu_count(),
    }
    report["system_memory"] = _system_memory_mb()
    print(f"\nPython {report['python']['version']} on {report['python']['platform']}")
    print(f"  CPUs: {report['python']['processor_count']}")
    memory = report["system_memory"]
    if memory["total_mb"]:
        print(
            f"  System RAM: {memory['total_mb'] / 1000:,.1f} GB total, "
            f"{memory['available_mb'] / 1000:,.1f} GB available "
            f"({memory['source']})"
        )
    else:
        print("  System RAM: could not be determined")

    # --- torch ----------------------------------------------------------
    try:
        import torch
    except ImportError as exc:
        print(f"\ntorch is not installed: {exc}", file=sys.stderr)
        report["torch"] = {"installed": False, "error": str(exc)}
        (out / "gpu_check.json").write_text(
            json.dumps(report, indent=2, default=str), encoding="utf-8"
        )
        return 2

    cuda_available = torch.cuda.is_available()
    report["torch"] = {
        "installed": True,
        "version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_version": (
            torch.backends.cudnn.version() if torch.backends.cudnn.is_available()
            else None
        ),
        "cuda_available": cuda_available,
        "device_count": torch.cuda.device_count() if cuda_available else 0,
    }
    print(f"\ntorch {torch.__version__}, CUDA {torch.version.cuda}")
    print(f"  cuda available: {cuda_available}")

    devices = []
    if cuda_available:
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            free, total = torch.cuda.mem_get_info(index)
            devices.append(
                {
                    "index": index,
                    "name": properties.name,
                    "total_mb": round(properties.total_memory / 1e6),
                    "free_mb": round(free / 1e6),
                    "capability": f"{properties.major}.{properties.minor}",
                    "multiprocessors": properties.multi_processor_count,
                }
            )
            print(
                f"  GPU {index}: {properties.name}, "
                f"{properties.total_memory / 1e9:,.1f} GB "
                f"({free / 1e9:,.1f} GB free), "
                f"capability {properties.major}.{properties.minor}"
            )
    else:
        print("  NO GPU VISIBLE - set the notebook accelerator and re-run.")
    report["devices"] = devices

    # --- torch_geometric and its optional extensions ---------------------
    # `gpu-check` is the one command that also attempts the optional
    # extensions, because finding out which of them this image takes is
    # part of its job.
    print()
    pyg = ensure_torch_geometric(
        install=not args.no_install, extensions=True
    )
    pyg_version = pyg["version"]
    installs = pyg["installs"]
    extension_status = pyg["extensions"]
    report["torch_geometric"] = {
        "version": pyg_version, "installed_now": pyg["installed_now"]
    }
    report["pyg_wheel_index"] = pyg["wheel_index"]
    report["extensions"] = extension_status
    report["installs"] = installs

    print("\nwhat is importable now:")
    print(f"  {'torch_geometric':<16} {pyg_version or 'NOT AVAILABLE'}")
    for package, status in extension_status.items():
        print(
            f"  {package:<16} "
            + (status["version"] if status["importable"] else "not available")
        )
    print(
        "  (none of the extensions is required: GINEConv and neighbour"
    )
    print(
        "  sampling both work without them, they are only faster)"
    )

    if pyg_version is None:
        print("\nCannot run the smoke test without torch_geometric.", file=sys.stderr)
        (out / "gpu_check.json").write_text(
            json.dumps(report, indent=2, default=str), encoding="utf-8"
        )
        return 2

    # --- the smoke test ---------------------------------------------------
    from torch_geometric.nn import GINEConv

    device = torch.device("cuda" if cuda_available else "cpu")
    sizes = [int(v) for v in args.probe_edges.split(",") if v.strip()]
    probes: list[dict] = []

    print(f"\nGINEConv forward+backward on {device}")
    print(
        f"  {LAYERS} layers, hidden {HIDDEN}, edge_dim "
        f"{EDGE_DIMS}+{DIRECTION_FLAG_DIMS} (direction flag), node dim {NODE_DIMS}"
    )
    print(
        f"  {'edges':>10} {'nodes':>10} {'fwd+bwd s':>11} "
        f"{'peak GPU MB':>13} {'result':>10}"
    )
    for n_edges in sizes:
        n_nodes = max(16, n_edges // 2)
        try:
            if cuda_available:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            model = _build_smoke_model(torch, GINEConv).to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
            x, both_index, both_attr, target_index, target_attr, labels = _smoke_graph(
                torch, n_nodes, n_edges, device
            )
            if cuda_available:
                torch.cuda.synchronize()
            started = time.perf_counter()
            scores = model(x, both_index, both_attr, target_index, target_attr)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                scores, labels
            )
            loss.backward()
            optimizer.step()
            if cuda_available:
                torch.cuda.synchronize()
            seconds = time.perf_counter() - started
            peak = (
                torch.cuda.max_memory_allocated() / 1e6 if cuda_available else None
            )
            probes.append(
                {
                    "n_edges": n_edges, "n_nodes": n_nodes,
                    "seconds": round(seconds, 3),
                    "peak_gpu_mb": round(peak, 1) if peak else None,
                    "loss": round(float(loss.detach()), 6),
                    "ok": True,
                }
            )
            print(
                f"  {n_edges:>10,} {n_nodes:>10,} {seconds:>11.3f} "
                f"{(f'{peak:,.0f}' if peak else '-'):>13} {'ok':>10}"
            )
        except Exception as exc:  # noqa: BLE001 - OOM is a result, not a crash
            probes.append(
                {
                    "n_edges": n_edges, "n_nodes": n_nodes, "ok": False,
                    "error": f"{type(exc).__name__}: {str(exc)[:200]}",
                }
            )
            print(f"  {n_edges:>10,} {n_nodes:>10,} {'FAILED':>11} {'':>13}")
            print(f"      {type(exc).__name__}: {str(exc)[:110]}")
            break
    report["smoke"] = {
        "device": str(device),
        "layers": LAYERS, "hidden": HIDDEN,
        "edge_dims": EDGE_DIMS, "node_dims": NODE_DIMS,
        "probes": probes,
    }

    passed = bool(probes) and all(p.get("ok") for p in probes)
    report["ok"] = bool(cuda_available and passed)

    # --- write it out ------------------------------------------------------
    (out / "gpu_check.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )
    lines = [
        "# Stage 3.4.0: GPU environment check",
        "",
        "No model and no data - this records what the notebook is, so stage",
        "3.4's design is sized against measurements rather than guesses.",
        "",
        "## Environment",
        "",
        f"- Python {report['python']['version']}, {report['python']['processor_count']} CPUs",
        f"- System RAM: {memory['total_mb']} MB total, {memory['available_mb']} MB available",
        f"- torch {report['torch']['version']}, CUDA {report['torch']['cuda_version']}, "
        f"cuDNN {report['torch']['cudnn_version']}",
        f"- torch_geometric {pyg_version}",
        "",
        "## GPU",
        "",
    ]
    if devices:
        lines += [
            "| # | Name | Total MB | Free MB | Capability | SMs |",
            "|---|---|---:|---:|---|---:|",
        ] + [
            f"| {d['index']} | {d['name']} | {d['total_mb']:,} | {d['free_mb']:,} "
            f"| {d['capability']} | {d['multiprocessors']} |"
            for d in devices
        ]
    else:
        lines.append("**No CUDA device visible.**")
    lines += [
        "",
        "## PyG extensions",
        "",
        "None is required - GINEConv and neighbour sampling work without",
        "them; they are faster when present.",
        "",
        "| Package | Importable | Version / error |",
        "|---|---|---|",
    ] + [
        f"| `{package}` | {'yes' if st['importable'] else 'no'} | "
        f"{st.get('version', st.get('error', ''))[:90]} |"
        for package, st in extension_status.items()
    ] + [
        "",
        "## GINEConv smoke test",
        "",
        f"{LAYERS} layers, hidden {HIDDEN}, edge_dim {EDGE_DIMS}+"
        f"{DIRECTION_FLAG_DIMS}, node dim {NODE_DIMS}, on {device}. Every edge",
        "is also inserted reversed with a direction flag, so the graph has 2E",
        "edges - the same construction stage 3.4 will use.",
        "",
        "| Edges | Nodes | fwd+bwd s | Peak GPU MB | Result |",
        "|---:|---:|---:|---:|---|",
    ] + [
        f"| {p['n_edges']:,} | {p['n_nodes']:,} | "
        f"{p.get('seconds', '-')} | {p.get('peak_gpu_mb') or '-'} | "
        f"{'ok' if p.get('ok') else p.get('error', 'failed')[:60]} |"
        for p in probes
    ] + [
        "",
        "## Timing",
        "",
        steps_markdown(),
        "",
    ]
    (out / "gpu_check.md").write_text(_NEWLINE.join(lines), encoding="utf-8")
    print(f"\nWrote {out / 'gpu_check.md'} (+ .json)")

    if not cuda_available:
        print(
            "\nNO USABLE GPU: set Accelerator to a GPU in the notebook settings "
            "and re-run.",
            file=sys.stderr,
        )
        return 2
    if not passed:
        print(
            "\nThe smoke test did not pass; stage 3.4 cannot proceed on this "
            "image.",
            file=sys.stderr,
        )
        return 2
    print("\nReady for stage 3.4.")
    return 0


#: The decision threshold for 3.4.1: full-batch training is only proposed if
#: the largest L=48 training window peaks below this, leaving headroom for
#: real-data variation and for the allocator's own fragmentation.
FULL_BATCH_BUDGET_GB = 12.0


def _window_to_device(torch, built, device):
    """Real window features as the tensors the model consumes.

    Message passing goes both ways, so every edge is also inserted reversed
    with a flag column saying which direction it is: the graph has 2E edges
    and `edge_dims + 1` edge features. The *target* edges keep their own
    unflagged features, because the readout scores each real transaction
    once.
    """
    x = torch.from_numpy(built.node_features).to(device)
    edge_index = torch.from_numpy(built.edge_index.astype("int64")).to(device)
    edge_attr = torch.from_numpy(built.edge_features).to(device)
    labels = torch.from_numpy(built.labels.astype("float32")).to(device)

    n_edges = edge_attr.shape[0]
    both_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)
    flag = torch.cat(
        [
            torch.zeros(n_edges, 1, device=device),
            torch.ones(n_edges, 1, device=device),
        ],
        dim=0,
    )
    both_attr = torch.cat([torch.cat([edge_attr, edge_attr], dim=0), flag], dim=1)
    return x, both_index, both_attr, edge_index, edge_attr, labels


def _gpu_peaks(torch, device) -> dict:
    """Allocated and reserved peaks. Reserved is the one that decides OOM."""
    if device.type != "cuda":
        return {"peak_allocated_mb": None, "peak_reserved_mb": None}
    return {
        "peak_allocated_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1),
        "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / 1e6, 1),
    }


def command_gpu_probe_windows(args: argparse.Namespace) -> int:
    """Stage 3.4.1 evidence: run the real largest windows through the real model.

    `gpu-check` measured a synthetic graph. This measures the actual thing:
    the largest rule-3 training window at each lookback, with real features,
    through GINE 3x64 + the edge readout MLP + the class-weighted loss,
    forward and backward on **one** T4 - and then full-window inference on
    the largest evaluation window.

    The question it answers is the one 3.4.1 turns on: does full-batch
    training fit? The sampling decision in the decision log was taken on a
    shape-based estimate of ~16.6 GB for the busiest L=48 window. If the
    measured peak is comfortably under 12 GB there is no reason to
    sample, and sampling would add fanouts, a batch size and a sampler's
    bias to a comparison that does not need them.

    Nothing is trained and no model is saved. Peaks are reported as both
    allocated and reserved, because reserved is what the allocator actually
    holds and therefore what runs out.
    """
    import numpy as np
    import pandas as pd

    from fraudcamp import constants, features, pipeline, windows

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lookbacks = (
        [int(v) for v in args.lookbacks.split(",")] if args.lookbacks
        else list(constants.LOOKBACKS_H)
    )

    try:
        import torch
    except ImportError as exc:
        print(f"torch is not installed: {exc}", file=sys.stderr)
        return 2

    # A fresh Kaggle session has no torch_geometric, and this command must
    # not depend on `gpu-check` having been run first in that session.
    pyg = ensure_torch_geometric(install=not args.no_install)
    if pyg["version"] is None:
        print(
            "torch_geometric is unavailable, so there is nothing to probe.",
            file=sys.stderr,
        )
        return 2
    from torch_geometric.nn import GINEConv

    if not torch.cuda.is_available() and not args.allow_cpu:
        print(
            "No CUDA device. This probe exists to measure GPU memory; set the"
            "\nnotebook accelerator to a GPU and re-run, or pass --allow-cpu"
            "\nto exercise the code path without measuring anything.",
            file=sys.stderr,
        )
        return 2

    # Deliberately one device. Both T4s are visible on Kaggle, but a single
    # window must fit on a single card - using two here would measure
    # something no training step will reproduce.
    #
    # --allow-cpu exists so the whole path can be exercised off a GPU before
    # a session is spent on it. It measures nothing: host and device memory
    # are different quantities, and no CPU timing here resembles a T4's.
    on_gpu = torch.cuda.is_available()
    device = torch.device("cuda:0" if on_gpu else "cpu")
    properties = (
        torch.cuda.get_device_properties(0) if on_gpu
        else SimpleNamespace(name="CPU (no measurement)", total_memory=0)
    )
    if not on_gpu:
        print(
            "*** --allow-cpu: exercising the code path only. The memory and\n"
            "*** timing numbers below are NOT GPU measurements.\n"
        )

    def sync():
        """A no-op off the GPU: CUDA calls raise on a CPU-only build."""
        if on_gpu:
            torch.cuda.synchronize()

    def reset_peaks():
        if on_gpu:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
    print("=" * 78)
    print("STAGE 3.4.1 EVIDENCE - REAL WINDOWS THROUGH THE REAL MODEL")
    print("=" * 78)
    print(
        f"device: {properties.name}"
        + (
            f", {properties.total_memory / 1e9:,.1f} GB (one of "
            f"{torch.cuda.device_count()}; the probe uses cuda:0 only)"
            if on_gpu else ""
        )
    )
    print(f"torch {torch.__version__}, CUDA {torch.version.cuda}")
    print(f"full-batch budget for the 3.4.1 decision: {FULL_BATCH_BUDGET_GB:,.0f} GB")

    with step("build pipeline"):
        result = pipeline.build(Path(args.config))
    print(f"  rows: {len(result.full_df):,}")

    # The largest windows are found, not remembered: a scan of every usable
    # detection time, the same one `features-smoke` uses. The expected
    # values from that run are printed beside them so a mismatch is visible
    # rather than silent.
    with step("scan every usable detection time"):
        scan = pd.DataFrame(scan_window_sizes(result.full_df, tuple(lookbacks)))
    expected = {
        (24, "train"): ("2022-09-02 00:00:00", 1_114_921),
        (48, "train"): ("2022-09-03 00:00:00", 1_869_370),
        (24, "eval"): ("2022-09-10 00:00:00", 654_467),
        (48, "eval"): ("2022-09-10 00:00:00", 1_137_240),
    }

    def largest(lookback: int, kind: str):
        rows = scan[(scan["lookback_h"] == lookback) & (~scan["excluded"])]
        rows = (
            rows[rows["split"] == "train"] if kind == "train"
            else rows[rows["split"].isin(["val", "test", "stress"])]
        )
        row = rows.loc[rows["n_edges"].idxmax()]
        want_t, want_edges = expected[(lookback, kind)]
        agrees = str(row["t"]) == want_t and int(row["n_edges"]) == want_edges
        if not agrees:
            print(
                f"  NOTE: largest {kind} window at L={lookback} is "
                f"{row['t']} with {int(row['n_edges']):,} edges; "
                f"features-smoke recorded {want_t} with {want_edges:,}"
            )
        return row, agrees

    probes: list[dict] = []
    inference: list[dict] = []

    for lookback in lookbacks:
        print(f"\n{'=' * 78}")
        print(f"L = {lookback}h")
        print("=" * 78)

        # The spec is fitted exactly as training fits it - on every rule-3
        # training window - because a spec fitted on one window would have
        # narrower vocabularies and so fewer edge features, which would
        # understate the memory this is here to measure.
        with step(f"fit feature spec on all training windows, L={lookback}h"):
            training_times = windows.training_detection_times(lookback)
            train_windows = list(
                windows.iter_windows(result.full_df, training_times, lookback)
            )
            spec = features.fit_feature_spec(train_windows, lookback)
            del train_windows
        print(f"  {len(training_times)} training windows, spec fitted")

        for kind in ("train", "eval"):
            row, agrees = largest(lookback, kind)
            t = pd.Timestamp(row["t"])
            label = f"largest {kind} window, L={lookback}h"

            with step(f"build + featurise {label}"):
                window = windows.build_window(result.full_df, t, lookback)
                built = features.build_window_features(window, spec)
            edge_dims = built.edge_features.shape[1]
            node_dims = built.node_features.shape[1]
            class_weight = built.class_weight()
            print(
                f"  {t}  {built.n_edges:,} edges, {built.n_nodes:,} accounts, "
                f"{int(built.labels.sum()):,} positive "
                f"(class weight {class_weight:,.1f})"
            )
            print(
                f"  feature dims: {edge_dims} edge (+1 direction flag), "
                f"{node_dims} node; "
                f"host tensors {(built.edge_features.nbytes + built.node_features.nbytes) / 1e6:,.0f} MB"
            )
            if edge_dims != EDGE_DIMS or node_dims != NODE_DIMS:
                print(
                    f"  NOTE: dims differ from the recorded {EDGE_DIMS}/{NODE_DIMS}"
                )

            record = {
                "lookback_h": lookback,
                "kind": kind,
                "t": str(t),
                "n_edges": int(built.n_edges),
                "n_accounts": int(built.n_nodes),
                "n_positive": int(built.labels.sum()),
                "class_weight": round(class_weight, 2),
                "edge_dims": edge_dims,
                "node_dims": node_dims,
                "matches_features_smoke": bool(agrees),
            }

            try:
                reset_peaks()
                model = _build_smoke_model(
                    torch, GINEConv, edge_dims=edge_dims, node_dims=node_dims
                ).to(device)

                with step(f"move {label} to the GPU"):
                    tensors = _window_to_device(torch, built, device)
                x, both_index, both_attr, target_index, target_attr, labels = tensors
                after_load = _gpu_peaks(torch, device)
                if on_gpu:
                    print(
                        f"  tensors on device: "
                        f"{after_load['peak_allocated_mb']:,.0f} MB allocated"
                    )

                if kind == "train":
                    # The real training step: class-weighted loss, a real
                    # optimizer (Adam keeps two state tensors per parameter),
                    # forward and backward. Three steps, because the first
                    # pays for cuDNN autotuning and allocator warm-up and is
                    # not what a training epoch looks like.
                    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
                    pos_weight = torch.tensor(
                        class_weight, dtype=torch.float32, device=device
                    )
                    step_seconds = []
                    for index in range(args.steps):
                        sync()
                        started = time.perf_counter()
                        optimizer.zero_grad(set_to_none=True)
                        scores = model(
                            x, both_index, both_attr, target_index, target_attr
                        )
                        loss = torch.nn.functional.binary_cross_entropy_with_logits(
                            scores, labels, pos_weight=pos_weight
                        )
                        loss.backward()
                        optimizer.step()
                        sync()
                        step_seconds.append(time.perf_counter() - started)
                    peaks = _gpu_peaks(torch, device)
                    record |= {
                        "ok": True,
                        "mode": "full-batch train step",
                        "first_step_s": round(step_seconds[0], 3),
                        "median_step_s": round(float(np.median(step_seconds[1:]))
                                               if len(step_seconds) > 1
                                               else step_seconds[0], 3),
                        "loss": round(float(loss.detach()), 6),
                        **peaks,
                        "mb_per_1k_edges": (
                            round(
                                peaks["peak_reserved_mb"] / (built.n_edges / 1000), 3
                            )
                            if peaks["peak_reserved_mb"] else None
                        ),
                    }
                    print(
                        f"  forward+backward: first {record['first_step_s']:.2f}s, "
                        f"median {record['median_step_s']:.2f}s over "
                        f"{args.steps} steps"
                    )
                    if on_gpu:
                        print(
                            f"  PEAK GPU: "
                            f"{peaks['peak_allocated_mb'] / 1000:,.2f} GB allocated, "
                            f"{peaks['peak_reserved_mb'] / 1000:,.2f} GB reserved  "
                            f"({record['mb_per_1k_edges']:.2f} MB per 1k edges)"
                        )
                    reserved_gb = (peaks["peak_reserved_mb"] or 0) / 1000
                    headroom = properties.total_memory / 1e9 - reserved_gb
                    verdict = (
                        "fits the full-batch budget"
                        if reserved_gb < FULL_BATCH_BUDGET_GB
                        else "OVER the full-batch budget"
                    )
                    if on_gpu:
                        print(
                            f"  {verdict}: {reserved_gb:,.2f} GB against "
                            f"{FULL_BATCH_BUDGET_GB:,.0f} GB, "
                            f"{headroom:,.2f} GB left on the card"
                        )
                    record["fits_full_batch_budget"] = (
                        bool(reserved_gb < FULL_BATCH_BUDGET_GB) if on_gpu else None
                    )
                    probes.append(record)
                else:
                    # Inference over a whole evaluation window, unchunked, to
                    # find out whether chunking is needed at all.
                    model.eval()
                    with torch.no_grad():
                        sync()
                        started = time.perf_counter()
                        scores = model(
                            x, both_index, both_attr, target_index, target_attr
                        )
                        sync()
                        seconds = time.perf_counter() - started
                    peaks = _gpu_peaks(torch, device)
                    record |= {
                        "ok": True,
                        "mode": "full-window inference",
                        "seconds": round(seconds, 3),
                        "n_scores": int(scores.shape[0]),
                        **peaks,
                        "mb_per_1k_edges": (
                            round(
                                peaks["peak_reserved_mb"] / (built.n_edges / 1000), 3
                            )
                            if peaks["peak_reserved_mb"] else None
                        ),
                    }
                    print(
                        f"  inference: {seconds:.2f}s for "
                        f"{int(scores.shape[0]):,} scores"
                        + (
                            f"; PEAK GPU "
                            f"{peaks['peak_allocated_mb'] / 1000:,.2f} GB allocated, "
                            f"{peaks['peak_reserved_mb'] / 1000:,.2f} GB reserved"
                            if on_gpu else ""
                        )
                    )
                    inference.append(record)
            except Exception as exc:  # noqa: BLE001 - an OOM is a measurement
                record |= {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {str(exc)[:300]}",
                    **_gpu_peaks(torch, device),
                }
                (probes if kind == "train" else inference).append(record)
                print(f"  FAILED: {type(exc).__name__}: {str(exc)[:160]}")
            finally:
                # Drop the device tensors before the next window is built.
                # Rebinding on the next iteration is not enough: the previous
                # window would stay alive while the next one loads, which on
                # the largest pair doubles the peak and could OOM for no real
                # reason. Assigning None here does release them - writing to
                # `locals()` would not.
                model = optimizer = tensors = None
                x = both_index = both_attr = None
                target_index = target_attr = labels = None
                scores = loss = None
                if on_gpu:
                    torch.cuda.empty_cache()

    # --- report -----------------------------------------------------------
    print(f"\n{'=' * 78}")
    print("SUMMARY")
    print("=" * 78)
    print(
        f"{'L':>3} {'kind':<6}{'edges':>11}{'accounts':>11}"
        f"{'peak GB':>10}{'MB/1k':>8}{'step s':>9}"
    )
    for record in probes + inference:
        peak = record.get("peak_reserved_mb")
        print(
            f"{record['lookback_h']:>3} {record['kind']:<6}"
            f"{record['n_edges']:>11,}{record['n_accounts']:>11,}"
            f"{((peak or 0) / 1000):>10.2f}"
            f"{(record.get('mb_per_1k_edges') or 0):>8.2f}"
            f"{(record.get('median_step_s') or record.get('seconds') or 0):>9.2f}"
        )

    worst = max(
        (r for r in probes if r.get("ok") and r.get("peak_reserved_mb")),
        key=lambda r: r.get("peak_reserved_mb") or 0,
        default=None,
    )
    if worst:
        peak_gb = worst["peak_reserved_mb"] / 1000
        print(
            f"\nWorst training window: L={worst['lookback_h']}h, "
            f"{worst['n_edges']:,} edges, {peak_gb:,.2f} GB reserved."
        )
        if peak_gb < FULL_BATCH_BUDGET_GB:
            print(
                f"That is inside the {FULL_BATCH_BUDGET_GB:,.0f} GB budget, so "
                "FULL-BATCH training is viable for both lookbacks and 3.4.1 "
                "should propose it: no fanouts, no batch size, no sampler bias."
            )
        else:
            print(
                f"That is over the {FULL_BATCH_BUDGET_GB:,.0f} GB budget, so "
                "3.4.1 should propose NEIGHBOUR SAMPLING for both lookbacks."
            )

    (out / "gpu_probe_windows.json").write_text(
        json.dumps(
            {
                "stage": "3.4.1-evidence",
                "device": properties.name,
                "device_total_gb": round(properties.total_memory / 1e9, 2),
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "full_batch_budget_gb": FULL_BATCH_BUDGET_GB,
                "architecture": {
                    "layers": LAYERS, "hidden": HIDDEN,
                    "readout": "MLP on [h_src, h_dst, edge_features]",
                    "bidirectional": True,
                },
                "training_windows": probes,
                "inference_windows": inference,
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    frame = pd.DataFrame(probes + inference)
    frame.to_csv(out / "gpu_probe_windows.csv", index=False)
    (out / "gpu_probe_windows.md").write_text(
        _NEWLINE.join(
            [
                "# Stage 3.4.1 evidence: real windows through the real model",
                "",
                f"GINE {LAYERS}x{HIDDEN} + edge readout MLP on "
                "`[h_src, h_dst, edge_features]`, bidirectional message",
                "passing with a direction flag, class-weighted loss, Adam. One",
                f"GPU ({properties.name}, "
                f"{properties.total_memory / 1e9:,.1f} GB). Real features from a",
                "spec fitted on every rule-3 training window, as training fits",
                "it.",
                "",
                "Peaks are reported allocated **and** reserved; reserved is what",
                "the allocator holds and therefore what runs out.",
                "",
                "## Windows",
                "",
                _markdown_table(frame),
                "",
                "## Timing and host memory",
                "",
                steps_markdown(),
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"\nWrote {out / 'gpu_probe_windows.md'} (+ .json and .csv)")
    failures = [r for r in probes + inference if not r.get("ok")]
    return 3 if failures else 0


# --------------------------------------------------------------------------
# stage 3.4: the centralized GNN
# --------------------------------------------------------------------------


def _gnn_dir(args: argparse.Namespace, variant: str, lookback: int, seed: int) -> Path:
    """Where one trained GNN lives.

    Under `--out` so it survives in /kaggle/working between the GPU
    training session and the CPU evaluation session, and so a restarted
    training run can see what is already finished.
    """
    root = Path(args.model_dir) if args.model_dir else Path(args.out) / "models" / "gnn"
    return root / f"{variant}_L{lookback}_s{seed}"


def _spec_dir(args: argparse.Namespace, lookback: int) -> Path:
    """Where a lookback's shared feature spec and node preprocessor live.

    Fitted once per lookback and reused by every variant and seed: the
    fit pooled every rule-3 training window and peaked at 14.1 GB of host
    RAM on the full data, so doing it per model would be the most expensive
    thing in the run, and doing it in two concurrent processes would not
    fit.
    """
    root = Path(args.model_dir) if args.model_dir else Path(args.out) / "models" / "gnn"
    return root / f"spec_L{lookback}"


def _gnn_requested(args: argparse.Namespace):
    from fraudcamp import constants
    from fraudcamp.models import gnn

    variants = (
        [v.strip() for v in args.variants.split(",") if v.strip()]
        if args.variants
        else list(gnn.GNN_VARIANTS)
    )
    unknown = [v for v in variants if v not in gnn.GNN_VARIANTS]
    if unknown:
        raise SystemExit(
            f"unknown variant(s) {unknown}; expected {sorted(gnn.GNN_VARIANTS)}"
        )
    lookbacks = (
        [int(v) for v in args.lookbacks.split(",")] if args.lookbacks
        else list(constants.LOOKBACKS_H)
    )
    seeds = (
        [int(v) for v in args.seeds.split(",") if v.strip()] if args.seeds
        else list(gnn.GNN_SEEDS)
    )
    return variants, lookbacks, seeds


def command_train_gnn(args: argparse.Namespace) -> int:
    """Train the GNN: full-batch, one window per step, resumable.

    Each finished model is saved the moment it finishes, and a model that
    is already on disk is skipped - so an interrupted session loses at most
    the model in flight, and a restart costs nothing for the ones already
    done.

    On out-of-memory this reports the window, epoch and peak and exits
    non-zero. It never falls back to sampling, chunking or a smaller batch:
    a run that quietly changed training regime partway would produce
    numbers comparable with nothing, including themselves.
    """
    # Before torch is imported: the allocator grows a segment instead of
    # fragmenting into unusable blocks over hundreds of differently-sized
    # windows, which matters when the largest window holds 10.7 GB of 15.6.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    import pandas as pd

    from fraudcamp import features, pipeline, windows
    from fraudcamp.models import gnn

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    variants, lookbacks, seeds = _gnn_requested(args)

    try:
        import torch
    except ImportError as exc:
        print(f"torch is not installed: {exc}", file=sys.stderr)
        return 2
    if ensure_torch_geometric(install=not args.no_install)["version"] is None:
        print("torch_geometric is unavailable; cannot train.", file=sys.stderr)
        return 2

    on_gpu = torch.cuda.is_available()
    if not on_gpu and not args.allow_cpu:
        print(
            "No CUDA device. GNN training wants a GPU; pass --allow-cpu to run"
            "\nanyway (development only - it will be slow).",
            file=sys.stderr,
        )
        return 2
    device = torch.device("cuda:0" if on_gpu else "cpu")
    print("=" * 78)
    print("STAGE 3.4: TRAIN THE CENTRALIZED GNN")
    print("=" * 78)
    print(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if on_gpu else ""))
    print(f"alloc conf: {os.environ.get('PYTORCH_CUDA_ALLOC_CONF')}")
    print(
        f"{len(variants)} variant(s) x {len(lookbacks)} lookback(s) x "
        f"{len(seeds)} seed(s) = {len(variants) * len(lookbacks) * len(seeds)} models"
    )
    print("hyperparameters, frozen before any full-data training:")
    for key, value in gnn.GNNParams().as_dict().items():
        if key != "seed":
            print(f"  {key:<18} {value}")

    with step("build pipeline"):
        result = pipeline.build(Path(args.config))
    print(f"  rows: {len(result.full_df):,}")

    report: list[dict] = []
    skipped: list[str] = []

    for lookback in lookbacks:
        # one spec and one node preprocessor per lookback, fitted once and
        # saved, then loaded by every variant and seed
        spec_dir = _spec_dir(args, lookback)
        spec_path = spec_dir / "feature_spec.json"
        node_path = spec_dir / "node_preprocessor.json"
        if spec_path.exists() and node_path.exists():
            print(f"\nL={lookback}h: reusing the spec already at {spec_dir}")
            spec = features.FeatureSpec.load(spec_path)
            node_pre = gnn.NodePreprocessor.load(node_path)
        else:
            with step(f"fit feature spec + node preprocessor, L={lookback}h"):
                training_times = windows.training_detection_times(lookback)
                train_windows = list(
                    windows.iter_windows(result.full_df, training_times, lookback)
                )
                spec = features.fit_feature_spec(train_windows, lookback)
                node_pre = gnn.fit_node_preprocessor(train_windows)
                del train_windows
            spec_dir.mkdir(parents=True, exist_ok=True)
            spec.save(spec_path)
            node_pre.save(node_path)
            print(f"  saved to {spec_dir}")
        print(
            f"  log1p applied to: {', '.join(node_pre.log1p_columns)} "
            f"(model-side only)"
        )

        for variant in variants:
            for seed in seeds:
                directory = _gnn_dir(args, variant, lookback, seed)
                label = f"{variant} L={lookback}h seed={seed}"
                if gnn.is_trained(directory) and not args.retrain:
                    print(f"\n  SKIP {label}: already trained at {directory}")
                    skipped.append(label)
                    continue

                def progress(row, label=label):
                    memory = (
                        f", peak {row['peak_reserved_mb'] / 1000:,.2f} GB"
                        if "peak_reserved_mb" in row else ""
                    )
                    print(
                        f"    epoch {row['epoch']:>3}  loss "
                        f"{row['train_loss']:.4f}  val AP "
                        f"{row['val_average_precision']:.4f}  max|logit| "
                        f"{row['max_abs_logit']:,.1f}{memory}"
                    )

                try:
                    with step(f"train {label}"):
                        model = gnn.train_gnn(
                            result.full_df, lookback, variant,
                            params=gnn.GNNParams(seed=seed),
                            spec=spec, node_pre=node_pre, device=device,
                            progress=progress,
                        )
                except torch.cuda.OutOfMemoryError as exc:
                    print(
                        f"\nOUT OF MEMORY training {label}:\n  {exc}",
                        file=sys.stderr,
                    )
                    print(
                        "Not falling back to sampling or chunking - that would"
                        "\nchange the training regime partway through a run."
                        "\nReduce the matrix, or train this configuration alone.",
                        file=sys.stderr,
                    )
                    pd.DataFrame(report).to_csv(
                        out / "train_gnn_partial.csv", index=False
                    )
                    return 4

                model.save(directory)
                training = model.training
                report.append(
                    {
                        "variant": variant, "lookback_h": lookback, "seed": seed,
                        "model_dir": str(directory),
                        "epochs_run": training["epochs_run"],
                        "best_epoch": training["best_epoch"],
                        "best_val_average_precision": training[
                            "best_val_average_precision"
                        ],
                        "final_train_loss": training["history"][-1]["train_loss"],
                        "max_abs_logit": max(
                            r["max_abs_logit"] for r in training["history"]
                        ),
                        "peak_reserved_mb": max(
                            (r.get("peak_reserved_mb") or 0)
                            for r in training["history"]
                        ),
                        "cached_graph_memory_mb": training["cached_graph_memory_mb"],
                        "deterministic": training["seeding"][
                            "deterministic_algorithms"
                        ],
                        "n_training_windows": training["n_training_windows"],
                        "n_validation_windows": training["n_validation_windows"],
                    }
                )
                print(
                    f"  saved {directory} "
                    f"(best epoch {training['best_epoch']}, val AP "
                    f"{training['best_val_average_precision']:.4f})"
                )
                # write the report after every model, so an interrupted run
                # still leaves what it finished
                pd.DataFrame(report).to_csv(out / "train_gnn.csv", index=False)

    frame = pd.DataFrame(report)
    (out / "train_gnn.json").write_text(
        json.dumps(
            {
                "params": gnn.GNNParams().as_dict(),
                "variants": variants, "lookbacks": lookbacks, "seeds": seeds,
                "device": str(device),
                "skipped_already_trained": skipped,
                "models": report,
            },
            indent=2, default=str,
        ),
        encoding="utf-8",
    )
    (out / "train_gnn.md").write_text(
        _NEWLINE.join(
            [
                "# Stage 3.4: GNN training",
                "",
                "Full-batch, one window per step, GINE 3x64 with layer",
                "normalisation and an edge readout MLP. One frozen",
                "hyperparameter configuration, never tuned on validation or",
                "test. Early stopping on validation edge-level average",
                "precision over the validation **detection** split.",
                "",
                "## Models",
                "",
                _markdown_table(frame) if not frame.empty else "_none trained_",
                "",
                "## Timing and memory",
                "",
                steps_markdown(),
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"\nWrote {out / 'train_gnn.md'} (+ .json and .csv)")
    if skipped:
        print(f"Skipped {len(skipped)} already-trained model(s).")
    print("Next: `evaluate-gnn`, which can run in a later CPU session.")
    return 0


def command_evaluate_gnn(args: argparse.Namespace) -> int:
    """Score the trained GNNs. Runs on CPU, in its own session.

    **Window-major.** Each evaluation window is featurised once and scored
    by every model at that lookback, and only the scores are kept. Stage
    3.3 re-featurised every window for every model, which cost roughly 1.2
    of its 1.59 hours; features for a lookback's evaluation windows would be
    ~14 GB, the scores are ~1.6 GB.

    Tau is then chosen per model on validation by campaign-level F1 from the
    model grid, exactly as for XGBoost, and everything is reported against
    the oracle with paired comparisons.

    Every model is also evaluated at the **fixed false-alarm budgets** the
    design requires, with the tau for each budget chosen on validation. That
    is the fair head-to-head view: two models' F1-chosen operating points can
    sit an order of magnitude apart in alert volume, and comparing a detector
    raising 33 alerts a day with one raising 3 is not a comparison of models.

    It writes the per-campaign records as well, which is what makes a direct
    GNN-versus-XGBoost paired comparison possible at all (see
    `compare-models`), plus edge-level average precision and the shape of the
    false-alarm clusters.
    """
    import numpy as np
    import pandas as pd

    from fraudcamp import constants, evaluation, pipeline, windows
    from fraudcamp.evaluation import scorers
    from fraudcamp.models import gnn

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    variants, lookbacks, seeds = _gnn_requested(args)
    tau_grid = (
        tuple(float(v) for v in args.tau_grid.split(","))
        if args.tau_grid
        else evaluation.MODEL_TAU_GRID
    )

    try:
        import torch
    except ImportError as exc:
        print(f"torch is not installed: {exc}", file=sys.stderr)
        return 2
    if ensure_torch_geometric(install=not args.no_install)["version"] is None:
        print("torch_geometric is unavailable; cannot evaluate.", file=sys.stderr)
        return 2

    wanted = [
        (variant, lookback, seed)
        for variant in variants for lookback in lookbacks for seed in seeds
    ]
    missing = [
        str(_gnn_dir(args, *key)) for key in wanted
        if not gnn.is_trained(_gnn_dir(args, *key))
    ]
    if missing:
        print(
            "No trained model at:" + _NEWLINE
            + _NEWLINE.join("  " + m for m in missing)
            + _NEWLINE + "Run `train-gnn` first; its output directory can be"
            + _NEWLINE + "carried into this session as a notebook input.",
            file=sys.stderr,
        )
        return 2

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("=" * 78)
    print("STAGE 3.4: EVALUATE THE CENTRALIZED GNN")
    print("=" * 78)
    print(f"device: {device} (CPU is expected and sufficient here)")
    print(f"tau grid: {list(tau_grid)}")

    with step("build pipeline"):
        result = pipeline.build(Path(args.config))
    print(f"  rows: {len(result.full_df):,}, campaigns: {len(result.camp):,}")

    def oracle(window, t):
        return scorers.oracle_scores(window["Is Laundering"].to_numpy())

    summary_rows: list[dict] = []
    curve_rows: list[dict] = []
    tau_choices: list[dict] = []
    tau_choices_done: dict[tuple, float] = {}
    paired_rows: list[dict] = []
    paired_notes: list[str] = []
    edge_taus: list[dict] = []
    inference_rows: list[dict] = []
    model_outcomes: dict[tuple, list] = {}
    curves_done: dict[tuple, list] = {}
    budget_taus_done: dict[tuple, dict] = {}
    budget_rows: list[dict] = []
    operating_rows: list[dict] = []
    outcome_rows: list[dict] = []
    cluster_rows: list[dict] = []
    edge_rows: list[dict] = []
    unreachable_noted: set = set()

    for lookback in lookbacks:
        # every detection time any split needs, scored once per model
        # every detection time any split needs, including validation for
        # tau selection, as one sorted set so each is featurised once
        needed = sorted(
            {
                t
                for split in set(splits) | {"val"}
                for t in windows.evaluation_detection_times(split)
            }
        )
        models = {
            (variant, seed): gnn.TrainedGNN.load(
                _gnn_dir(args, variant, lookback, seed), device=device
            )
            for variant in variants for seed in seeds
        }
        tables: dict[tuple, dict] = {key: {} for key in models}

        # Window-major, and one graph build per (window, VARIANT) rather
        # than per model: the five seeds of a variant consume byte-identical
        # graphs, and featurising is far dearer than a forward pass.
        by_variant: dict[str, list] = {}
        for (variant, seed) in models:
            by_variant.setdefault(variant, []).append(seed)

        with step(
            f"score {len(needed)} windows with {len(models)} model(s), "
            f"L={lookback}h"
        ):
            total_edges = 0
            for t in needed:
                window = windows.window_slice(result.full_df, t, lookback)
                if len(window) == 0:
                    continue
                total_edges += len(window)
                for variant, variant_seeds in by_variant.items():
                    reference = models[(variant, variant_seeds[0])]
                    built_at = time.perf_counter()
                    graph = reference.build_graph(window, t).to(device)
                    build_seconds = time.perf_counter() - built_at
                    for seed in variant_seeds:
                        started = time.perf_counter()
                        scores = models[(variant, seed)].score_graph(
                            graph, device=device
                        )
                        forward_seconds = time.perf_counter() - started
                        tables[(variant, seed)][pd.Timestamp(t)] = scores.astype(
                            np.float32
                        )
                        inference_rows.append(
                            {
                                "variant": variant, "seed": seed,
                                "lookback_h": lookback, "t": str(t),
                                "n_edges": len(window),
                                "build_seconds": round(build_seconds, 3),
                                "forward_seconds": round(forward_seconds, 3),
                                "build_us_per_edge": round(
                                    build_seconds / len(window) * 1e6, 3
                                ),
                                "forward_us_per_edge": round(
                                    forward_seconds / len(window) * 1e6, 3
                                ),
                            }
                        )
                    del graph
        cached_mb = sum(
            sum(v.nbytes for v in table.values()) for table in tables.values()
        ) / 1e6
        print(
            f"  featurised {len(needed)} windows once each ({total_edges:,} "
            f"edges), cached {cached_mb:,.0f} MB of scores for "
            f"{len(models)} model(s)"
        )
        if inference_rows:
            forward = np.median([r["forward_us_per_edge"] for r in inference_rows])
            build = np.median([r["build_us_per_edge"] for r in inference_rows])
            print(
                f"  median {build:.2f} us/edge to featurise (once per window "
                f"per variant) and {forward:.2f} us/edge per forward pass"
            )

        for split in splits:
            with step(f"ceiling: oracle on {split}, L={lookback}h"):
                ceiling = evaluation.evaluate_split(
                    result.full_df, result.camp, result.pattern_df,
                    result.accounts_by_campaign, split, oracle,
                    tau=scorers.SANITY_TAU["oracle"], lookback_h=lookback,
                    seed=0, scorer_name="oracle",
                )
            reachable = [o.campaign_id for o in ceiling.outcomes if o.detected]
            for subset in constants.TEST_SUBSETS:
                summary_rows.append(
                    {
                        **evaluation.summarize(
                            ceiling, subset=subset, bootstrap_seed=0,
                            n_resamples=args.bootstrap,
                            oracle_reachable=reachable,
                            oracle_recall=evaluation.summarize(
                                ceiling, subset=subset, bootstrap_seed=0,
                                n_resamples=args.bootstrap,
                                oracle_reachable=reachable,
                            )["campaign_recall"],
                        ),
                        "variant": "oracle", "lookback_h": lookback, "seed": None,
                    }
                )

            for (variant, seed), table in tables.items():
                cached_scorer = _table_scorer(table)
                key = (variant, lookback, seed)
                if key not in tau_choices_done:
                    with step(f"select tau: {variant} L={lookback}h seed={seed}"):
                        tau, curve = evaluation.select_tau(
                            result.full_df, result.camp, result.pattern_df,
                            result.accounts_by_campaign, cached_scorer,
                            tau_grid=tau_grid, lookback_h=lookback, seed=seed,
                            scorer_name=variant, cache_scores=False,
                        )
                    tau_choices_done[key] = tau
                    curves_done[key] = curve
                    for point in evaluation.recall_vs_false_alarms(curve):
                        operating_rows.append(
                            {"variant": variant, "seed": seed, **point}
                        )
                    at_edge = evaluation.tau_is_at_grid_edge(tau, tau_grid)
                    tau_choices.append(
                        {
                            "variant": variant, "lookback_h": lookback,
                            "seed": seed, "chosen_tau": tau, "selected_on": "val",
                            "grid": list(tau_grid), "at_grid_edge": at_edge,
                        }
                    )
                    for row in curve:
                        curve_rows.append(
                            {"variant": variant, "seed": seed, **row}
                        )
                    print(f"  {variant} L={lookback}h s{seed}: tau = {tau}")
                    if at_edge:
                        edge_taus.append(
                            {"variant": variant, "lookback_h": lookback,
                             "seed": seed, "chosen_tau": tau}
                        )
                        print(
                            f"    *** tau {tau} is at an EDGE of the grid ***"
                        )
                tau = tau_choices_done[key]

                with step(
                    f"evaluate {variant} on {split}, L={lookback}h, seed={seed}"
                ):
                    evaluated = evaluation.evaluate_split(
                        result.full_df, result.camp, result.pattern_df,
                        result.accounts_by_campaign, split, cached_scorer,
                        tau=tau, lookback_h=lookback, seed=seed,
                        scorer_name=variant,
                    )
                model_outcomes[(variant, lookback, seed, split)] = evaluated.outcomes
                tagged = {
                    "model": "gnn", "variant": variant,
                    "ablation": _ablation(variant), "operating_point": "f1",
                }
                outcome_rows.extend(
                    evaluation.outcome_records(evaluated, **tagged)
                )
                cluster_rows.extend(
                    evaluation.cluster_size_rows(evaluated, **tagged)
                )
                for subset in constants.TEST_SUBSETS:
                    ceiling_recall = evaluation.summarize(
                        ceiling, subset=subset, bootstrap_seed=0,
                        n_resamples=args.bootstrap, oracle_reachable=reachable,
                    )["campaign_recall"]
                    summary_rows.append(
                        {
                            **evaluation.summarize(
                                evaluated, subset=subset, bootstrap_seed=0,
                                n_resamples=args.bootstrap,
                                oracle_reachable=reachable,
                                oracle_recall=ceiling_recall,
                            ),
                            "variant": variant, "lookback_h": lookback,
                            "seed": seed,
                        }
                    )

                paired = evaluation.paired_lead_time_comparison(
                    ceiling.outcomes, evaluated.outcomes, "oracle", variant,
                    split=split, bootstrap_seed=0,
                )
                paired_rows.append(
                    {"comparison": "model_vs_oracle", "lookback_h": lookback,
                     "seed": seed, **paired.as_dict()}
                )
                paired_notes.append(
                    f"[{split}, L={lookback}h, seed {seed}, vs the ceiling] "
                    + evaluation.describe_paired_comparison(paired)
                )

                # the fixed false-alarm budgets. The tau for each budget is
                # chosen on validation, from the same curve the F1 tau came
                # from, so no test information enters the operating point.
                if key not in budget_taus_done:
                    budget_taus_done[key] = {
                        budget: evaluation.select_tau_for_budget(
                            curves_done[key], budget
                        )
                        for budget in evaluation.FALSE_ALARM_BUDGETS
                    }
                    print(
                        f"  {variant} L={lookback}h s{seed} budget taus: "
                        + ", ".join(
                            f"{b}/day -> "
                            + ("unreachable" if t is None else str(t))
                            for b, t in budget_taus_done[key].items()
                        )
                    )
                for budget, budget_tau in budget_taus_done[key].items():
                    if budget_tau is None:
                        if (key, budget) in unreachable_noted:
                            continue
                        unreachable_noted.add((key, budget))
                        cheapest = min(
                            row["false_alarms_per_day"]
                            for row in curves_done[key]
                        )
                        budget_rows.append(
                            {
                                "variant": variant, "lookback_h": lookback,
                                "seed": seed, "budget_per_day": budget,
                                "tau": None, "reachable": False, "split": None,
                                "campaign_recall": None,
                                "median_lead_time_h": None,
                                "false_alarms_per_day": None,
                                "note": (
                                    f"cheapest tau on the grid gives "
                                    f"{cheapest:,.1f}/day"
                                ),
                            }
                        )
                        continue
                    with step(
                        f"{variant} at budget {budget}/day on {split}, "
                        f"L={lookback}h, seed={seed}"
                    ):
                        at_budget = evaluation.evaluate_split(
                            result.full_df, result.camp, result.pattern_df,
                            result.accounts_by_campaign, split, cached_scorer,
                            tau=budget_tau, lookback_h=lookback, seed=seed,
                            scorer_name=variant,
                        )
                    budget_summary = evaluation.summarize(
                        at_budget, subset="all", bootstrap_seed=0,
                        n_resamples=args.bootstrap,
                    )
                    tagged = {
                        "model": "gnn", "variant": variant,
                        "ablation": _ablation(variant),
                        "operating_point": f"budget_{budget}",
                    }
                    outcome_rows.extend(
                        evaluation.outcome_records(at_budget, **tagged)
                    )
                    cluster_rows.extend(
                        evaluation.cluster_size_rows(at_budget, **tagged)
                    )
                    budget_rows.append(
                        {
                            "variant": variant, "lookback_h": lookback,
                            "seed": seed, "budget_per_day": budget,
                            "tau": budget_tau, "reachable": True,
                            "split": split,
                            "campaign_recall": budget_summary["campaign_recall"],
                            "median_lead_time_h": budget_summary[
                                "median_lead_time_h"
                            ],
                            "median_frac_observed_at_detection": budget_summary[
                                "median_frac_observed_at_detection"
                            ],
                            "false_alarms_per_day": budget_summary[
                                "false_alarms_per_day"
                            ],
                            "n_campaigns": budget_summary["n_campaigns"],
                            "n_detected": budget_summary["n_detected"],
                            "note": "",
                        }
                    )

                # a partial report after every configuration, so an
                # interrupted session loses at most one
                pd.DataFrame(summary_rows).to_csv(
                    out / "evaluate_gnn_partial.csv", index=False
                )

        # the scores are already in hand, so this is a read, not a rescore
        for (variant, seed), table in tables.items():
            with step(f"edge metrics: {variant}, L={lookback}h, seed={seed}"):
                edge_rows.extend(
                    _edge_metric_rows(
                        result.full_df, _table_scorer(table), splits, lookback,
                        model="gnn", variant=variant,
                        ablation=_ablation(variant), seed=seed,
                    )
                )
            for row in edge_rows:
                if (
                    row.get("window") == "pooled" and row.get("seed") == seed
                    and row.get("variant") == variant
                    and row.get("lookback_h") == lookback
                ):
                    print(
                        f"  edge AP [{row['window_set']}]: "
                        f"{row['average_precision']:.4f} "
                        f"({row['ap_lift']:,.0f}x the positive rate "
                        f"{row['positive_rate']:.5f}), P@P "
                        f"{row['precision_at_n_positive']:.3f}"
                    )
        del models, tables

    def fmt(value, spec=".3f"):
        return format(value, spec) if value is not None else "-"

    print(_NEWLINE + "=" * 120)
    print(
        f"{'variant':<30}{'L':>3} {'split':<7}{'seed':>5} {'subset':<20}"
        f"{'tau':>7}{'recall':>8}{'vs ceil':>9}{'FA/day':>9}{'lead_h':>9}"
    )
    print("-" * 120)
    for row in summary_rows:
        print(
            f"{row['variant']:<30}{row['lookback_h']:>3} {row['split']:<7}"
            f"{(str(row['seed']) if row['seed'] is not None else '-'):>5} "
            f"{row['test_subset']:<20}{row['tau']:>7}"
            f"{fmt(row['campaign_recall']):>8}"
            f"{fmt(row['recall_relative_to_ceiling']):>9}"
            f"{row['false_alarms_per_day']:>9,.1f}"
            f"{fmt(row['median_lead_time_h'], '.1f'):>9}"
        )
    print("=" * 120)
    print(_NEWLINE + "PAIRED COMPARISONS")
    for note in paired_notes:
        print(f"  {note}")

    pd.DataFrame(summary_rows).to_csv(out / "evaluate_gnn.csv", index=False)
    pd.DataFrame(curve_rows).to_csv(out / "evaluate_gnn_tau_curve.csv", index=False)
    pd.DataFrame(paired_rows).to_csv(out / "evaluate_gnn_paired.csv", index=False)
    pd.DataFrame(inference_rows).to_csv(
        out / "evaluate_gnn_inference.csv", index=False
    )
    pd.DataFrame(budget_rows).to_csv(out / "evaluate_gnn_budgets.csv", index=False)
    pd.DataFrame(operating_rows).to_csv(
        out / "evaluate_gnn_operating.csv", index=False
    )
    pd.DataFrame(outcome_rows).to_csv(out / "evaluate_gnn_outcomes.csv", index=False)
    pd.DataFrame(cluster_rows).to_csv(out / "evaluate_gnn_clusters.csv", index=False)
    pd.DataFrame(edge_rows).to_csv(
        out / "evaluate_gnn_edge_metrics.csv", index=False
    )
    (out / "evaluate_gnn.json").write_text(
        json.dumps(
            {
                "tau_grid": list(tau_grid),
                "tau_choices": tau_choices,
                "tau_at_grid_edge": edge_taus,
                "summary": summary_rows,
                "paired": paired_rows,
                "paired_notes": paired_notes,
                "inference": inference_rows,
                "budgets": budget_rows,
                "operating_curve": operating_rows,
                "edge_metrics": [
                    row for row in edge_rows if row.get("window") == "pooled"
                ],
            },
            indent=2, default=str,
        ),
        encoding="utf-8",
    )
    (out / "evaluate_gnn.md").write_text(
        _NEWLINE.join(
            [
                "# Stage 3.4: GNN results",
                "",
                "Window-major evaluation: each window featurised once and",
                "scored by every model at that lookback. Tau chosen on",
                "validation by campaign-level F1 from the model grid, as for",
                "XGBoost. Reported against the oracle, which is what the",
                "laundering edges alone can yield and not a strict bound.",
                "",
                "## Chosen tau",
                "",
                _markdown_table(pd.DataFrame(tau_choices)),
                "",
                "## Summary",
                "",
                _markdown_table(pd.DataFrame(summary_rows)),
                "",
                "## Paired comparisons",
                "",
                *["- " + note for note in paired_notes],
                "",
                "## At fixed false-alarm budgets",
                "",
                "Tau per budget chosen on validation, from the same curve the",
                "F1 tau came from. This is the view to compare with XGBoost:",
                "the F1-chosen points of two models need not alert at",
                "comparable rates, and recall at ten times the alert volume is",
                "not a better detector.",
                "",
                _markdown_table(pd.DataFrame(budget_rows)),
                "",
                "## Edge-level scoring quality (diagnostic, selects nothing)",
                "",
                "Average precision over the raw edge scores, before any",
                "threshold or clustering. `val_detection` is the four windows",
                "early stopping is allowed to see. Comparing this with",
                "XGBoost's on the same windows separates a difference in",
                "ranking from a difference in how the scores survive",
                "clustering.",
                "",
                _markdown_table(
                    pd.DataFrame(
                        [r for r in edge_rows if r.get("window") == "pooled"]
                    )
                ),
                "",
                "## False-alarm cluster shape",
                "",
                _markdown_table(
                    pd.DataFrame(
                        [r for r in cluster_rows if r.get("kind") == "false_alarm"]
                    )
                ),
                "",
                "## Inference cost",
                "",
                _markdown_table(pd.DataFrame(inference_rows).head(50)),
                "",
                "## Timing",
                "",
                steps_markdown(),
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"{_NEWLINE}Wrote {out / 'evaluate_gnn.md'} (+ .json and 9 CSVs)")
    print(
        "  evaluate_gnn_outcomes.csv holds one row per campaign per operating "
        "point;" + _NEWLINE
        + "  run `compare-models` with it and evaluate_outcomes.csv for the "
        "direct" + _NEWLINE + "  GNN-versus-XGBoost paired comparison."
    )
    if edge_taus:
        print(_NEWLINE + "STOPPING: a chosen tau is at an edge of the model grid.")
        for row in edge_taus:
            print(f"  {row['variant']} L={row['lookback_h']}h s{row['seed']}: "
                  f"tau = {row['chosen_tau']}")
        return 3
    return 0


# --------------------------------------------------------------------------
# stage 3.4.5: two models, compared directly
# --------------------------------------------------------------------------


def _sibling(path: Path, what: str) -> Path:
    """The companion table beside an outcomes file.

    `evaluate_gnn_outcomes.csv` -> `evaluate_gnn_<what>.csv`, so one
    `--a`/`--b` pair locates the edge metrics and cluster shapes too.
    """
    return path.with_name(path.name.replace("_outcomes", f"_{what}"))


def command_compare_models(args: argparse.Namespace) -> int:
    """Compare two models directly, from their saved per-campaign records.

    **Rule 3.** An A-versus-B difference is measured between A and B, never
    inferred from `A vs C` and `B vs C`: each of those medians is taken over
    its own shared set of campaigns, and the two sets are different
    campaigns. This command is the only place a GNN-versus-XGBoost earliness
    claim may come from.

    It reads two `*_outcomes.csv` files and nothing else - no model, no
    features, no transactions - so the comparison can be run in a cheap CPU
    session long after the runs, and the same command serves the Phase 4+
    federated-versus-centralized comparisons.

    Rows are paired on evaluation split, lookback, seed, operating point and
    ablation arm. Both the F1-chosen operating points and each false-alarm
    budget are compared, because two models' F1 points can differ tenfold in
    alert volume and a budget is what makes the comparison like-for-like.
    Earliness and coverage are reported separately, never folded together.
    """
    import pandas as pd

    from fraudcamp import evaluation

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    a_path = Path(args.a) if args.a else out / "evaluate_outcomes.csv"
    b_path = Path(args.b) if args.b else out / "evaluate_gnn_outcomes.csv"
    label_a = args.a_label or "xgboost"
    label_b = args.b_label or "gnn"

    missing = [path for path in (a_path, b_path) if not path.exists()]
    if missing:
        print(
            "No per-campaign records at:" + _NEWLINE
            + _NEWLINE.join("  " + str(path) for path in missing)
            + _NEWLINE
            + "`evaluate` writes evaluate_outcomes.csv and `evaluate-gnn` writes"
            + _NEWLINE
            + "evaluate_gnn_outcomes.csv. Runs from before those existed saved"
            + _NEWLINE
            + "summaries only, so their campaign-level records have to be"
            + _NEWLINE
            + "regenerated by re-running the evaluation - the models themselves"
            + _NEWLINE
            + "do not need retraining.",
            file=sys.stderr,
        )
        return 2

    print("=" * 78)
    print(f"DIRECT COMPARISON: {label_b} against {label_a}")
    print("=" * 78)
    a_records = pd.read_csv(a_path).to_dict("records")
    b_records = pd.read_csv(b_path).to_dict("records")
    print(f"  {label_a}: {len(a_records):,} campaign rows from {a_path}")
    print(f"  {label_b}: {len(b_records):,} campaign rows from {b_path}")

    paired_rows, paired_notes, unmatched = evaluation.compare_outcome_tables(
        a_records, b_records, label_a, label_b,
        bootstrap_seed=args.seed, n_resamples=args.bootstrap,
    )
    coverage = evaluation.coverage_rows(a_records, b_records, label_a, label_b)
    if not paired_rows:
        print(
            "Nothing matched: the two files share no "
            f"{list(evaluation.MATCH_KEYS)} key." + _NEWLINE
            + "Check that both runs cover the same splits, lookbacks, seeds and"
            + _NEWLINE + "operating points.",
            file=sys.stderr,
        )
        return 2

    print(
        f"{_NEWLINE}matched {len(paired_rows)} configurations on "
        f"{list(evaluation.MATCH_KEYS)}"
    )
    if unmatched:
        print(f"  {len(unmatched)} key(s) appear in only one file:")
        for key in unmatched[:20]:
            print(f"    {key}")
        if len(unmatched) > 20:
            print(f"    ... and {len(unmatched) - 20} more")
        print("  those configurations are NOT in the comparison below.")

    print(_NEWLINE + "-" * 118)
    print(
        f"{'split':<7}{'L':>3}{'seed':>5} {'operating':<12}{'arm':<10}"
        f"{'recall_a':>9}{'recall_b':>9}{'both':>6}{'only_a':>7}{'only_b':>7}"
        f"{'b-a (h)':>9}{'CI':>18}"
    )
    print("-" * 118)
    coverage_by_key = {
        (
            row["eval_split"], row["lookback_h"], row["seed"],
            row["operating_point"], row["ablation"],
        ): row
        for row in coverage
    }
    for row in paired_rows:
        key = (
            row["eval_split"], row["lookback_h"], row["seed"],
            row["operating_point"], row["ablation"],
        )
        cover = coverage_by_key.get(key, {})
        low, high = row.get("ci_low_h"), row.get("ci_high_h")
        interval = (
            f"[{low:.1f}, {high:.1f}]" if low is not None and high is not None
            else "[n/a]"
        )
        median = row.get("median_difference_h")
        print(
            f"{str(row['eval_split']):<7}{row['lookback_h']:>3}"
            f"{row['seed']:>5} {str(row['operating_point']):<12}"
            f"{str(row['ablation']):<10}"
            f"{(cover.get('recall_a') if cover.get('recall_a') is not None else float('nan')):>9.3f}"
            f"{(cover.get('recall_b') if cover.get('recall_b') is not None else float('nan')):>9.3f}"
            f"{row['n_both']:>6}{row['n_only_a']:>7}{row['n_only_b']:>7}"
            f"{(median if median is not None else float('nan')):>9.1f}"
            f"{interval:>18}"
        )
    print("-" * 118)
    print(
        f"  b - a, so a positive difference means {label_b} detected earlier"
        + _NEWLINE
        + "  on the campaigns both detect. only_a / only_b is coverage, which is"
        + _NEWLINE
        + "  reported separately and never folded into the earliness number."
    )

    print(_NEWLINE + "PAIRED NOTES")
    for note in paired_notes:
        print(f"  {note}")

    # --- edge-level ranking: which stage the difference lives in ---------
    edge_table = pd.DataFrame()
    a_edge, b_edge = _sibling(a_path, "edge_metrics"), _sibling(b_path, "edge_metrics")
    if a_edge.exists() and b_edge.exists():
        keys = ["window_set", "lookback_h", "seed", "ablation"]
        columns = keys + [
            "n_edges", "n_positive", "positive_rate", "average_precision",
            "ap_lift", "precision_at_n_positive",
        ]
        left = pd.read_csv(a_edge)
        right = pd.read_csv(b_edge)
        left = left[left["window"] == "pooled"][columns]
        right = right[right["window"] == "pooled"][columns]
        edge_table = left.merge(
            right, on=keys, suffixes=(f"_{label_a}", f"_{label_b}"), how="inner"
        )
        if not edge_table.empty:
            edge_table["ap_difference"] = (
                edge_table[f"average_precision_{label_b}"]
                - edge_table[f"average_precision_{label_a}"]
            )
            print(_NEWLINE + "EDGE-LEVEL AVERAGE PRECISION (before any clustering)")
            print(
                f"  {'window set':<14}{'L':>3}{'seed':>5} {'arm':<10}"
                f"{'AP ' + label_a:>16}{'AP ' + label_b:>16}{'b-a':>9}"
            )
            for row in edge_table.to_dict("records"):
                print(
                    f"  {str(row['window_set']):<14}{row['lookback_h']:>3}"
                    f"{row['seed']:>5} {str(row['ablation']):<10}"
                    f"{row[f'average_precision_{label_a}']:>16.4f}"
                    f"{row[f'average_precision_{label_b}']:>16.4f}"
                    f"{row['ap_difference']:>9.4f}"
                )
            print(
                "  If the campaign-level gap is here too, the difference is in"
                + _NEWLINE
                + "  how the edges are ranked. If it is not, the difference is in"
                + _NEWLINE
                + "  how the scores survive thresholding and clustering."
            )
    else:
        print(
            _NEWLINE + "No edge-metric tables beside the outcomes files, so the"
            + _NEWLINE + "edge-versus-clustering diagnostic is not in this report."
        )

    # --- false-alarm cluster shape at matched budgets --------------------
    cluster_table = pd.DataFrame()
    a_clusters = _sibling(a_path, "clusters")
    b_clusters = _sibling(b_path, "clusters")
    if a_clusters.exists() and b_clusters.exists():
        keys = ["eval_split", "lookback_h", "seed", "ablation", "operating_point"]
        columns = keys + [
            "tau", "false_alarms_per_day", "n_clusters", "median_accounts",
            "mean_accounts", "p90_accounts", "max_accounts", "n_3", "n_4",
            "n_5", "n_6_10", "n_11_50", "n_51_200", "n_201_plus",
        ]
        left = pd.read_csv(a_clusters)
        right = pd.read_csv(b_clusters)
        left = left[left["kind"] == "false_alarm"][columns]
        right = right[right["kind"] == "false_alarm"][columns]
        cluster_table = left.merge(
            right, on=keys, suffixes=(f"_{label_a}", f"_{label_b}"), how="inner"
        )
        if not cluster_table.empty:
            print(_NEWLINE + "FALSE-ALARM CLUSTER SHAPE (accounts per cluster)")
            print(
                f"  {'split':<7}{'L':>3}{'seed':>5} {'operating':<12}"
                f"{'FA/day a':>10}{'FA/day b':>10}"
                f"{'median a':>10}{'median b':>10}{'max a':>8}{'max b':>8}"
            )
            for row in cluster_table.to_dict("records"):
                print(
                    f"  {str(row['eval_split']):<7}{row['lookback_h']:>3}"
                    f"{row['seed']:>5} {str(row['operating_point']):<12}"
                    f"{row[f'false_alarms_per_day_{label_a}']:>10,.1f}"
                    f"{row[f'false_alarms_per_day_{label_b}']:>10,.1f}"
                    f"{row[f'median_accounts_{label_a}']:>10,.1f}"
                    f"{row[f'median_accounts_{label_b}']:>10,.1f}"
                    f"{row[f'max_accounts_{label_a}']:>8,.0f}"
                    f"{row[f'max_accounts_{label_b}']:>8,.0f}"
                )
    else:
        print(
            _NEWLINE + "No cluster-shape tables beside the outcomes files, so the"
            + _NEWLINE + "false-alarm size distribution is not in this report."
        )

    pd.DataFrame(paired_rows).to_csv(out / "compare_models_paired.csv", index=False)
    pd.DataFrame(coverage).to_csv(out / "compare_models_coverage.csv", index=False)
    edge_table.to_csv(out / "compare_models_edge_ap.csv", index=False)
    cluster_table.to_csv(out / "compare_models_clusters.csv", index=False)
    (out / "compare_models.json").write_text(
        json.dumps(
            {
                "label_a": label_a, "label_b": label_b,
                "a_path": str(a_path), "b_path": str(b_path),
                "match_keys": list(evaluation.MATCH_KEYS),
                "unmatched_keys": [list(key) for key in unmatched],
                "paired": paired_rows,
                "paired_notes": paired_notes,
                "coverage": coverage,
                "edge_average_precision": edge_table.to_dict("records"),
                "false_alarm_cluster_shape": cluster_table.to_dict("records"),
            },
            indent=2, default=str,
        ),
        encoding="utf-8",
    )
    (out / "compare_models.md").write_text(
        _NEWLINE.join(
            [
                f"# {label_b} against {label_a}, directly",
                "",
                "Paired campaign by campaign, on the campaigns both detect, at",
                f"matched {', '.join(evaluation.MATCH_KEYS)}. The difference is",
                f"`{label_b} - {label_a}`, so positive means {label_b} detected",
                "earlier. Coverage is reported separately and is never folded",
                "into the earliness number: a detector that finds more",
                "campaigns usually shows a lower median lead time, because the",
                "extra ones are the slow, hard campaigns.",
                "",
                "Both the F1-chosen operating points and the fixed false-alarm",
                "budgets are compared. The budget rows are the fair",
                "head-to-head: two models' F1 points need not alert at",
                "comparable rates.",
                "",
                "## Earliness and coverage",
                "",
                _markdown_table(pd.DataFrame(paired_rows)),
                "",
                *["- " + note for note in paired_notes],
                "",
                "## Coverage, each way",
                "",
                _markdown_table(pd.DataFrame(coverage)),
                "",
                "## Edge-level average precision",
                "",
                "Before any threshold or clustering, so it says whether a",
                "campaign-level difference comes from the ranking or from what",
                "survives clustering. `val_detection` is the four windows the",
                "GNN early-stops on.",
                "",
                _markdown_table(edge_table),
                "",
                "## False-alarm cluster shape",
                "",
                _markdown_table(cluster_table),
                "",
                "## Configurations in only one file",
                "",
                (
                    "None - the two files cover the same grid."
                    if not unmatched
                    else _NEWLINE.join(
                        "- " + ", ".join(str(v) for v in key) for key in unmatched
                    )
                ),
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"{_NEWLINE}Wrote {out / 'compare_models.md'} (+ .json and 4 CSVs)")
    return 0


# --------------------------------------------------------------------------
# not yet implemented
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# stage 4.1: the isolated condition
# --------------------------------------------------------------------------


def _isolated_dir(args: argparse.Namespace, target: float, seed: int, institution: int) -> Path:
    """Where one institution's booster lives, named by the cell it belongs to.

    Under `--out` so it survives in /kaggle/working between `train-isolated`
    and `evaluate-isolated`, and so a restarted session can see which cells
    are already done. The name comes from `federation.isolated.cell_name`,
    which both subcommands call, so they cannot disagree about it.
    """
    from fraudcamp.federation import isolated

    root = Path(args.model_dir) if args.model_dir else Path(args.out) / "models"
    return root / "isolated" / isolated.cell_name(target, seed, institution)


def _isolated_requested(args: argparse.Namespace):
    """The (targets, seeds, lookback) this invocation covers.

    Defaults are the **frozen Phase 4 scope**: targets 1.0/0.75/0.5/0.25,
    seeds 0-2, and the single lookback L = 48 chosen by the Phase 3 protocol
    on validation. Widening either is a change to a frozen definition, so it
    has to be asked for explicitly on the command line and recorded.
    """
    from fraudcamp import constants

    targets = (
        [float(v) for v in args.targets.split(",") if v.strip()]
        if args.targets else list(constants.VISIBILITY_TARGETS)
    )
    seeds = (
        [int(v) for v in args.seeds.split(",") if v.strip()]
        if args.seeds else list(constants.PHASE4_SEEDS)
    )
    lookbacks = (
        [int(v) for v in args.lookbacks.split(",") if v.strip()]
        if args.lookbacks else [constants.PHASE4_LOOKBACK_H]
    )
    if len(lookbacks) != 1:
        raise SystemExit(
            f"Phase 4 runs ONE lookback, frozen at L = {constants.PHASE4_LOOKBACK_H}h; "
            f"got {lookbacks}. Carrying two would double a 96-cell matrix and "
            "re-open a selection the Phase 3 protocol already made on validation."
        )
    return targets, seeds, lookbacks[0]


def _edge_tau_rows(institution_rows: list[dict]) -> list[dict]:
    """The cells whose chosen tau sits at an edge of the model grid.

    Carries the tau and **which** edge, because the two directions mean
    opposite things. A tau at the **top** is the stage 3.3 phenomenon:
    per-window class weights of 495-3,461 crush scores against 1 and the
    optimum lies beyond the grid. A tau at the **bottom** is the opposite -
    the most sensitive threshold on the grid is still the best one, so the
    optimum may lie below it. On the 1% sample the bottom edge is expected,
    because the thinned background leaves a positive rate of ~3.3% against the
    full data's 0.102%, so the class weights are ~30 rather than ~500+ and a
    very sensitive detector maximises campaign F1. On the full data either
    edge has to be explained before the numbers are used.
    """
    from fraudcamp import evaluation

    low, high = min(evaluation.MODEL_TAU_GRID), max(evaluation.MODEL_TAU_GRID)
    rows = []
    for row in institution_rows:
        if not row.get("tau_at_grid_edge"):
            continue
        tau = row.get("tau_f1")
        rows.append({
            "visibility_target": row["visibility_target"],
            "seed": row["seed"],
            "institution": row["institution"],
            "tau": tau,
            "edge": "low" if tau == low else ("high" if tau == high else "?"),
        })
    return rows


#: The low-edge F1 tau policy, **changed 2026-11-16 with the user's explicit
#: approval**, after session B stopped on it at target 1.0 seed 2.
#:
#: The pre-registered rule was to STOP: at the full data's 0.102% prevalence
#: the most sensitive threshold on the grid should not be the best one, and if
#: it was, "something is wrong with the training data, the weighting or the
#: grid" - a suspected bug. It is not a bug. Campaign F1 needs a cluster
#: reaching >= 3 of a campaign's accounts at >= 50% purity; a lone institution
#: at target 1.0 has its own ceiling at 0.139 on validation, so it detects
#: nothing at any selective threshold and campaign F1 is ~0 across the whole
#: grid. The optimum then slides to wherever edges are numerous enough to form
#: components at all, which is the floor. The policy had generalised from the
#: *dataset's* prevalence to a *per-institution detector's* optimum, and those
#: depend on different things - reach, not prevalence.
#:
#: The policy is now to RECORD at the floor tau, flag it, and keep the cell in
#: the pooled means. The reason it is recorded rather than excluded: excluding
#: it would drop exactly the starved institutions that demonstrate what
#: fragmentation costs, which would raise the isolated floor - the one arm
#: that must not be flattered, since every Phase 4 contrast is measured
#: against it. A lone bank with a ceiling of 0.139 cannot do that job, and its
#: weak number is the finding, not an error.
#:
#: Because an F1 curve that is flat at ~0 has an arbitrary argmax, recording
#: it is only honest with `f1_best_value` and `f1_degenerate` beside it -
#: added in the same change, with the epsilon fixed at
#: `isolated.F1_DEGENERATE_EPSILON` before any cell ran under this policy.
LOW_EDGE_POLICY = "record_and_flag"
LOW_EDGE_POLICY_DATE = "2026-11-16"


def cells_without_f1_best_value(institution_rows) -> list[str]:
    """Which cells among these rows have a trained institution with no
    `f1_best_value`.

    A cell written before the column existed reads back as NaN, and **NaN is
    not False**: every pooled row reports `n_f1_degenerate`, so a missing
    value counted as not-degenerate would be a different claim from not
    knowing. An untrained institution has no curve and is skipped - that is
    a real `None`, not a gap.
    """
    import pandas as pd

    from fraudcamp.federation import isolated

    frame = pd.DataFrame(list(institution_rows))
    if not len(frame) or "trained" not in frame.columns:
        return []
    trained = frame[
        frame["trained"].map(
            lambda value: value is True or str(value).strip().lower() == "true"
        )
    ]
    if not len(trained):
        return []
    if "f1_best_value" not in trained.columns:
        gaps = trained
    else:
        gaps = trained[pd.to_numeric(
            trained["f1_best_value"], errors="coerce"
        ).isna()]
    return sorted({
        isolated.cell_name(float(row.visibility_target), int(row.seed))
        for row in gaps.itertuples(index=False)
    })


def _require_f1_best_value(institution_rows) -> None:
    """Refuse to write a combined report over cells missing the column.

    Checked at assembly because that is the only place the whole set is in
    one frame, and **refused rather than warned**: a warning in a two-hour
    log is not read, and the figures would already have been quoted by the
    time anyone noticed.
    """
    stale = cells_without_f1_best_value(institution_rows)
    if not stale:
        return
    raise SystemExit(
        f"{len(stale)} cell(s) have no f1_best_value: {', '.join(stale)}."
        f"{_NEWLINE}They were written before the column existed. Every pooled "
        "row reports n_f1_degenerate, and a missing value would be counted as "
        f"not-degenerate, which is a different claim.{_NEWLINE}Backfill them - "
        "it is arithmetic on rows they already wrote, and re-evaluates "
        f"nothing:{_NEWLINE}  python scripts/kaggle/kaggle_runner.py "
        "backfill-f1-value"
    )


def _low_edge_outcome(name: str, cell: dict, args) -> int | None:
    """Apply the low-edge F1 tau policy to one finished cell.

    Returns ``None`` to carry on and record the cell, or an exit code to stop
    with it unrecorded. See :data:`LOW_EDGE_POLICY`: recording is the policy
    as of 2026-11-16, and ``--stop-on-low-edge-tau`` restores the
    pre-registered stop for anyone reproducing the earlier behaviour.

    The policy in force is printed on **every** cell that hits a low edge, so
    a log always says which rule produced its numbers rather than leaving it
    to be inferred from the exit code.
    """
    from fraudcamp.federation import isolated

    flags = cell["flags"]
    if not flags["tau_at_low_edge"]:
        return None

    def _tau(institution, point):
        return next(
            (
                row["tau"] for row in cell["tau_rows"]
                if row["institution"] == institution
                and row["operating_point"] == point
            ),
            None,
        )

    def _best(institution):
        return next(
            (
                row.get("f1_best_value") for row in cell["institution_rows"]
                if row.get("institution") == institution
            ),
            None,
        )

    if args.stop_on_low_edge_tau:
        print(
            f"{_NEWLINE}STOPPING, and NOT recording {name}: an F1 tau sits at "
            "the LOW edge of the model grid, and --stop-on-low-edge-tau "
            "restored the pre-registered stop."
        )
        for institution, point in flags["tau_at_low_edge"]:
            print(
                f"  institution {institution}, point {point}: "
                f"tau = {_tau(institution, point)}"
            )
        print(
            "Nothing from this cell is recorded. The standing policy since "
            f"{LOW_EDGE_POLICY_DATE} is to record it instead; drop the flag "
            "to do that."
        )
        return 3

    print(
        f"{_NEWLINE}LOW-EDGE F1 TAU in {name}. POLICY "
        f"{LOW_EDGE_POLICY!r}, approved {LOW_EDGE_POLICY_DATE}: this cell IS "
        "recorded, at the floor tau, flagged, and kept in the pooled means."
    )
    for institution, point in flags["tau_at_low_edge"]:
        best = _best(institution)
        shown = "unknown" if best is None else f"{best:.4f}"
        print(
            f"  institution {institution}, point {point}: "
            f"tau = {_tau(institution, point)}, best validation campaign F1 "
            f"= {shown}"
        )
    degenerate = flags.get("f1_degenerate") or []
    print(
        f"  f1_degenerate (best F1 <= {isolated.F1_DEGENERATE_EPSILON}): "
        f"{degenerate or 'none'} - where the curve is flat at ~0 the argmax "
        "is arbitrary and the floor tau is not an optimum. Every pooled row "
        "carries n_f1_degenerate, and f1/total_10 stay primary regardless."
    )
    return None


def _truthy_flag(value) -> bool | None:
    """A CSV round trip's idea of a boolean, or ``None`` when it says nothing.

    Distinct from `_reloaded_cell_edges`'s local `truthy`, which collapses
    "unknown" into False because an unknown edge is not an edge. Here the
    three states are different claims: a cell whose `f1_degenerate` is
    missing is not a cell that is known not to be degenerate.
    """
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes"}:
            return True
        if lowered in {"false", "0", "no"}:
            return False
        return None
    try:
        if value != value:  # NaN is not equal to itself
            return None
    except Exception:
        return None
    return bool(value)


def _reclassify_high_edge_reasons(reloaded: dict[str, list[dict]]) -> list[dict]:
    """Re-derive WHY a reloaded cell's high-edge F1 points are undefined.

    A cell written before 2026-11-18 says `TAU_BEYOND_GRID` for every high
    edge, which is the right sentence for only one of the three causes. The
    exclusion itself is unchanged and no number moves - this rewrites the
    reason text in the rows the report is assembled from, so that the one
    report over all twelve cells does not describe `t100_s0` institution 0 as
    an optimum beyond the grid when its validation ceiling is 0.

    Both inputs survive the per-cell round trip: `n_oracle_reachable` is in
    `*_ceilings.csv`, which is written for every cell, and `f1_degenerate` is
    in `*_taus.csv` once `backfill-f1-value` has run. The curve is **not** -
    it lives only in the JSON of the session that evaluated the cell - which
    is why the rule keys on the ceiling first.

    Rows are mutated in place, because `collected` holds the same dict
    objects the caller read them into.
    """
    from fraudcamp.federation import isolated

    reachable: dict[int, int] = {}
    for row in reloaded.get("ceiling_rows", []):
        if str(row.get("eval_split")) != "val":
            continue
        if str(row.get("test_subset")) != "all":
            continue
        try:
            reachable[int(row["institution"])] = int(row["n_oracle_reachable"])
        except (TypeError, ValueError, KeyError):
            continue

    degenerate = _degenerate_flags_by_institution(reloaded)

    changed: list[dict] = []
    for key in ("tau_rows", "summary_rows"):
        for row in reloaded.get(key, []):
            if str(row.get("operating_point")) != "f1":
                continue
            # a high edge is the one undefined point that carries a rejected
            # tau; an unaffordable budget carries none
            rejected = row.get("rejected_tau")
            if rejected is None or rejected != rejected:
                continue
            try:
                institution = int(row["institution"])
            except (TypeError, ValueError, KeyError):
                continue
            was = row.get("undefined_reason")
            now = isolated.high_edge_reason(
                reachable.get(institution), degenerate.get(institution)
            )
            if was == now:
                continue
            row["undefined_reason"] = now
            if key == "tau_rows":
                changed.append({
                    "institution": institution, "was": was, "now": now,
                })
    return changed


def _degenerate_flags_by_institution(
    reloaded: dict[str, list[dict]]
) -> dict[int, bool | None]:
    """A reloaded cell's F1-degeneracy flags, one per institution in its panel.

    The panel is every institution the cell evaluated, not the ones that
    survived into a mean. `f1_degenerate` is the same value on all of an
    institution's tau rows, so any row carries it; a row that carries nothing
    leaves the institution at ``None``, which is what an institution with no
    curve is.
    """
    flags: dict[int, bool | None] = {}
    for row in reloaded.get("tau_rows", []):
        try:
            institution = int(row["institution"])
        except (TypeError, ValueError, KeyError):
            continue
        flag = _truthy_flag(row.get("f1_degenerate"))
        if flag is not None or institution not in flags:
            flags[institution] = flag
    return flags


def _count_as_int(value) -> int | None:
    """An integer count off a reloaded CSV cell, or None for a blank one."""
    if value is None or value != value or value == "":
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _recount_degenerate_on_reload(reloaded: dict[str, list[dict]]) -> list[dict]:
    """Re-take a reloaded cell's degeneracy count over its whole panel.

    `degenerate_summary` counts over the panel rather than over the survivors
    of the mean since 2026-11-18, and the figure travels on every pooled row
    and every union row. Those rows are reloaded verbatim, so without this the
    session that writes the report over all twelve cells publishes nine cells
    as the sessions that evaluated them counted them - `t100_s2` at `1 of 7`
    beside C3's own cells at the new denominator, in one table, with nothing
    saying the two were counted differently. The reason text has the same
    problem and `_reclassify_high_edge_reasons` is its answer; this is the
    same answer for the count.

    Nothing is re-evaluated. The flags come from the cell's own `*_taus.csv`,
    and the count is taken by `isolated.degenerate_summary` itself, so a
    reloaded cell and a fresh one cannot disagree about what it means. It also
    adds `n_institutions` to rows written before that column existed, which is
    what stops the panel size being inferred from the survivor count.
    """
    from fraudcamp.federation import isolated

    flags = _degenerate_flags_by_institution(reloaded)
    if not flags:
        return []
    counted = isolated.degenerate_summary(flags)
    now = (counted["n_f1_degenerate"], counted["n_cells_with_an_f1_curve"])

    seen: dict[tuple, int] = {}
    for key in ("pooled_rows", "union_rows"):
        for row in reloaded.get(key, []):
            was = (
                _count_as_int(row.get("n_f1_degenerate")),
                _count_as_int(row.get("n_cells_with_an_f1_curve")),
            )
            row.update(counted)
            if was == now:
                continue
            seen[(key, was)] = seen.get((key, was), 0) + 1
    return [
        {"rows": key.replace("_rows", ""), "was": was, "now": now,
         "panel": counted["n_institutions"], "n_rows": n}
        for (key, was), n in sorted(seen.items(), key=lambda kv: str(kv[0]))
    ]


def _reloaded_cell_edges(
    reloaded: dict[str, list[dict]]
) -> tuple[list[dict], list[dict]]:
    """A reloaded cell's excluded cells and edge taus, read back off its rows.

    The same two lists `run_cell` produces for a freshly evaluated cell, so a
    report assembled from a mixture of the two treats them identically. Read
    from the cell's own CSVs because those are what the report is being built
    from: anything derived elsewhere could disagree with the rows.

    `tau_edge` and `tau_at_grid_edge` survive the CSV round trip as NaN and as
    numpy bools, so both are coerced rather than trusted - a `"False"` string
    would be truthy and would report an edge on every cell.
    """
    def truthy(value) -> bool:
        if value is None or value is True or value is False:
            return bool(value)
        if isinstance(value, str):
            return value.strip().lower() in {"true", "1", "yes"}
        try:
            return bool(value) and value == value  # NaN is not equal to itself
        except Exception:
            return False

    high = [
        {
            "visibility_target": row["visibility_target"],
            "seed": row["seed"],
            "institution": row["institution"],
            "operating_point": row["operating_point"],
            "undefined_reason": row.get("undefined_reason"),
        }
        for row in reloaded.get("tau_rows", [])
        if isinstance(row.get("tau_edge"), str)
        and row["tau_edge"].strip().lower() == "high"
    ]
    institution_rows = [
        {**row, "tau_at_grid_edge": truthy(row.get("tau_at_grid_edge"))}
        for row in reloaded.get("institution_rows", [])
    ]
    return high, _edge_tau_rows(institution_rows)


def command_train_isolated(args: argparse.Namespace) -> int:
    """Train one booster per institution per (target, seed): stage 4.1.

    Resumable **per (target, seed, institution)**: a finished booster is
    saved immediately and skipped on a restart, so a lost session costs one
    institution rather than a cell.

    An institution with no positive rows in its pooled training matrix is
    recorded as `untrained` and the run continues. That is the approved rule:
    it is a measurable outcome of the condition - a bank with nothing to
    learn from catches nothing - not an error, and a 96-cell run must not
    stop on it.
    """
    import pandas as pd

    from fraudcamp import constants, pipeline
    from fraudcamp.federation import isolated
    from fraudcamp.federation import views as fv

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    targets, seeds, lookback = _isolated_requested(args)

    with step("build pipeline"):
        result = pipeline.build(Path(args.config))
    print(
        f"  rows: {len(result.full_df):,}, campaigns: {len(result.camp):,}, "
        f"eval_ok: {int(result.camp['eval_ok'].sum())}, "
        f"K = {constants.K_INSTITUTIONS}"
    )
    print(
        f"  frozen scope: targets {targets}, seeds {seeds}, L = {lookback}h -> "
        f"{len(targets) * len(seeds) * constants.K_INSTITUTIONS} boosters"
    )

    rows = []
    for target in targets:
        for seed in seeds:
            with step(f"assignment target={target} seed={seed}"):
                assignment, _ = fv.assignment_from_pipeline(
                    result, target=target, seed=seed
                )
            print(f"    {assignment.n_reassigned:,} accounts reassigned")
            for institution in range(constants.K_INSTITUTIONS):
                directory = _isolated_dir(args, target, seed, institution)
                marker = directory / "model_meta.json"
                if marker.exists() and not args.force:
                    print(f"    {directory.name}: already trained, skipping")
                    rows.append({
                        "visibility_target": target, "seed": seed,
                        "lookback_h": lookback, "institution": institution,
                        "skipped": True, "directory": str(directory),
                    })
                    continue
                with step(f"train {directory.name}"):
                    model = isolated.train_isolated(
                        result.full_df, institution, assignment,
                        lookback_h=lookback,
                    )
                row = {
                    "visibility_target": target, "seed": seed,
                    "lookback_h": lookback, "skipped": False,
                    "directory": str(directory), **model.as_row(),
                }
                if model.trained:
                    model.model.save(directory)
                else:
                    directory.mkdir(parents=True, exist_ok=True)
                    (directory / "untrained.json").write_text(
                        json.dumps(
                            {
                                "institution": institution,
                                "visibility_target": target, "seed": seed,
                                "lookback_h": lookback,
                                "n_rows": model.n_rows,
                                "n_positive": model.n_positive,
                                "reason": model.training.get("reason"),
                            },
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                print(
                    f"    institution {institution}: {model.n_rows:,} rows, "
                    f"{model.n_positive:,} positives, {model.tier}"
                )
                rows.append(row)

    frame = pd.DataFrame(rows)
    frame.to_csv(out / "train_isolated.csv", index=False)
    (out / "train_isolated.json").write_text(
        json.dumps(
            {
                "stage": "4.1",
                "condition": isolated.CONDITION,
                "params": vars(xgb_params_for_report()),
                "targets": targets, "seeds": seeds, "lookback_h": lookback,
                "k_institutions": constants.K_INSTITUTIONS,
                "min_positives_to_train": fv.MIN_POSITIVES_TO_TRAIN,
                "models": rows,
            },
            indent=2, default=str,
        ),
        encoding="utf-8",
    )
    trained = frame[~frame.get("skipped", False).astype(bool)] if len(frame) else frame
    untrained = (
        trained[trained["tier"] == isolated.TIER_UNTRAINED]
        if len(trained) and "tier" in trained else trained
    )
    thin = (
        trained[trained["tier"] == isolated.TIER_THIN]
        if len(trained) and "tier" in trained else trained
    )
    (out / "train_isolated.md").write_text(
        _NEWLINE.join([
            "# Stage 4.1: training the isolated condition",
            "",
            "One booster per institution per (visibility target, seed), on that",
            "institution's **own view** of the rule-3 training windows, with the",
            "feature spec fitted on those same views - an institution",
            "standardises with its own statistics, which is what 'alone' means.",
            "",
            "Hyperparameters are the frozen Phase 3 configuration, identical for",
            "every institution, target and seed: tuning per institution would",
            "make the condition a comparison of tuning effort.",
            "",
            f"**Tiers.** 0 positives cannot train (XGBoost needs both classes) and",
            f"is recorded as `untrained` with recall 0; 1-{fv.MIN_POSITIVES_TO_TRAIN - 1}",
            "positives trains and is flagged `thin`. `MIN_POSITIVES_TO_TRAIN` is a",
            "reporting threshold, never a gate.",
            "",
            f"- untrained: **{len(untrained)}** cell(s)",
            f"- thin: **{len(thin)}** cell(s)",
            "",
            "## Per institution",
            "",
            _markdown_table(frame),
            "",
            "## Timing",
            "",
            steps_markdown(),
            "",
        ]),
        encoding="utf-8",
    )
    print(f"\nWrote {out / 'train_isolated.md'} (+ .json and .csv)")
    print("Next: `evaluate-isolated`, which reads these boosters.")
    return 0


def xgb_params_for_report():
    """The frozen hyperparameters, for the report header."""
    from fraudcamp.models import xgb_baseline

    return xgb_baseline.XGBParams()


def command_backfill_f1_value(args: argparse.Namespace) -> int:
    """Add `f1_best_value` / `f1_degenerate` to cells written before they existed.

    **This recomputes nothing and re-runs nothing.** The value is already in
    every finished cell's `_summary.csv`, implicitly: the validation row at
    the `f1` operating point was evaluated at the chosen tau, so its
    `campaign_precision` and `campaign_recall` are precisely the precision and
    recall at the argmax, and campaign F1 is `2PR / (P + R)` of them.
    `select_tau` maximises exactly that quantity over the same validation
    split with the same seed, so the maximum over the curve and the value
    reconstructed here are the same number - verified exactly, to 0.0, over
    all 32 (cell, institution) pairs of the 1% sample dry run, where both the
    curve and the summary row are on disk.

    **An undefined F1 point with a zero validation ceiling is derived, not
    left empty** (2026-11-18). If the institution's own oracle reaches no
    campaign on validation - `n_oracle_reachable` 0 in `*_ceilings.csv` -
    then campaign recall is 0 at every tau for *any* scorer, so campaign F1
    is 0 at every tau and the maximum over the curve is exactly 0.0. That is
    arithmetic on the ceiling, not a measurement, and it is recorded as
    `derived_from_zero_val_ceiling` so it can never be mistaken for one.
    Session B's `t100_s0` institution 0 is this case.

    What still cannot be backfilled: an undefined F1 point with a **non-zero**
    validation ceiling. No validation evaluation was run at a rejected tau,
    and the curve lives only in the JSON of the session that evaluated the
    cell, so there is nothing to reconstruct from. Those get `None`, never 0.

    The gap was previously described as costing nothing, on the grounds that
    such a cell is excluded from every pooled mean either way. That was true
    when nothing keyed on the value. It is **not** true now: `f1_degenerate`
    decides which of the three reasons the exclusion is given, and every
    pooled row counts degeneracy over all institutions, so a missing value
    puts the cell back outside a denominator it belongs in.

    `f1_best_value_source` records which of the five cases each row is.

    **The gate is per row** (corrected 2026-11-18). It used to be per cell -
    a cell holding any value at all was skipped whole - which meant the cell
    the zero-ceiling derivation was written for, holding seven values and one
    gap, was the one cell a plain re-run would not touch. Filling only the
    gaps also protects the other direction: an institution that wrote its own
    value from its own curve keeps it, so a measured maximum is never
    silently replaced by one reconstructed from a summary row. `--force`
    recomputes everything and is the only way to overwrite a measured value.
    """
    import pandas as pd

    from fraudcamp.federation import isolated

    cells_dir = Path(args.cells_dir) if args.cells_dir else (
        Path(args.out) / "isolated_cells"
    )
    if not cells_dir.is_dir():
        raise SystemExit(f"no such directory: {cells_dir}")

    summaries = sorted(cells_dir.glob("*_summary.csv"))
    if not summaries:
        raise SystemExit(f"no finished cells in {cells_dir}")

    print(f"backfilling f1_best_value in {cells_dir}")
    print(
        "  epsilon = "
        f"{isolated.F1_DEGENERATE_EPSILON} (fixed 2026-11-16, before any cell "
        "ran under the recording policy)"
    )
    touched = 0
    for summary_path in summaries:
        name = summary_path.name[: -len("_summary.csv")]
        summary = pd.read_csv(summary_path)

        # how many campaigns this institution's own oracle reaches on the
        # split tau is chosen on. 0 forces the whole curve to 0.
        reachable: dict[int, int] = {}
        ceilings_path = cells_dir / f"{name}_ceilings.csv"
        if ceilings_path.exists():
            ceilings = pd.read_csv(ceilings_path)
            val_all = ceilings[
                (ceilings["eval_split"] == "val")
                & (ceilings["test_subset"] == "all")
            ]
            for _, row in val_all.iterrows():
                count = pd.to_numeric(row.get("n_oracle_reachable"), errors="coerce")
                if pd.notna(count):
                    reachable[int(row["institution"])] = int(count)

        # the one row per institution that holds the value: the F1 point, on
        # VALIDATION (where tau was chosen), over all campaigns
        chosen = summary[
            (summary["operating_point"] == "f1")
            & (summary["eval_split"] == "val")
            & (summary["test_subset"] == "all")
        ]
        # What the cell already holds, per institution. The gate is PER ROW,
        # not per cell (corrected 2026-11-18): a cell written before the
        # zero-ceiling derivation holds a value for every institution except
        # the excluded one, so a per-cell gate - "this cell already has
        # f1_best_value, leave it alone" - skipped precisely the cell the
        # derivation was added for, and a plain re-run would have changed
        # nothing. Filling only the gaps also means a cell that wrote its own
        # values from its own curves is never touched, so a MEASURED maximum
        # is never quietly replaced by one reconstructed from the summary.
        existing: dict[int, float] = {}
        if "f1_best_value" in summary.columns:
            for _, row in chosen.iterrows():
                value = pd.to_numeric(row.get("f1_best_value"), errors="coerce")
                if pd.notna(value):
                    existing[int(row["institution"])] = float(value)

        values: dict[int, float | None] = {}
        sources: dict[int, str] = {}
        for _, row in chosen.iterrows():
            institution = int(row["institution"])
            if institution in existing and not args.force:
                values[institution] = existing[institution]
                sources[institution] = "already_present"
                continue
            if not bool(row.get("defined", False)):
                if reachable.get(institution) == 0:
                    # nothing on validation for any scorer to find, so the
                    # curve is 0 everywhere and its maximum is exactly 0.0
                    values[institution] = 0.0
                    sources[institution] = "derived_from_zero_val_ceiling"
                    continue
                values[institution] = None
                sources[institution] = "undefined_f1_point_not_recoverable"
                continue
            precision = pd.to_numeric(row.get("campaign_precision"), errors="coerce")
            recall = pd.to_numeric(row.get("campaign_recall"), errors="coerce")
            if pd.isna(precision) or pd.isna(recall):
                values[institution] = None
                sources[institution] = "no_val_precision_or_recall"
                continue
            total = float(precision) + float(recall)
            values[institution] = (
                2 * float(precision) * float(recall) / total if total > 0 else 0.0
            )
            sources[institution] = "backfilled_from_val_summary"

        def _apply(frame: pd.DataFrame) -> pd.DataFrame:
            institutions = pd.to_numeric(frame["institution"], errors="coerce")
            frame = frame.copy()
            frame["f1_best_value"] = [
                values.get(int(i)) if pd.notna(i) else None for i in institutions
            ]
            frame["f1_degenerate"] = [
                isolated.f1_is_degenerate(values.get(int(i)))
                if pd.notna(i) else None
                for i in institutions
            ]
            frame["f1_degenerate_epsilon"] = isolated.F1_DEGENERATE_EPSILON
            frame["f1_best_value_source"] = [
                sources.get(int(i), "institution_not_in_val_f1_rows")
                if pd.notna(i) else None
                for i in institutions
            ]
            return frame

        filled = {
            i: v for i, v in values.items()
            if sources.get(i) != "already_present"
        }
        if not filled:
            print(f"  {name}: every institution already has a value, left alone")
            continue

        for suffix in ("institutions", "taus", "summary"):
            path = cells_dir / f"{name}_{suffix}.csv"
            if not path.exists():
                raise SystemExit(
                    f"{name}: {path.name} is missing, so this cell is "
                    "incomplete and must not be backfilled; re-evaluate it"
                )
            _apply(pd.read_csv(path)).to_csv(path, index=False)

        shown = ", ".join(
            f"i{i}={'None' if v is None else format(v, '.4f')}"
            + ("" if sources.get(i) != "already_present" else " (kept)")
            for i, v in sorted(values.items())
        )
        degenerate = sorted(
            i for i, v in values.items() if isolated.f1_is_degenerate(v)
        )
        print(f"  {name}: {shown}")
        print(
            f"    filled {len(filled)} of {len(values)}: "
            + ", ".join(f"i{i} {sources[i]}" for i in sorted(filled))
        )
        print(f"    f1_degenerate: {degenerate or 'none'}")
        touched += 1

    print(
        f"{_NEWLINE}{touched} cell(s) backfilled, {len(summaries)} seen. A cell "
        "whose every institution already has a value is left untouched, and "
        "so is every institution that already has one - the gate is per row, "
        "so a cell holding seven values and one gap gets the gap filled "
        "rather than being skipped whole."
    )
    print(
        "Nothing was re-evaluated: every value above is arithmetic on rows "
        "the cell already wrote."
    )
    return 0


def command_evaluate_isolated(args: argparse.Namespace) -> int:
    """Evaluate the isolated condition: stage 4.1.

    Reads the boosters `train-isolated` saved, chooses each institution's tau
    on **validation only**, computes each institution's **own** oracle
    ceiling through the same mask, and reports the two pooled numbers - the
    per-institution mean (twice: over all institutions and over trained ones)
    and the union, whose primary operating point matches **total** alert
    volume at B / K per institution.

    Resumable per (target, seed): a finished cell's rows are written
    immediately, and a restart skips cells whose CSV already exists.

    Exit 3 if any chosen tau sits at an edge of the model grid - after every
    report is written, because with 96 cells aborting on the first edge tau
    would throw away hours of finished work.
    """
    import pandas as pd

    from fraudcamp import constants, pipeline
    from fraudcamp.federation import isolated
    from fraudcamp.federation import views as fv

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cells_dir = out / "isolated_cells"
    cells_dir.mkdir(parents=True, exist_ok=True)
    targets, seeds, lookback = _isolated_requested(args)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]

    with step("build pipeline"):
        result = pipeline.build(Path(args.config))

    training = None
    training_csv = out / "train_isolated.csv"
    if training_csv.exists():
        training = pd.read_csv(training_csv)

    collected: dict[str, list[dict]] = {
        "institution_rows": [], "tau_rows": [], "ceiling_rows": [],
        "summary_rows": [], "pooled_rows": [], "union_rows": [], "outcome_rows": [],
    }
    keys = {
        "institution_rows": "institutions", "tau_rows": "taus",
        "ceiling_rows": "ceilings", "summary_rows": "summary",
        "pooled_rows": "pooled", "union_rows": "union",
        "outcome_rows": "outcomes",
    }
    cell_reports = []
    edge_taus = []
    high_edge = []

    for target in targets:
        for seed in seeds:
            name = isolated.cell_name(target, seed)
            done = cells_dir / f"{name}_summary.csv"
            if done.exists() and not args.force:
                print(f"\n=== {name}: already evaluated, loading ===", flush=True)
                reloaded: dict[str, list[dict]] = {}
                for key, suffix in keys.items():
                    path = cells_dir / f"{name}_{suffix}.csv"
                    if path.exists():
                        rows = pd.read_csv(path).to_dict("records")
                        reloaded[key] = rows
                        collected[key].extend(rows)
                # A reloaded cell's EXCLUSIONS are part of the report this
                # session writes, so they have to be re-derived from its rows
                # rather than left behind with the session that evaluated it.
                # Without this, the session that writes the authoritative
                # report over all 12 cells would not name the excluded cells
                # among them, and would exit 0 while reporting a tau at a grid
                # edge - the one thing the exit code exists to say.
                # before the edges are read off, so the report carries the
                # reason this session would give rather than the one the
                # session that evaluated the cell was able to give
                for moved in _reclassify_high_edge_reasons(reloaded):
                    print(
                        f"  institution {moved['institution']} f1: reason re-derived "
                        f"at assembly{_NEWLINE}    was: {moved['was']}"
                        f"{_NEWLINE}    now: {moved['now']}",
                        flush=True,
                    )
                # The count beside those rows was taken by the session that
                # evaluated the cell, over the denominator in force then. The
                # report assembled here has to state one denominator.
                for moved in _recount_degenerate_on_reload(reloaded):
                    print(
                        f"  degeneracy count re-taken over the panel on "
                        f"{moved['n_rows']} {moved['rows']} row(s)"
                        f"{_NEWLINE}    was: {moved['was'][0]} of {moved['was'][1]}"
                        f"{_NEWLINE}    now: {moved['now'][0]} of {moved['now'][1]}"
                        f"  (panel {moved['panel']})",
                        flush=True,
                    )
                cell_high, cell_edges = _reloaded_cell_edges(reloaded)
                high_edge.extend(cell_high)
                edge_taus.extend(cell_edges)
                cell_reports.append({
                    "target": target, "seed": seed, "lookback_h": lookback,
                    "reloaded_from": str(done.name),
                    "flags": {
                        "tau_at_high_edge": sorted(
                            (row["institution"], row["operating_point"])
                            for row in cell_high
                        ),
                    },
                })
                if cell_high:
                    print(
                        f"  reloaded with {len(cell_high)} excluded "
                        "(institution, operating point) cell(s)", flush=True
                    )
                continue

            print(
                f"\n=== target {target}, seed {seed}, L = {lookback}h ===",
                flush=True,
            )
            with step(f"assignment {name}"):
                assignment, _ = fv.assignment_from_pipeline(
                    result, target=target, seed=seed
                )

            models = {}
            for institution in range(constants.K_INSTITUTIONS):
                directory = _isolated_dir(args, target, seed, institution)
                meta = directory / "model_meta.json"
                if meta.exists():
                    saved = json.loads(meta.read_text(encoding="utf-8"))
                    trained = saved.get("training", {})
                    models[institution] = isolated.loaded_model(
                        directory, institution, lookback,
                        n_rows=trained.get("n_rows", 0),
                        n_positive=trained.get("n_positive", 0),
                    )
                    continue
                untrained = directory / "untrained.json"
                if untrained.exists():
                    saved = json.loads(untrained.read_text(encoding="utf-8"))
                    models[institution] = isolated.IsolatedModel(
                        institution=institution, lookback_h=lookback,
                        tier=isolated.TIER_UNTRAINED,
                        n_rows=int(saved.get("n_rows", 0)),
                        n_positive=int(saved.get("n_positive", 0)),
                        training={"reason": saved.get("reason")},
                    )
                    continue
                raise SystemExit(
                    f"no saved model or untrained marker for {directory}; run "
                    "`train-isolated` first - this command never trains, so that "
                    "a lost evaluation session never silently retrains on "
                    "different boosters"
                )

            with step(f"evaluate {name}"):
                cell = isolated.run_cell(
                    result, target=target, seed=seed, lookback_h=lookback,
                    splits=tuple(splits), models=models,
                    progress=lambda line: print(line, flush=True),
                )

            flags = cell["flags"]

            code = _low_edge_outcome(name, cell, args)
            if code is not None:
                return code

            for key, suffix in keys.items():
                pd.DataFrame(cell[key]).to_csv(
                    cells_dir / f"{name}_{suffix}.csv", index=False
                )
                collected[key].extend(cell[key])
            cell_reports.append({k: v for k, v in cell.items() if not k.endswith("_rows")})
            if flags["tau_at_grid_edge"] or flags["tau_at_high_edge"]:
                edge_taus.extend(_edge_tau_rows(cell["institution_rows"]))
            fresh_reasons = {
                (row["institution"], row["operating_point"]):
                    row.get("undefined_reason")
                for row in cell["tau_rows"]
            }
            high_edge.extend(
                {"visibility_target": target, "seed": seed,
                 "institution": institution, "operating_point": point,
                 "undefined_reason": fresh_reasons.get((institution, point))}
                for institution, point in flags["tau_at_high_edge"]
            )
            print(
                f"  done in {cell['seconds']}s - untrained {flags['untrained']}, "
                f"thin {flags['thin']}, "
                f"{len(flags['no_affordable_tau'])} (institution, point) pair(s) "
                f"with no affordable tau, {len(flags['tau_at_high_edge'])} "
                "excluded for a tau at the top of the grid, "
                f"f1_degenerate {flags.get('f1_degenerate') or []}"
            )

    _require_f1_best_value(collected["institution_rows"])

    files = {
        "phase4_isolated_institutions.csv": collected["institution_rows"],
        "phase4_isolated_taus.csv": collected["tau_rows"],
        "phase4_isolated_ceilings.csv": collected["ceiling_rows"],
        "phase4_isolated_summary.csv": collected["summary_rows"],
        "phase4_isolated_pooled.csv": collected["pooled_rows"],
        "phase4_isolated_union.csv": collected["union_rows"],
        "phase4_isolated_outcomes.csv": collected["outcome_rows"],
    }
    for filename, rows in files.items():
        pd.DataFrame(rows).to_csv(out / filename, index=False)

    pooled = pd.DataFrame(collected["pooled_rows"])
    union = pd.DataFrame(collected["union_rows"])
    # the headline is test when test was evaluated, and says so otherwise
    # rather than printing an empty table
    headline_split = "test" if "test" in splits else splits[-1]
    headline_pooled = pooled
    headline_union = union
    if len(pooled):
        headline_pooled = pooled[
            (pooled["eval_split"] == headline_split)
            & (pooled["metric"] == "campaign_recall")
        ]
    if len(union):
        headline_union = union[
            (union["eval_split"] == headline_split) & (union["test_subset"] == "all")
        ][[
            "visibility_target", "seed", "operating_point", "campaign_recall",
            "oracle_recall", "recall_relative_to_ceiling", "false_alarms_per_day",
            "summed_false_alarms_per_day", "duplicate_clusters",
            "n_institutions_operating",
        ]]

    (out / "phase4_isolated.json").write_text(
        json.dumps(
            {
                "stage": "4.1",
                "condition": isolated.CONDITION,
                "targets": targets, "seeds": seeds, "lookback_h": lookback,
                "splits": splits,
                "k_institutions": constants.K_INSTITUTIONS,
                "operating_points": isolated.operating_points(),
                "cells": cell_reports,
                "tau_at_grid_edge": edge_taus,
            },
            indent=2, default=str,
        ),
        encoding="utf-8",
    )
    (out / "phase4_isolated.md").write_text(
        _NEWLINE.join([
            "# Stage 4.1: the isolated condition",
            "",
            "Each institution alone: trained on its own visible transactions,",
            "scoring its own visible transactions, forming clusters inside its",
            "own view. No model averaging, no boundary-account sharing. This is",
            "the floor `fedavg` and `fedavg_exchange` have to beat.",
            "",
            "**An institution is restricted by its scorer, not by its data.**",
            "The transactions, campaigns, deadlines, detection grid and horizons",
            "are the global ones Phase 3 used; the scorer returns 0 outside the",
            "institution's view. Visibility restricts what can be scored, never",
            "what is true.",
            "",
            "**Each institution has its own ceiling**, the oracle through the",
            "same mask. The centralized ceiling is never reused for an",
            "institution's number: an institution that sees a quarter of a",
            "campaign's edges could not reach it.",
            "",
            "**Two pooled numbers, never averaged together.** The",
            "per-institution mean is reported twice - over all institutions and",
            "over trained institutions only - because one mean conflates 'cannot",
            "see the campaign' with 'had no labels to learn from'. The union is a",
            "**supervisory** number: a regulator or FIU receiving all K alert",
            "streams, not a bank. No bank can compute it or benefit from the",
            "deduplication.",
            "",
            "**The LEVEL of the per-institution mean is not interpretable on",
            "its own - only differences against 4.2 and 4.3, paired per",
            "institution, are.** K = 8 is a construction, not a sample of",
            "banks, so no number here may be quoted as what a bank achieves",
            "alone. In a paired difference the hub institution sits on both",
            "sides and cancels; in a level it does not. No standard error is",
            "ever taken across the eight institutions.",
            "",
            "**The eight institutions are not exchangeable, so neither mean is",
            "an estimate of what a typical bank achieves.** Banks are walked",
            "into institutions largest-volume-first, into the least loaded, with",
            "ties going to the lowest index - so the dataset's single largest",
            "bank lands in institution 0 every time. Total volume is balanced to",
            "within 3%, but institution 0 is one hub bank plus small ones while",
            "the other seven are many small ones, and a hub is an endpoint of",
            "disproportionately many edges. On the full data institution 0 held",
            "the most training positives in 12 of 12 cells, 44% above the",
            "cross-institution mean, on 2% more rows. Each pooled mean therefore",
            "carries its median, min and max with the institutions that produced",
            "them: the mean is the mean over this fixed panel, and the spread is",
            "what stops it being read as a typical bank.",
            "",
            "A booster loaded from disk carries no training detail, so the row",
            "counts, positive counts and class weights are in",
            "`train_isolated.csv` rather than here. The taus are identical",
            "either way: a booster trained in process and the same booster",
            "saved and reloaded choose the same threshold.",
            "",
            f"## The two pooled numbers ({headline_split}, campaign recall)",
            "",
            "**The F1 point and the budget points are means over DIFFERENT",
            "institution sets, and must not be compared across a row.** The F1",
            "objective needs a campaign that is reachable on validation; a",
            "budget constraint does not. An institution whose own oracle reaches",
            "no campaign on validation has campaign F1 of 0 at every tau, so no",
            "threshold is selectable for it and its F1 point is undefined - while",
            "its budget points are selected from the alarm rate and are perfectly",
            "well defined. On the full data `t100_s2` institution 2 is exactly",
            "this: out of the F1 mean, in all six budget means, and at",
            "`total_10` on test the second best of the eight. **`total_10` is",
            "therefore the primary point with complete membership**, and a",
            "reader comparing an F1 mean against a budget mean within one cell",
            "is comparing over two different panels. `n_institutions_in_mean`",
            "and `undefined_institutions` beside each row say which.",
            "",
            "**Those exclusions raise the isolated arm's F1 mean, and the",
            "direction is stated rather than left implicit.** There are TWO,",
            "both at target 1.0, and each raises its cell's F1 mean by the",
            "same 7/8 scaling, since adding a zero to seven values is a 7/8",
            "scaling whatever the values are:",
            "",
            "* on `t100_s2`, institution 2 is out and the F1 mean is over 7",
            "  of 8; entering it at recall 0 would move the mean from 0.0944",
            "  to 0.0826 on test, 0.0824 to 0.0721 on validation and 0.0583",
            "  to 0.0510 on stress;",
            "* on `t100_s0`, institution 0 is out on the same rule; entering",
            "  it at recall 0 would move the mean from 0.0663 to 0.0580 on",
            "  test, 0.0659 to 0.0577 on validation and 0.0395 to 0.0345 on",
            "  stress.",
            "",
            "Both are **12.5% relative on every split**. The published",
            "isolated floor at target 1.0 is therefore overstated in two of",
            "its three cells, by a known and identical factor.",
            "",
            "**`t100_s0`'s excluded institution is the hub, which is why this",
            "is not a data-poverty case.** Institution 0 holds the dataset's",
            "single largest bank by construction and the most training",
            "positives in 12 of 12 cells, 44% above the cross-institution",
            "mean. It is the best-resourced institution in the panel, and its",
            "validation oracle still reached no campaign at all - so no",
            "threshold was selectable for it by any rule. What target 1.0",
            "concentrates is not volume but a campaign's edges: a campaign",
            "landing wholly inside one institution is unreachable from every",
            "other, and the hub is not exempt from being one of the others. A",
            "reader who assumes the excluded institution was the starved one",
            "has the mechanism backwards.",
            "",
            "Both exclusions are kept anyway, because the alternative is to",
            "publish a number produced by `best_tau`'s tie-break rather than",
            "by the data: the only tau the F1 rule could hand either cell is",
            "the top of the grid, where it raises no alarms at all. An",
            "overstated floor makes federation look *less* useful than it is,",
            "which is the safer way to be wrong here - but it is an",
            "overstatement and is reported as one.",
            "",
            _markdown_table(headline_pooled),
            "",
            f"## The union ({headline_split}, subset all)",
            "",
            "`total_*` points give each institution B / K so the summed volume",
            "meets B; `per_inst_*` points give each institution the full B, and",
            "their summed volume is printed beside them. `per_inst_*` is not a",
            "budgeted point for an isolated institution - the binding count",
            "beside it says how often the budget set the threshold at all.",
            "",
            "**The union's F1 point is not comparable across visibility",
            "targets, because its cost is not.** Measured over all twelve",
            "cells, as summed false alarms a day at the F1 point:",
            "",
            "| target | cheapest cell | dearest cell | union recall |",
            "|---:|---:|---:|---|",
            "| 1.00 | **1,321.5** | **2,119.4** | 0.446-0.571 |",
            "| 0.75 | 39.0 | 74.5 | 0.500-0.625 |",
            "| 0.50 | 61.1 | 86.7 | 0.518-0.607 |",
            "| 0.25 | 53.3 | 252.6 | 0.518-0.696 |",
            "",
            "The factor between target 1.0 and the rest runs from **5.2** -",
            "its cheapest cell against the dearest cell elsewhere - to",
            "**54.4**, its dearest against the cheapest elsewhere. Union",
            "recall sits in the same 0.45-0.70 band at every target, so the",
            "recall column looks comparable and is not.",
            "",
            "**The price is not stable within a target either.** Target 0.25",
            "spans 53.3 to 252.6 a day across its three seeds, a 4.7x range",
            "at one visibility level - `t025_s0` is the outlier, and it is why",
            "no single number can stand for a target's cost. Target 0.75",
            "spans 1.9x and target 1.0 itself 1.6x.",
            "",
            "The cause is in the taus, and it is the same starvation the",
            "degenerate flag marks: at target 1.0 one institution holds a",
            "whole campaign and the rest see almost nothing, their validation",
            "F1 curves are nearly flat, and the F1 rule hands them a very",
            "permissive threshold - 0.05 at `t100_s2` institution 1, 0.1 at",
            "`t100_s0` institution 3 and `t100_s1` institution 4. The union",
            "inherits the flood: on `t100_s2`, institution 1 alone raises",
            "**1,956.0 of the 2,119.4** summed false alarms a day, 92% of the",
            "total.",
            "",
            "Two consequences, in this order. **A union F1 number is never",
            "quoted without its realised false-alarm rate** - that is what",
            "`false_alarms_per_day` and `summed_false_alarms_per_day` are doing",
            "in the table below, and a quotation that drops them is reporting a",
            "recall at an unstated and wildly varying price. And **a",
            "cross-target reading of union recall at the F1 point is confounded",
            "by cost** and must not be made; `total_10` holds alert volume",
            "fixed by construction and is the point that supports it.",
            "",
            "**Which points are primary does not change.** `f1` and `total_10`",
            "were designated in advance, and re-designating them now, on the",
            "strength of a result, would be the post-hoc move this stage is",
            "built to avoid. The F1 point stays, reported with its price.",
            "",
            _markdown_table(headline_union),
            "",
            "## Timing",
            "",
            steps_markdown(),
            "",
        ]),
        encoding="utf-8",
    )
    print(f"\nWrote {out / 'phase4_isolated.md'} (+ .json and 7 CSVs)")
    print(
        "Next: `compare-models` against phase4_isolated_outcomes.csv once 4.2 "
        "exists - it needs `institution` and `visibility_target` in its pairing "
        "key first."
    )
    if high_edge:
        print(
            f"{_NEWLINE}{len(high_edge)} (institution, operating point) cell(s) "
            "were EXCLUDED as undefined because the chosen tau sat at the top "
            "of the grid. They are listed in phase4_isolated_taus.csv with "
            "their rejected tau, and they are excluded from the pooled means "
            "rather than scored 0. The reason beside each one is not "
            "decoration: only one of the three says the optimum lies beyond "
            "the grid."
        )
        for row in high_edge:
            print(
                f"  target {row['visibility_target']} seed {row['seed']} "
                f"institution {row['institution']}: {row['operating_point']}"
                f"{_NEWLINE}    {row.get('undefined_reason')}"
            )
    if edge_taus:
        print(f"{_NEWLINE}STOPPING: a chosen tau is at an edge of the model grid.")
        for row in edge_taus:
            print(
                f"  target {row['visibility_target']} seed {row['seed']} "
                f"institution {row['institution']}: tau = {row['tau']} "
                f"({row['edge']} edge)"
            )
        print(
            "Reports above are complete. A HIGH edge means the optimum lies "
            "beyond the grid, as in stage 3.3; a LOW edge means the most "
            "sensitive threshold on the grid is still the best one. Send them "
            "back and decide the grid before these numbers are used."
        )
        print(
            "An edge tau in a RELOADED cell is reported here too, so a session "
            "that assembles the report from earlier sessions' cells exits 3 for "
            "their edges as well as its own. That is not a new failure - it is "
            "this report describing itself."
        )
        return 3
    return 0


def command_not_yet(args: argparse.Namespace) -> int:
    print(
        f"`{args.command}` is not implemented yet. It arrives with Phase 3 "
        "stage 3.4 (the GNN). Nothing to run.",
        file=sys.stderr,
    )
    return 2


# --------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# stages 4.2, 4.3 and 4.4, and the Phase 4 comparison
# ---------------------------------------------------------------------------
#
# `command_evaluate_isolated` above is deliberately left untouched: sessions B
# and C of stage 4.1 run it, and it is not changed while a run depends on it.
# The three conditions added here share one driver instead, because they
# differ only in which boosters they load and which scorer they build.


def _condition_dir(args: argparse.Namespace, condition: str) -> Path:
    root = Path(args.model_dir) if args.model_dir else Path(args.out) / "models"
    return root / condition


def _load_cell_models(args, directory_for, target, seed, lookback):
    """The K boosters for one cell, or a clear SystemExit naming what is missing.

    Never trains. A missing booster is a missing input, and the useful action
    is always to attach the session that produced it rather than to retrain
    silently on a different model than the one the report will claim.
    """
    from fraudcamp import constants
    from fraudcamp.federation import isolated

    models = {}
    for institution in range(constants.K_INSTITUTIONS):
        directory = directory_for(target, seed, institution)
        meta = directory / "model_meta.json"
        if meta.exists():
            saved = json.loads(meta.read_text(encoding="utf-8"))
            trained = saved.get("training", {})
            models[institution] = isolated.loaded_model(
                directory, institution, lookback,
                n_rows=trained.get("n_rows", 0),
                n_positive=trained.get("n_positive", 0),
            )
            continue
        untrained = directory / "untrained.json"
        if untrained.exists():
            saved = json.loads(untrained.read_text(encoding="utf-8"))
            models[institution] = isolated.IsolatedModel(
                institution=institution, lookback_h=lookback,
                tier=isolated.TIER_UNTRAINED,
                n_rows=int(saved.get("n_rows", 0)),
                n_positive=int(saved.get("n_positive", 0)),
                training={"reason": saved.get("reason")},
            )
            continue
        raise SystemExit(
            f"no saved model or untrained marker for {directory}. This command "
            "never trains, so that a lost session cannot silently swap the "
            "boosters the report is about."
        )
    return models


def _run_condition_cells(
    args: argparse.Namespace,
    conditions: list[str],
    build_cell,
    model_dir_for,
    prefix: str,
    preamble: list[str],
) -> int:
    """The resumable per-cell driver every Phase 4 condition shares.

    `build_cell(result, target, seed, lookback, splits, models, condition,
    say)` returns the cell dict. One call per condition per cell, so a pair
    like 4.3a/4.3b that must share boosters is built in one place.

    Resumable per `(condition, target, seed)`: a finished cell's rows are
    written immediately and a restart reloads them. A reloaded cell's
    exclusions are re-derived from its own rows, for the reason
    `_reloaded_cell_edges` exists - the session that assembles the report has
    to name every cell excluded in it.
    """
    import pandas as pd

    from fraudcamp import constants, pipeline

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cells_dir = out / f"{prefix}_cells"
    cells_dir.mkdir(parents=True, exist_ok=True)
    targets, seeds, lookback = _isolated_requested(args)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]

    with step("build pipeline"):
        result = pipeline.build(Path(args.config))

    keys = {
        "institution_rows": "institutions", "tau_rows": "taus",
        "ceiling_rows": "ceilings", "summary_rows": "summary",
        "pooled_rows": "pooled", "union_rows": "union",
        "outcome_rows": "outcomes",
    }
    collected = {condition: {k: [] for k in keys} for condition in conditions}
    cell_reports, edge_taus, high_edge = [], [], []
    calibration = None

    for target in targets:
        for seed in seeds:
            name = isolated_cell_name(target, seed)
            models = None
            for condition in conditions:
                done = cells_dir / f"{condition}_{name}_summary.csv"
                if done.exists() and not args.force:
                    print(f"\n=== {condition} {name}: already evaluated, loading ===",
                          flush=True)
                    reloaded = {}
                    for key, suffix in keys.items():
                        path = cells_dir / f"{condition}_{name}_{suffix}.csv"
                        if path.exists():
                            rows = pd.read_csv(path).to_dict("records")
                            reloaded[key] = rows
                            collected[condition][key].extend(rows)
                    # before the edges are read off, so the report carries the
                    # reason this session would give rather than the one the
                    # session that evaluated the cell was able to give
                    for moved in _reclassify_high_edge_reasons(reloaded):
                        print(
                            f"  institution {moved['institution']} f1: reason re-derived "
                            f"at assembly{_NEWLINE}    was: {moved['was']}"
                            f"{_NEWLINE}    now: {moved['now']}",
                            flush=True,
                        )
                    # The count beside those rows was taken by the session that
                    # evaluated the cell, over the denominator in force then. The
                    # report assembled here has to state one denominator.
                    for moved in _recount_degenerate_on_reload(reloaded):
                        print(
                            f"  degeneracy count re-taken over the panel on "
                            f"{moved['n_rows']} {moved['rows']} row(s)"
                            f"{_NEWLINE}    was: {moved['was'][0]} of {moved['was'][1]}"
                            f"{_NEWLINE}    now: {moved['now'][0]} of {moved['now'][1]}"
                            f"  (panel {moved['panel']})",
                            flush=True,
                        )
                    cell_high, cell_edges = _reloaded_cell_edges(reloaded)
                    high_edge.extend({**row, "condition": condition} for row in cell_high)
                    edge_taus.extend({**row, "condition": condition} for row in cell_edges)
                    cell_reports.append({
                        "condition": condition, "target": target, "seed": seed,
                        "reloaded_from": done.name,
                    })
                    if cell_high:
                        print(f"  reloaded with {len(cell_high)} excluded cell(s)",
                              flush=True)
                    continue

                if models is None:
                    with step(f"load boosters {name}"):
                        models = _load_cell_models(
                            args, model_dir_for, target, seed, lookback
                        )
                print(f"\n=== {condition}: target {target}, seed {seed}, "
                      f"L = {lookback}h ===", flush=True)
                started = time.perf_counter()
                with step(f"evaluate {condition} {name}"):
                    cell = build_cell(
                        result, target, seed, lookback, tuple(splits), models,
                        condition, lambda line: print(line, flush=True),
                    )
                seconds = time.perf_counter() - started
                if calibration is None:
                    _runs = len(targets) * len(seeds) * len(conditions)
                    _projected = seconds * _runs
                    # Minutes under an hour: this is the line the runbook tells
                    # the operator to act on, and "about 0.0 h" tells them
                    # nothing.
                    _budget = (
                        f"{_projected / 3600:.1f} h"
                        if _projected >= 3600
                        else f"{_projected / 60:.0f} min"
                    )
                    calibration = {"condition": condition, "cell": name,
                                   "seconds": round(seconds, 1),
                                   "cell_runs_in_session": _runs,
                                   "projected_seconds": round(_projected, 1)}
                    print(
                        f"\n  CALIBRATION: the first cell of {condition} took "
                        f"{seconds / 60:.1f} min. This session has {_runs} "
                        f"cell-run(s) in all, so expect about {_budget} "
                        f"({_projected / 3600:.2f} h). Size the remaining "
                        "sessions from this, not from the runbook's estimate. "
                        "Every cell is written as it finishes, so stopping "
                        "early costs the cell in flight and nothing else.",
                        flush=True,
                    )

                flags = cell["flags"]
                code = _low_edge_outcome(f"{condition} {name}", cell, args)
                if code is not None:
                    return code

                for key, suffix in keys.items():
                    pd.DataFrame(cell[key]).to_csv(
                        cells_dir / f"{condition}_{name}_{suffix}.csv", index=False
                    )
                    collected[condition][key].extend(cell[key])
                cell_reports.append({
                    "condition": condition, "target": target, "seed": seed,
                    "seconds": round(seconds, 1),
                    **{k: v for k, v in cell.items() if not k.endswith("_rows")},
                })
                if flags["tau_at_grid_edge"] or flags["tau_at_high_edge"]:
                    edge_taus.extend(
                        {**row, "condition": condition}
                        for row in _edge_tau_rows(cell["institution_rows"])
                    )
                high_edge.extend(
                    {"condition": condition, "visibility_target": target,
                     "seed": seed, "institution": institution,
                     "operating_point": point}
                    for institution, point in flags["tau_at_high_edge"]
                )
                print(f"  done in {seconds:.1f}s", flush=True)

    written = []
    for condition in conditions:
        for key, suffix in keys.items():
            path = out / f"phase4_{condition}_{suffix}.csv"
            pd.DataFrame(collected[condition][key]).to_csv(path, index=False)
            written.append(path.name)

    (out / f"{prefix}.json").write_text(
        json.dumps({
            "conditions": conditions, "targets": targets, "seeds": seeds,
            "lookback_h": lookback, "splits": splits,
            "calibration": calibration,
            "cells": cell_reports, "tau_at_grid_edge": edge_taus,
            "high_edge": high_edge, "files": written,
        }, indent=2, default=str),
        encoding="utf-8",
    )
    (out / f"{prefix}.md").write_text(
        _NEWLINE.join(preamble + [
            "", "## Cells", "",
            _markdown_table(pd.DataFrame(cell_reports)) if cell_reports else "_none_",
            "", "## Timing", "", steps_markdown(), "",
        ]),
        encoding="utf-8",
    )
    print(f"{_NEWLINE}Wrote {out / (prefix + '.md')} (+ .json and "
          f"{len(written)} CSVs)")
    if high_edge:
        print(f"{_NEWLINE}{len(high_edge)} (institution, operating point) "
              "cell(s) were EXCLUDED for a tau at the top of the grid:")
        for row in high_edge:
            print(f"  {row.get('condition')} target {row['visibility_target']} "
                  f"seed {row['seed']} institution {row['institution']}: "
                  f"{row['operating_point']}")
    if edge_taus:
        print(f"{_NEWLINE}STOPPING: a chosen tau is at an edge of the model grid.")
        print("Reports above are complete. An edge tau in a RELOADED cell is "
              "reported here too, so a session that assembles its report from "
              "earlier cells exits 3 for their edges as well as its own.")
        return 3
    return 0


def isolated_cell_name(target: float, seed: int) -> str:
    from fraudcamp.federation import isolated

    return isolated.cell_name(target, seed)


def command_evaluate_fedavg(args: argparse.Namespace) -> int:
    """Stage 4.2: score averaging over stage 4.1's boosters.

    Trains nothing. Reads the SAME boosters stage 4.1 evaluated, applies all K
    of them to each institution's view and averages the scores per edge, so
    4.2 - 4.1 is a scoring contrast over identical cells with identical
    ceilings.
    """
    from fraudcamp.federation import fedavg, isolated

    def build(result, target, seed, lookback, splits, models, condition, say):
        return fedavg.run_cell(
            result, target=target, seed=seed, lookback_h=lookback,
            splits=splits, models=models, progress=say,
        )

    return _run_condition_cells(
        args, [fedavg.CONDITION], build,
        lambda target, seed, institution: _isolated_dir(
            args, target, seed, institution
        ),
        "evaluate_fedavg",
        [
            "# Stage 4.2: the fedavg condition (score averaging)",
            "",
            "Every institution scores **its own view** with all K stage 4.1",
            "boosters, equal weights, nothing retrained. Models move, data",
            "does not.",
            "",
            "**Trees cannot be parameter-averaged** - discrete split",
            "structure, sequential fitting on residuals, different roots on",
            "different views - so the combination happens at the output,",
            "which is the standard analogue. Equal weights because unweighted",
            "is untuned.",
            "",
            "**The ceilings are identical to 4.1's**, because averaging scores",
            "cannot change what an institution can see. That is what makes",
            "4.2 - 4.1 a clean scoring measurement.",
        ],
    )


def command_train_evidence(args: argparse.Namespace) -> int:
    """Stage 4.3: retrain the K boosters per cell on AUGMENTED views.

    Resumable per `(target, seed, institution)`: a finished booster is skipped.
    One `BoundaryEvidence` per cell, shared by the K institutions, because the
    shared node features are a property of the cell and recomputing them per
    institution is most of the cost.
    """
    import pandas as pd

    from fraudcamp import constants, pipeline
    from fraudcamp.federation import evidence as evidence_mod, views as fv

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    targets, seeds, lookback = _isolated_requested(args)

    with step("build pipeline"):
        result = pipeline.build(Path(args.config))

    rows = []
    for target in targets:
        for seed in seeds:
            name = isolated_cell_name(target, seed)
            print(f"{_NEWLINE}=== {name}: target {target}, seed {seed} ===",
                  flush=True)
            with step(f"assignment {name}"):
                assignment, _ = fv.assignment_from_pipeline(
                    result, target=target, seed=seed
                )
            runner = evidence_mod.EvidenceRunner(
                result.full_df, lookback,
                args.max_cached_windows or None,
            )
            provider = runner.provider(assignment)
            print(f"  boundary accounts: {len(provider.boundary_accounts):,}",
                  flush=True)
            for institution in range(constants.K_INSTITUTIONS):
                directory = _evidence_dir(args, target, seed, institution)
                if (directory / "model_meta.json").exists() and not args.force:
                    print(f"  {directory.name}: already trained, skipping",
                          flush=True)
                    rows.append({"visibility_target": target, "seed": seed,
                                 "lookback_h": lookback, "skipped": True,
                                 "institution": institution,
                                 "directory": str(directory)})
                    continue
                with step(f"train {directory.name}"):
                    model = evidence_mod.train_evidence(
                        result.full_df, institution, assignment, provider,
                        lookback_h=lookback,
                    )
                directory.mkdir(parents=True, exist_ok=True)
                if model.trained:
                    model.model.save(directory)
                else:
                    (directory / "untrained.json").write_text(
                        json.dumps({"reason": model.training.get("reason"),
                                    "n_rows": model.n_rows,
                                    "n_positive": model.n_positive}, indent=2),
                        encoding="utf-8",
                    )
                rows.append({"visibility_target": target, "seed": seed,
                             "lookback_h": lookback, "skipped": False,
                             "directory": str(directory), **model.as_row()})
            print(f"  evidence cache: {provider.stats()}", flush=True)

    frame = pd.DataFrame(rows)
    frame.to_csv(out / "train_evidence.csv", index=False)
    (out / "train_evidence.json").write_text(
        json.dumps({"rows": rows, "params": vars(xgb_params_for_report())},
                   indent=2, default=str),
        encoding="utf-8",
    )
    (out / "train_evidence.md").write_text(
        _NEWLINE.join([
            "# Stage 4.3: boosters retrained on augmented views",
            "",
            "Each institution's view carries, for its **boundary accounts**,",
            "the window node features computed across the views that hold",
            "them. No labels, no raw transactions, no features for",
            "non-boundary accounts. The spec is refitted per institution on",
            "the augmented view, so it is fitted on the values the model is",
            "then scored on.",
            "",
            "**The rows do not change.** Only what the model knows about them",
            "does, so every per-institution ceiling is unchanged and 4.3 can",
            "recover more of its ceiling but never lift it.",
            "",
            "## Per institution-cell",
            "",
            _markdown_table(frame) if len(frame) else "_none_",
            "", "## Timing", "", steps_markdown(), "",
        ]),
        encoding="utf-8",
    )
    print(f"{_NEWLINE}Wrote {out / 'train_evidence.md'} (+ .json and .csv)")
    print("Next: `evaluate-evidence`, which reads these boosters.")
    return 0


def _evidence_dir(args, target: float, seed: int, institution: int) -> Path:
    from fraudcamp.federation import isolated

    root = Path(args.model_dir) if args.model_dir else Path(args.out) / "models"
    return root / "evidence" / isolated.cell_name(target, seed, institution)


def command_evaluate_evidence(args: argparse.Namespace) -> int:
    """Stages 4.3a and 4.3b from one set of augmented boosters.

    Both conditions per cell, in one pass, sharing the boosters and the one
    `BoundaryEvidence` - so 4.3b - 4.3a differs in the scoring rule and in
    nothing else, and the shared node features are computed once per window
    for both.
    """
    from fraudcamp.federation import evidence as evidence_mod

    runners: dict[tuple, object] = {}

    def build(result, target, seed, lookback, splits, models, condition, say):
        key = (target, seed)
        if key not in runners:
            runners.clear()  # one cell at a time: the cache is per cell
            runners[key] = evidence_mod.EvidenceRunner(
                result.full_df, lookback, args.max_cached_windows or None
            )
        return evidence_mod.run_cell(
            result, target=target, seed=seed, condition=condition,
            lookback_h=lookback, splits=splits, models=models,
            runner=runners[key], progress=say,
        )

    return _run_condition_cells(
        args,
        [evidence_mod.CONDITION_EVIDENCE, evidence_mod.CONDITION_FEDAVG_EVIDENCE],
        build,
        lambda target, seed, institution: _evidence_dir(
            args, target, seed, institution
        ),
        "evaluate_evidence",
        [
            "# Stages 4.3a and 4.3b: boundary-account evidence",
            "",
            "`evidence` (4.3a) scores each view with that institution's own",
            "augmented booster; against 4.1 this isolates the evidence.",
            "`fedavg_evidence` (4.3b) scores each view with all K augmented",
            "boosters averaged; against 4.2 this isolates the evidence under",
            "federation.",
            "",
            "Both come from the same boosters and the same shared evidence,",
            "so they differ in the scoring rule alone. **Ceilings are",
            "unchanged from 4.1**: node features are shared, rows are not.",
        ],
    )


def command_evaluate_centralized(args: argparse.Namespace) -> int:
    """Stage 4.4: the centralized model re-reported in the Phase 4 cell grid.

    Loads the Phase 3 booster - it does not retrain unless asked - evaluates
    it as the `K = 1` case, and replicates the result across the
    `(target, seed)` cells with each cell's seed as the bootstrap seed.
    """
    import pandas as pd

    from fraudcamp import pipeline
    from fraudcamp.federation import centralized as centralized_mod
    from fraudcamp.models import xgb_baseline

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    targets, seeds, lookback = _isolated_requested(args)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    policy = args.model_seed_policy or centralized_mod.PHASE4_POLICY
    model_seeds = centralized_mod.model_seed_policy(policy)
    print(f"model-seed policy {policy!r} -> model seed(s) {list(model_seeds)}")

    with step("build pipeline"):
        result = pipeline.build(Path(args.config))

    boosters = {}
    retrained: dict[int, bool] = {}
    for model_seed in model_seeds:
        directory = _model_dir(args, "xgboost_centralized", lookback, model_seed)
        if directory.exists() and (directory / "xgb_model.json").exists():
            with step(f"load centralized L{lookback} s{model_seed}"):
                boosters[model_seed] = xgb_baseline.TrainedBaseline.load(directory)
            retrained[model_seed] = False
            print(f"  loaded {directory}")
            continue
        if not args.retrain:
            raise SystemExit(
                f"no Phase 3 centralized booster at {directory}. Attach the "
                "Phase 3 model output, or pass --retrain to train one here - "
                "which is a retrain and is reported as such."
            )
        print(f"  RETRAINING centralized L{lookback} s{model_seed}: no saved "
              "booster. This is a retrain and the report says so.")
        with step(f"train centralized L{lookback} s{model_seed}"):
            boosters[model_seed] = xgb_baseline.train_baseline(
                result.full_df, lookback_h=lookback,
                params=xgb_baseline.XGBParams(seed=model_seed),
                variant="xgboost_centralized",
            )
        boosters[model_seed].save(directory)
        retrained[model_seed] = True

    with step("evaluate centralized"):
        central = centralized_mod.run(
            result, boosters, policy, targets=targets, seeds=seeds,
            lookback_h=lookback, splits=tuple(splits),
            progress=lambda line: print(line, flush=True),
            retrained=retrained,
        )
    for model_seed in sorted(central["retrained"]):
        print(f"  provenance, model seed {model_seed}: "
              f"{central['booster_sources'][model_seed]}")
    if central["any_retrained"]:
        print(
            "  THIS REPORT IS A RETRAIN's. Phase 3's booster was not "
            "available, so the comparator was refit here from the same "
            "configuration and seed. Every row says so, and the "
            "reproduction check below is what decides whether the refit "
            "reproduces Phase 3's number."
        )

    written = []
    for key, suffix in (("rows", "summary"), ("tau_rows", "taus"),
                        ("ceiling_rows", "ceilings"),
                        ("outcome_rows", "outcomes")):
        path = out / f"phase4_centralized_{suffix}.csv"
        pd.DataFrame(central[key]).to_csv(path, index=False)
        written.append(path.name)
    (out / "phase4_centralized.json").write_text(
        json.dumps({k: v for k, v in central.items()
                    if k not in ("rows", "tau_rows", "ceiling_rows",
                                 "outcome_rows")},
                   indent=2, default=str),
        encoding="utf-8",
    )
    (out / "phase4_centralized.md").write_text(
        _NEWLINE.join([
            "# Stage 4.4: centralized, inside the Phase 4 cell grid",
            "",
            f"Model-seed policy **{policy}** -> model seed(s) "
            f"{list(model_seeds)}.",
            "",
            ("**THIS IS A RETRAIN.** Phase 3's centralized booster was not "
             "available, so it was refit here from the same configuration "
             "and model seed. The reproduction check below is what decides "
             "whether the refit reproduces Phase 3's number; a deviation "
             "under two campaigns cannot be attributed, because no record "
             "of Phase 3's thread count exists."
             if central["any_retrained"] else
             "**Phase 3's booster was loaded, not retrained.**"),
            "",
            "```json",
            json.dumps(central["booster_sources"], indent=2, default=str),
            "```",
            "",
            "**Phase 4 studies fragmentation, not model seed.** Every",
            "federated booster is model seed 0, so the comparator must be",
            "model seed 0 or the contrast carries a model-seed difference",
            "inside it. Phase 3's headline 0.679 / 0.760 is the mean over its",
            "FIVE model seeds and is a different summary of the same",
            "experiment, not a disagreement with this one.",
            "",
            "Evaluated as the `K = 1` case through a degenerate assignment,",
            "so `total_B` and `per_inst_B` coincide by definition and every",
            "other rule is the one the federated arms were measured by. One",
            "detection run per model seed, replicated across the cells, with",
            "`replicated_from_model_seed` and `n_independent_runs` on every",
            "row so twelve cells cannot be read as twelve measurements.",
            "",
            "## Reproduction check against Phase 3",
            "",
            "```json",
            json.dumps(central["reproduction"], indent=2, default=str),
            "```",
            "", "## Timing", "", steps_markdown(), "",
        ]),
        encoding="utf-8",
    )
    print(f"{_NEWLINE}Wrote {out / 'phase4_centralized.md'} (+ .json and "
          f"{len(written)} CSVs)")
    return 0


def command_compare_conditions(args: argparse.Namespace) -> int:
    """The Phase 4 comparison report: every paired contrast, primary first.

    Reads whatever condition CSVs are present, so stage 4.3 can be dropped
    without invalidating 4.1 / 4.2 / 4.4 - the skipped contrasts are listed
    rather than silently absent. Exits **4** if a pairing rule is violated
    and **5** if the union ceiling does not equal the centralized ceiling on
    the splits where that is claimed - both stop conditions, not bad numbers.

    **Why 5 exists, 2026-12-07.** Stage 4.4 pre-registered a ceiling
    disagreement as a mis-specification stop in the README, and the code
    wrote a `checks` field and carried on. Session F's run returned
    `agrees: false`, exited 0, and the headline printed. The condition is now
    in the code, through `compare.ceiling_stop_required`, narrowed to
    `compare.CEILING_EQUALITY_SPLITS` - the splits the equality was ever
    evidenced on - so the prose and the code say the same thing.
    """
    import pandas as pd

    from fraudcamp.federation import compare as compare_mod

    out = Path(args.out)
    summaries, unions = {}, {}
    for condition in compare_mod.PER_INSTITUTION_CONDITIONS:
        summary = out / f"phase4_{condition}_summary.csv"
        union = out / f"phase4_{condition}_union.csv"
        if summary.exists():
            summaries[condition] = pd.read_csv(summary)
        if union.exists():
            unions[condition] = pd.read_csv(union)
    central_path = out / "phase4_centralized_summary.csv"
    central = pd.read_csv(central_path) if central_path.exists() else None

    print(f"conditions found: {sorted(summaries) or '(none)'}")
    print(f"centralized: {'yes' if central is not None else 'no'}")
    if not summaries:
        raise SystemExit(
            "no condition summary CSVs in "
            f"{out}. Run evaluate-isolated / evaluate-fedavg first."
        )

    # The floor is two campaigns rendered from each row's own denominator, so
    # a frame without those columns would produce a report whose every
    # difference is unflagged. Refused here rather than reported with
    # `below_resolution_floor` null throughout, for the reason
    # `_degenerate_counts` refuses a frame missing `f1_degenerate`: a column
    # of nulls reads as "nothing was over the floor".
    for label, frame in (
        [(f"phase4_{c}_summary.csv", f) for c, f in sorted(summaries.items())]
        + [(f"phase4_{c}_union.csv", f) for c, f in sorted(unions.items())]
        + ([("phase4_centralized_summary.csv", central)]
           if central is not None else [])
    ):
        absent = [
            c for c in compare_mod.DENOMINATOR_COLUMNS if c not in frame.columns
        ]
        if absent:
            raise SystemExit(
                f"{label} is missing {absent}, which the resolution floor is "
                f"computed from ({compare_mod.FLOOR_CAMPAIGNS} campaigns in "
                "each metric's own units). Every difference in the report "
                "would carry below_resolution_floor null, which reads as "
                "'nothing was under the floor'. Re-run the stage that wrote "
                "this file."
            )

    try:
        with step("compare conditions"):
            comparison = compare_mod.compare(
                summaries, unions, central,
                progress=lambda line: print(line, flush=True),
            )
    except compare_mod.NonIdenticalCells as exc:
        print(f"{_NEWLINE}STOPPING: a pairing rule was violated.")
        print(f"  {exc}")
        return 4

    # THE NARROWED CEILING STOP. Decided before the CSVs are written and
    # acted on after them, so the artifacts exist to diagnose from while the
    # exit code still says the comparison must not be reported.
    ceiling = comparison.get("checks", {}).get(
        "union_ceiling_equals_centralized") or {}
    ceiling_stop = compare_mod.ceiling_stop_required(ceiling)

    frame = pd.DataFrame(comparison["rows"])
    frame.to_csv(out / "phase4_compare.csv", index=False)
    head = compare_mod.headline(comparison["rows"])
    head.to_csv(out / "phase4_compare_headline.csv", index=False)
    (out / "phase4_compare.json").write_text(
        json.dumps({k: v for k, v in comparison.items() if k != "rows"},
                   indent=2, default=str),
        encoding="utf-8",
    )
    (out / "phase4_compare.md").write_text(
        _NEWLINE.join([
            "# Phase 4: isolated vs fedavg vs +evidence vs centralized",
            "",
            "Every contrast is a **paired difference over identical cells** -",
            "per `(target, seed, institution)` for a per-institution reading,",
            "per `(target, seed)` for the union and for anything compared",
            "against centralized. A cell undefined on one side removes the",
            "pair, not just its own side.",
            "",
            "**No standard error is taken across institutions.** They are not",
            "exchangeable - institution 0 deterministically holds the",
            "dataset's largest bank - so each difference carries its median,",
            "its range and the number of cells of each sign instead.",
            "",
            "**The resolution floor: two campaigns.** Campaign recall is",
            "`k / n_campaigns`, so one campaign is the smallest difference it",
            "can express and the floor is two of them. Every row carries",
            "`resolution_floor`, two campaigns in that row's own units,",
            "computed from that row's own `n_campaigns` and ceiling rather",
            "than held as a constant - the denominator runs 2 to 76 across",
            "the twelve (eval_split, test_subset) slices, so one constant",
            "would mean a different number of campaigns in each. A difference",
            "flagged `below_resolution_floor` must not be written up as an",
            "effect. Corroboration, not the definition: Phase 3's five-model",
            "seed spread at centralized is 0.661-0.696 recall, which on test",
            "is exactly two campaigns of 56.",
            "",
            "**Where the floor cannot be cleared, the row is UNDECIDABLE and",
            "carries no verdict.** A slice holding two campaigns can express",
            "a difference of at most two campaigns, so the floor is its whole",
            "range: every difference in it would be flagged below the floor",
            "whatever any arm did, and a column of such flags reads as *no",
            "effect* when the true statement is *no effect of the required",
            "size is expressible here*. Such rows carry `floor_decidable`",
            "false, a `floor_undecidable_reason`, and",
            "`below_resolution_floor` **null**. They are excluded from every",
            "below-floor count below. `max_expressible_difference` is on",
            "every row so the comparison can be checked: it is 1.0 for",
            "`campaign_recall` and `1 / oracle_recall` for",
            "`recall_relative_to_ceiling`, which is above 1 where the oracle",
            "does not reach everything - that ratio is not bounded by 1 off",
            "the `oracle_reachable` subset.",
            "",
            "## The floor verdict, and what each count is out of",
            "",
            "```json",
            json.dumps(comparison["floor_decision_counts"], indent=2,
                       default=str),
            "```",
            "",
            "Per-row `n_positive` / `n_zero` / `n_negative` are a different",
            "denominator: the institution-cells inside one group, all of them,",
            "including groups that came out undecidable - a direction is",
            "expressible where a size is not.",
            "",
            "## Checks that must hold before any difference is read",
            "",
            "```json",
            json.dumps(comparison["checks"], indent=2, default=str),
            "```",
            "",
            "## Primary points: `f1` and `total_10`, test, subset `all`",
            "",
            _markdown_table(head) if len(head) else "_none_",
            "",
            "## Contrasts skipped, and why",
            "",
            "```json",
            json.dumps(comparison["skipped"], indent=2, default=str),
            "```",
            "", "## Timing", "", steps_markdown(), "",
        ]),
        encoding="utf-8",
    )
    print(f"{_NEWLINE}Wrote {out / 'phase4_compare.md'} (+ .json and 2 CSVs)")
    for key, value in comparison["checks"].items():
        print(f"  check {key}: {value}")
    for metric, counts in comparison["floor_decision_counts"].items():
        if not counts:
            continue
        print(
            f"  floor {metric}: {counts['below_floor']} below / "
            f"{counts['at_or_above_floor']} at or above, out of "
            f"{counts['decidable']} decidable rows; {counts['undecidable']} "
            f"UNDECIDABLE (no verdict, not counted either way)"
            + (f" on {', '.join(counts['undecidable_slices'])}"
               if counts["undecidable_slices"] else "")
        )

    if ceiling_stop:
        print(f"{_NEWLINE}STOPPING: the union ceiling does not equal the "
              f"centralized ceiling on {ceiling.get('scope')}, where stage "
              "4.4 pre-registers equality as a mis-specification stop.")
        print(f"  in scope: {ceiling.get('in_scope')}")
        for row in ceiling.get("by_slice", []):
            if row.get("in_scope"):
                print(f"  {row['eval_split']}/{row['test_subset']}: ceiling "
                      f"{row['ceiling_union']} against "
                      f"{row['ceiling_centralized']}, n_campaigns "
                      f"{row['n_campaigns_union']} against "
                      f"{row['n_campaigns_centralized']}, over "
                      f"{row['cells']} cells")
        print("  The files above are written so the disagreement can be read, "
              "but no difference of any sign may be reported from them: the "
              "two arms are not over the same accounts and the denominators "
              "are not the same number.")
        return 5
    if ceiling and ceiling.get("agrees") is False:
        print(f"{_NEWLINE}RECORDED, not a stop: the ceilings disagree OUTSIDE "
              f"{ceiling.get('scope')}.")
        for row in ceiling.get("by_slice", []):
            print(f"  {row['eval_split']}/{row['test_subset']}: ceiling "
                  f"{row['ceiling_union']} against "
                  f"{row['ceiling_centralized']}, n_campaigns "
                  f"{row['n_campaigns_union']} against "
                  f"{row['n_campaigns_centralized']}, over {row['cells']} "
                  "cells")
        print("  Those rows carry pure_detection_difference = False. See "
              "compare.CEILING_EQUALITY_SPLITS for why the scope is val and "
              "test.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "command",
        choices=[
            "verify", "pipeline", "features-smoke", "evaluate-scorers",
            "oracle-diagnose", "make-sample", "train", "evaluate",
            "gpu-check", "gpu-probe-windows", "train-gnn", "evaluate-gnn",
            "compare-models", "train-isolated", "evaluate-isolated",
            "backfill-f1-value",
            "evaluate-fedavg", "train-evidence", "evaluate-evidence",
            "evaluate-centralized", "compare-conditions",
        ],
    )
    parser.add_argument(
        "--config",
        default=str(BACKEND / "configs" / "kaggle.yaml"),
        help="pipeline config YAML (default: configs/kaggle.yaml)",
    )
    parser.add_argument(
        "--out",
        default=str(DEFAULT_OUT),
        help="directory for reports and archives (default: /kaggle/working)",
    )
    parser.add_argument(
        "--splits", default="val,test,stress",
        help="evaluate-scorers/evaluate: horizons (default: val,test,stress)",
    )
    parser.add_argument(
        "--lookbacks", default="",
        help="comma-separated lookbacks (default: the candidates, 24 and 48)",
    )
    parser.add_argument(
        "--tau-grid", default="",
        help=(
            "comma-separated taus to sweep on validation (default: "
            "DEFAULT_TAU_GRID for the sanity scorers, MODEL_TAU_GRID for "
            "models)"
        ),
    )
    parser.add_argument(
        "--no-install", action="store_true",
        help="gpu-check: report the environment without pip installing anything",
    )
    parser.add_argument(
        "--allow-cpu", action="store_true",
        help=(
            "gpu-probe-windows / train-gnn: run without a GPU. The probe then "
            "measures nothing; training is simply slow. Development only"
        ),
    )
    parser.add_argument(
        "--retrain", action="store_true",
        help="train-gnn: retrain models that are already saved",
    )
    parser.add_argument(
        "--steps", type=int, default=3,
        help="gpu-probe-windows: training steps to time (default: 3)",
    )
    parser.add_argument(
        "--probe-edges", default="50000,200000,500000",
        help=(
            "gpu-check: edge counts to run the GINEConv smoke test at "
            "(default: 50000,200000,500000)"
        ),
    )
    parser.add_argument(
        "--variants", default="",
        help="train/evaluate: model variants (default: both)",
    )
    parser.add_argument(
        "--seeds", default="",
        help="train/evaluate: comma-separated seeds (default: 0,1,2,3,4)",
    )
    parser.add_argument(
        "--model-dir", default="",
        help="train/evaluate: where models live (default: <out>/models)",
    )
    parser.add_argument(
        "--max-cached-windows", type=int, default=0,
        help=(
            "train-evidence/evaluate-evidence: cap on how many windows of "
            "shared node features to hold at once. 0 means unbounded, which "
            "is fastest and what the sample uses; set it if memory binds on "
            "the full data"
        ),
    )
    parser.add_argument(
        "--model-seed-policy", default="",
        help=(
            "evaluate-centralized: which model seed(s) the comparator uses. "
            "Defaults to the decided policy (matched_seed0); the others give "
            "different centralized numbers and are there to be stated, not "
            "guessed"
        ),
    )
    parser.add_argument(
        "--a", default="",
        help=(
            "compare-models: the first model's outcomes CSV "
            "(default: <out>/evaluate_outcomes.csv)"
        ),
    )
    parser.add_argument(
        "--b", default="",
        help=(
            "compare-models: the second model's outcomes CSV "
            "(default: <out>/evaluate_gnn_outcomes.csv)"
        ),
    )
    parser.add_argument(
        "--a-label", default="",
        help="compare-models: name for the first model (default: xgboost)",
    )
    parser.add_argument(
        "--b-label", default="",
        help="compare-models: name for the second model (default: gnn)",
    )
    parser.add_argument(
        "--targets", default="",
        help=(
            "train-isolated/evaluate-isolated: comma-separated visibility "
            "targets (default: 1.0,0.75,0.5,0.25)"
        ),
    )
    parser.add_argument(
        "--cells-dir", default="",
        help=(
            "backfill-f1-value: the directory of finished per-cell CSVs "
            "(default: <out>/isolated_cells)"
        ),
    )
    parser.add_argument(
        "--allow-low-edge-tau", action="store_true",
        help=(
            "accepted and ignored: recording a low-edge F1 tau has been the "
            "policy since 2026-11-16, so this flag is now the default. Kept "
            "so a cell pasted from an older runbook still runs identically"
        ),
    )
    parser.add_argument(
        "--stop-on-low-edge-tau", action="store_true",
        help=(
            "restore the PRE-REGISTERED behaviour: stop without recording a "
            "cell whose F1 tau sits at the LOW edge of the model grid. The "
            "standing policy since 2026-11-16 is to record and flag it"
        ),
    )
    parser.add_argument(
        "--force", action="store_true",
        help=(
            "train-isolated/evaluate-isolated: redo cells that are already "
            "finished instead of resuming past them"
        ),
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--bootstrap", type=int, default=1000,
        help="bootstrap resamples for confidence intervals",
    )
    parser.add_argument(
        "--false-alarm-limit", type=int, default=200,
        help="oracle-diagnose: how many false-alarm clusters to characterise",
    )
    args = parser.parse_args()

    handlers = {
        "verify": command_verify,
        "pipeline": command_pipeline,
        "features-smoke": command_features_smoke,
        "evaluate-scorers": command_evaluate_scorers,
        "oracle-diagnose": command_oracle_diagnose,
        "make-sample": command_make_sample,
        "gpu-check": command_gpu_check,
        "gpu-probe-windows": command_gpu_probe_windows,
        "train-gnn": command_train_gnn,
        "evaluate-gnn": command_evaluate_gnn,
        "train": command_train,
        "evaluate": command_evaluate,
        "compare-models": command_compare_models,
        "train-isolated": command_train_isolated,
        "evaluate-isolated": command_evaluate_isolated,
        "backfill-f1-value": command_backfill_f1_value,
        "evaluate-fedavg": command_evaluate_fedavg,
        "train-evidence": command_train_evidence,
        "evaluate-evidence": command_evaluate_evidence,
        "evaluate-centralized": command_evaluate_centralized,
        "compare-conditions": command_compare_conditions,
    }
    started = time.perf_counter()
    code = handlers[args.command](args)
    print(f"\nTotal elapsed: {time.perf_counter() - started:,.1f}s", flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
