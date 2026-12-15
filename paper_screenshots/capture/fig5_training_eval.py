#!/usr/bin/env python
"""Print the training record and the campaign-level evaluation, read from the
committed result artifacts in docs/reference/.

Figure 5 of the paper shows this script's output. It runs no model and loads
no dataset: every number is read from the CSVs a Kaggle session wrote and this
repository committed. Recall, alert-rate and lead-time figures are means over
the five model seeds; the oracle ceiling is seedless, so it has one row.

Output is kept under 72 columns so it stays legible at one IEEE column width.

    python paper_screenshots/capture/fig5_training_eval.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / "docs" / "reference"

SPLIT, SUBSET = "test", "all"
WIDTH = 70


def main() -> None:
    print("$ python capture/fig5_training_eval.py")
    print("reading docs/reference/*.csv -- committed run records")
    print()

    tb = pd.read_csv(REF / "train_baseline.csv")
    tb = tb[tb.variant == "xgboost_centralized"]
    tg = pd.read_csv(REF / "train_gnn.csv")

    print("TRAINING  boosted edge scorer (XGBoost 3.4.1, 300 trees, d=6)")
    print("-" * WIDTH)
    print(f"{'L':>3}  {'seeds':>5}  {'windows':>7}  {'train rows':>11}"
          f"  {'positives':>9}  {'pos rate':>8}")
    for L, g in tb.groupby("lookback_h"):
        print(f"{L:>3}  {len(g):>5}  {int(g.n_windows.iloc[0]):>7}"
              f"  {int(g.n_rows.iloc[0]):>11,}"
              f"  {int(g.n_positive.iloc[0]):>9,}"
              f"  {g.positive_rate.iloc[0]:>8.5f}")
    print(f"     66 features per row (54 edge + 2 x 6 account)")
    print()

    print("TRAINING  GNN edge scorer (GINEConv, PyTorch Geometric)")
    print("-" * WIDTH)
    print(f"{'L':>3}  {'seed':>4}  {'epochs':>6}  {'best':>4}"
          f"  {'val AP':>7}  {'loss':>7}  {'GPU MB':>7}")
    for _, r in tg.iterrows():
        print(f"{int(r.lookback_h):>3}  {int(r.seed):>4}"
              f"  {int(r.epochs_run):>6}  {int(r.best_epoch):>4}"
              f"  {r.best_val_average_precision:>7.4f}"
              f"  {r.final_train_loss:>7.4f}  {r.peak_reserved_mb:>7.1f}")
    print()

    frames = []
    for name in ("evaluate_baseline.csv", "evaluate_gnn.csv"):
        d = pd.read_csv(REF / name)
        frames.append(d[(d.split == SPLIT) & (d.test_subset == SUBSET)])
    ev = pd.concat(frames, ignore_index=True)
    ev = ev[~ev.variant.str.endswith("no_format")]
    # The oracle row is the same seedless ceiling in both files.
    ev = ev.drop_duplicates(subset=["variant", "lookback_h", "seed", "tau"])

    print(f"CAMPAIGN-LEVEL EVALUATION  test split, subset all, "
          f"{int(ev.n_campaigns.iloc[0])} campaigns")
    print("-" * WIDTH)
    print(f"{'scorer':<12}{'L':>3} {'n':>2}  {'recall':>6}  {'ceil':>5}"
          f"  {'frac':>5}  {'alerts/d':>8}  {'lead h':>6}")
    labels = {"oracle": "oracle", "xgboost_centralized": "boosted",
              "gnn_centralized": "GNN"}
    for L in (24, 48):
        for variant, label in labels.items():
            g = ev[(ev.variant == variant) & (ev.lookback_h == L)]
            if g.empty:
                continue
            print(f"{label:<12}{L:>3} {len(g):>2}"
                  f"  {g.campaign_recall.mean():>6.3f}"
                  f"  {g.oracle_recall.mean():>5.3f}"
                  f"  {g.recall_relative_to_ceiling.mean():>5.3f}"
                  f"  {g.false_alarms_per_day.mean():>8.2f}"
                  f"  {g.median_lead_time_h.mean():>6.2f}")
    print()
    print("detected = a cluster of purity >= 0.5 over >= 3 of the")
    print("campaign's accounts. The oracle scores true labels through the")
    print("same clustering, so the ceiling is structural, not 1.0.")


if __name__ == "__main__":
    main()
