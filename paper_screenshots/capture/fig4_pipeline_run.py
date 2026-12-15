#!/usr/bin/env python
"""Real run of load -> causal window -> edge featurisation, on the 1% sample.

Figure 4 of the paper shows this script's output beside the source it calls.
It is deliberately small: it runs on `backend/data/sample/HI-Small_Trans.csv`
(1% of the ledger, ~54k rows) so the figure can be regenerated on a laptop in
seconds. The full-ledger counts printed at the end are read from the committed
artifact `backend/artifacts/summary.json`; they are not produced by this run.

Output is kept under 72 columns so it stays legible at one IEEE column width.

    python paper_screenshots/capture/fig4_pipeline_run.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend" / "src"))

import pandas as pd  # noqa: E402

from fraudcamp import features, load_data, windows  # noqa: E402

SAMPLE = ROOT / "backend" / "data" / "sample" / "HI-Small_Trans.csv"
SUMMARY = ROOT / "backend" / "artifacts" / "summary.json"


def main() -> None:
    print("$ python capture/fig4_pipeline_run.py")
    print()

    df = load_data.load_transactions(SAMPLE)
    accounts = len(set(df["src"]) | set(df["dst"]))
    print("load_transactions(data/sample/HI-Small_Trans.csv)")
    print(f"  {len(df):,} rows   {accounts:,} accounts   "
          f"{int(df['Is Laundering'].sum()):,} laundering")
    print(f"  span  {df['ts'].min():%Y-%m-%d %H:%M}  ->  "
          f"{df['ts'].max():%Y-%m-%d %H:%M}")
    print()

    # Causal slice: [t - L, t). The upper bound is strict -- a transaction
    # stamped exactly t is in the future for a detector standing at t.
    t = pd.Timestamp("2022-09-05 00:00:00")
    for lookback_h in (24, 48):
        w = windows.build_window(df, t, lookback_h=lookback_h)
        print(f"build_window(t=2022-09-05 00:00, L={lookback_h})   "
              f"[{w.start:%m-%d %H:%M}, {w.t:%m-%d %H:%M})")
        print(f"  {w.n_transactions:,} transactions   "
              f"{w.n_laundering:,} laundering")
    print()

    # The spec (vocabularies + scaler) is fitted on the sample's TRAINING
    # windows only -- never on val, test or stress.
    train_t = windows.detection_times_for_split("train")
    train_windows = list(windows.iter_windows(df, train_t, lookback_h=48))
    spec = features.fit_feature_spec(train_windows, lookback_h=48)
    wf = features.build_window_features(
        windows.build_window(df, t, lookback_h=48), spec)
    matrix, _ = wf.xgboost_matrix()

    print(f"fit_feature_spec({len(train_windows)} train windows)"
          f" + build_window_features(w48)")
    print(f"  {len(wf.edge_feature_names)} edge features   "
          f"{len(wf.node_feature_names)} node features per account")
    print(f"  graph   {wf.n_nodes:,} nodes / {wf.n_edges:,} edges")
    print(f"  xgboost_matrix  {matrix.shape}  = "
          f"{len(wf.edge_feature_names)} edge + 2 x "
          f"{len(wf.node_feature_names)} account")
    print()

    s = json.load(open(SUMMARY))
    print("full ledger, read from artifacts/summary.json (not this run):")
    print(f"  {s['rows']['total']:,} transactions   "
          f"{s['campaigns']['total']} campaigns   "
          f"{s['banks']['total']:,} banks")


if __name__ == "__main__":
    main()
