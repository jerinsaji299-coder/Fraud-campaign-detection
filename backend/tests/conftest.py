import importlib.util
import re
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

BACKEND = Path(__file__).resolve().parent.parent
SRC = BACKEND / "src"
for path in (SRC, BACKEND):  # fraudcamp lives in src/, the `app` package in backend/
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

CSV_COLUMNS = [
    "Timestamp",
    "From Bank",
    "Account",
    "To Bank",
    "Account.1",
    "Amount Received",
    "Receiving Currency",
    "Amount Paid",
    "Payment Currency",
    "Payment Format",
    "Is Laundering",
]

# (campaign_id, type line, timestamp, from bank, account, to bank, account.1, amount)
#
# campaign 0: CYCLE, starts Sept 1  -> train, fragmentable, eval_ok
# campaign 1: FAN-OUT, starts Sept 6 -> test, hub, eval_ok
# campaign 2: STACK, starts Sept 2   -> train, fragmentable, only 2 txns -> NOT eval_ok
# campaign 3: BIPARTITE, starts Sept 7 -> test, fragmentable, eval_ok,
#             shares account 1_A with campaign 0 (a train campaign)
CAMPAIGN_TXNS = [
    (0, "CYCLE:  Max 4 hops", "2022/09/01 00:10", 1, "A", 2, "B", 100.00),
    (0, "CYCLE:  Max 4 hops", "2022/09/01 02:00", 2, "B", 3, "C", 200.00),
    (0, "CYCLE:  Max 4 hops", "2022/09/01 05:00", 3, "C", 4, "D", 300.00),
    (0, "CYCLE:  Max 4 hops", "2022/09/02 05:00", 4, "D", 1, "A", 400.00),
    (1, "FAN-OUT:  Max 3-degree Fan-Out", "2022/09/06 01:00", 5, "H", 6, "L1", 500.00),
    (1, "FAN-OUT:  Max 3-degree Fan-Out", "2022/09/06 03:00", 5, "H", 7, "L2", 600.00),
    (1, "FAN-OUT:  Max 3-degree Fan-Out", "2022/09/06 09:00", 5, "H", 8, "L3", 700.00),
    (2, "STACK", "2022/09/02 01:00", 9, "X", 10, "Y", 800.00),
    (2, "STACK", "2022/09/02 02:00", 10, "Y", 11, "Z", 900.00),
    (3, "BIPARTITE", "2022/09/07 01:00", 1, "A", 12, "P", 1000.00),
    (3, "BIPARTITE", "2022/09/07 02:00", 1, "A", 13, "Q", 1100.00),
    (3, "BIPARTITE", "2022/09/07 03:00", 14, "R", 12, "P", 1200.00),
]

# (timestamp, from bank, account, to bank, account.1, amount, is_laundering)
# includes an unassigned laundering row (label 1, in no campaign), and a
# post-cutoff row whose bank (99) appears nowhere before the cutoff.
NON_CAMPAIGN_TXNS = [
    ("2022/09/01 00:00", 1, "N1", 2, "N2", 10.0, 0),
    ("2022/09/03 12:00", 2, "N2", 3, "N3", 20.0, 0),
    ("2022/09/05 12:00", 3, "N3", 4, "N4", 30.0, 0),
    ("2022/09/06 12:00", 4, "N4", 5, "N5", 40.0, 0),
    ("2022/09/09 12:00", 5, "N5", 6, "N6", 50.0, 1),
    ("2022/09/12 12:00", 99, "N99", 1, "N1", 60.0, 0),
]

N_CAMPAIGNS = 4
N_PATTERN_TXNS = len(CAMPAIGN_TXNS)
N_TOTAL_ROWS = len(CAMPAIGN_TXNS) + len(NON_CAMPAIGN_TXNS)


def _csv_row(ts, from_bank, acct, to_bank, acct1, amount, is_laundering):
    return [ts, from_bank, acct, to_bank, acct1, amount, "US Dollar", amount, "US Dollar", "ACH", is_laundering]


def _pattern_line(ts, from_bank, acct, to_bank, acct1, amount):
    # banks are written with leading zeros, as the real pattern file does
    return (
        f"{ts},{from_bank:05d},{acct},{to_bank:05d},{acct1},"
        f"{amount:.2f},US Dollar,{amount:.2f},US Dollar,ACH,1"
    )


def write_mini_dataset(tmp_path):
    """Write the tiny dataset into `tmp_path` and return its config path.

    Separate from the fixture so suites that need a session-scoped copy
    (test_determinism, which spawns subprocesses) can reuse it.
    """
    rows = [_csv_row(ts, fb, a, tb, a1, amt, 1) for _, _, ts, fb, a, tb, a1, amt in CAMPAIGN_TXNS]
    rows += [_csv_row(*t) for t in NON_CAMPAIGN_TXNS]

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    trans_csv = data_dir / "HI-Small_Trans.csv"
    pd.DataFrame(rows, columns=CSV_COLUMNS).to_csv(trans_csv, index=False)

    lines = []
    for cid in range(N_CAMPAIGNS):
        txns = [t for t in CAMPAIGN_TXNS if t[0] == cid]
        type_line = txns[0][1]
        base_type = type_line.split(":")[0].strip()
        lines.append(f"BEGIN LAUNDERING ATTEMPT - {type_line}")
        lines += [_pattern_line(ts, fb, a, tb, a1, amt) for _, _, ts, fb, a, tb, a1, amt in txns]
        lines.append(f"END LAUNDERING ATTEMPT - {base_type}")
        lines.append("")
    patterns_txt = data_dir / "HI-Small_Patterns.txt"
    patterns_txt.write_text("\n".join(lines))

    configs_dir = tmp_path / "configs"
    configs_dir.mkdir()
    config_path = configs_dir / "test.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "data": {
                    "trans_csv": str(trans_csv),
                    "patterns_txt": str(patterns_txt),
                },
                "artifacts_dir": str(tmp_path / "artifacts"),
            }
        )
    )
    return config_path


@pytest.fixture
def mini_dataset(tmp_path):
    """A tiny but complete dataset: HI-Small-shaped CSV + pattern files and a
    config YAML pointing at them. Returns the config path."""
    return write_mini_dataset(tmp_path)


# ---------------------------------------------------------------------------
# A missing DECLARED dependency fails the run. It does not skip it.
# ---------------------------------------------------------------------------
#
# Added 2026-11-18, after a `.venv` on the development machine was found
# missing xgboost, torch and torch_geometric. The suite reported
# "445 passed, 26 skipped" and exit 0 - which reads like the run before it,
# except that the whole federation suite and the whole GNN suite had not
# executed. Those suites are the guard on most of the frozen definitions in
# this project, so a run that silently omits them is worse than a run that
# fails: a failure gets fixed, and a green tick gets quoted.
#
# `pytest.importorskip` at the top of a module is the right tool for a
# dependency that genuinely may not be there. It is the wrong tool for one
# this project declares in `requirements.txt`, which is a statement that the
# environment is supposed to have it.
#
# The escape hatch is explicit and loud: `--allow-missing-deps` turns the
# failure back into the old skipping behaviour and prints a banner saying so.
# A count taken under that flag must never be recorded as a suite result.

_MISSING_KEY = pytest.StashKey[list]()
_ALLOWED_KEY = pytest.StashKey[bool]()

REQUIREMENTS = BACKEND / "requirements.txt"

# distribution name in requirements.txt -> module name to import, where the
# two differ
_IMPORT_NAMES = {"pyyaml": "yaml"}

# Declared but not importable as a module under its own name, or only used by
# a tool rather than by the tests.
_NOT_IMPORTED = {"uvicorn"}


def _declared_requirements():
    """The top-level distributions `requirements.txt` asks for."""
    if not REQUIREMENTS.is_file():
        return []
    names = []
    for line in REQUIREMENTS.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        name = re.split(r"[<>=!~\[;]", line, maxsplit=1)[0].strip()
        if name and name.lower() not in _NOT_IMPORTED:
            names.append(name)
    return names


def _missing_requirements():
    missing = []
    for name in _declared_requirements():
        module = _IMPORT_NAMES.get(name.lower(), name.replace("-", "_"))
        try:
            found = importlib.util.find_spec(module) is not None
        except (ImportError, ValueError):
            found = False
        if not found:
            missing.append((name, module))
    return missing


def pytest_addoption(parser):
    parser.addoption(
        "--allow-missing-deps", action="store_true", default=False,
        help=(
            "run anyway when a dependency declared in requirements.txt is "
            "missing, letting the suites that need it skip. A test count "
            "taken with this flag is NOT a suite result and must not be "
            "recorded as one."
        ),
    )


def pytest_configure(config):
    missing = _missing_requirements()
    config.stash[_MISSING_KEY] = missing
    if not missing:
        return
    listed = "\n".join(f"  - {name} (import {module})" for name, module in missing)
    if config.getoption("--allow-missing-deps"):
        config.stash[_ALLOWED_KEY] = True
        return
    raise pytest.UsageError(
        "\n"
        f"{len(missing)} dependency/dependencies declared in "
        "requirements.txt are not installed:\n"
        f"{listed}\n\n"
        "The suites that need them would SKIP, not fail, and the run would "
        "exit 0 with a plausible-looking count - which is how a missing "
        "xgboost once hid the entire federation suite. These tests are the "
        "guard on the frozen research definitions, so an incomplete run is "
        "not reported as a run.\n\n"
        "Fix it:    python -m pip install -r requirements.txt\n"
        "Override:  pytest --allow-missing-deps   (the count is then not a "
        "result)"
    )


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    """Make the skip count self-describing.

    "25 skipped" and "64 skipped" look like the same kind of result. They are
    not, and the difference is invisible unless the reasons are printed, so
    they are printed - every run, one line per reason.
    """
    skipped = terminalreporter.stats.get("skipped", [])
    reasons = {}
    for report in skipped:
        reason = ""
        if isinstance(getattr(report, "longrepr", None), tuple):
            reason = report.longrepr[2]
        reason = str(reason).replace("Skipped: ", "").strip() or "no reason given"
        reasons[reason] = reasons.get(reason, 0) + 1
    if reasons:
        terminalreporter.write_sep("-", "skips, by reason")
        for reason, count in sorted(reasons.items(), key=lambda kv: -kv[1]):
            terminalreporter.write_line(f"  {count:4d}  {reason}")
        terminalreporter.write_line(
            "  The full-data skips are expected everywhere but Kaggle. Any "
            "OTHER reason here is worth reading before the count is quoted."
        )
    if config.stash.get(_ALLOWED_KEY, False):
        missing = config.stash.get(_MISSING_KEY, [])
        terminalreporter.write_sep("!", "INCOMPLETE RUN")
        terminalreporter.write_line(
            f"  --allow-missing-deps was passed and {len(missing)} declared "
            "dependency/dependencies are absent: "
            + ", ".join(name for name, _ in missing)
        )
        terminalreporter.write_line(
            "  Whole suites did not execute. This count is NOT a suite result."
        )
