"""D2d2 - HARD STOP on the featurisation path, and a REPORT if it fires.
D1d2 with the targets changed. Same reasons: the fallback is
bit-identical, its full-data cost is unquantified (see D1d2, revised
2026-11-30), and a firing is a finding about fragmentation rather
than a scheduling event.

Was a pasted notebook cell until 2026-11-30. The notebook now runs it
with one ``subprocess.run([...], check=True)`` line, so a failure stops
the session instead of printing a traceback and carrying on; see
``run_on_kaggle.md`` section 5p. The body below is the cell's own,
unchanged apart from the paths.
"""

from paths import OUT

from fraudcamp import features
from fraudcamp.federation import isolated
from fraudcamp.models import xgb_baseline

dest = OUT / "models" / "isolated"
VOCABS = ("payment_currencies", "receiving_currencies", "payment_formats")
reports = {}

for target in (0.5, 0.25):
    for seed in (0, 1, 2):
        name = "t%03d_s%d" % (round(target * 100), seed)
        specs = {
            i: xgb_baseline.TrainedBaseline.load(
                dest / isolated.cell_name(target, seed, i)).spec
            for i in range(8)
        }
        agree = features.vocabularies_agree(list(specs.values()))
        sizes = sorted({tuple(len(getattr(s, v)) for v in VOCABS)
                        for s in specs.values()})
        print(f"  {name}: vocabularies_agree={agree}  "
              f"(payment, receiving, formats) sizes {sizes}")
        if agree:
            continue

        lines = []
        for vocab in VOCABS:
            per = {i: set(getattr(s, vocab)) for i, s in specs.items()}
            union = set().union(*per.values())
            common = set.intersection(*per.values())
            if union == common:
                lines.append(f"    {vocab}: AGREES ({len(union)} values)")
                continue
            lines.append(
                f"    {vocab}: {len(union)} values across the panel, "
                f"{len(common)} in every view. "
                f"CONTESTED: {sorted(union - common)}"
            )
            for i in sorted(per):
                others = set().union(*(per[j] for j in per if j != i))
                missing = sorted(union - per[i])
                unique = sorted(per[i] - others)
                if not missing and not unique:
                    continue
                lines.append(
                    f"      institution {i}: holds {len(per[i])} of "
                    f"{len(union)}"
                    + (f"; MISSING {missing}" if missing else "")
                    + (f"; SOLE HOLDER of {unique}" if unique else "")
                )
        reports[name] = "\n".join(lines)
        print("\n".join(lines))

if reports:
    detail = "\n".join(f"  {name}:\n{body}" for name, body in reports.items())
    names = ", ".join(sorted(reports))
    raise AssertionError(f"""STOP - the featurisation fast path is NOT available.

{len(reports)} of the 6 cells this session must evaluate fall back: {names}.

WHAT DISAGREED (this is the finding, not the delay):
{detail}

An institution missing a currency or payment format means its view never
contains a transaction carrying that value. On the 1% sample every view at
every target held all 15 payment currencies, all 15 receiving currencies
and all 7 payment formats, so a disagreement here is a full-data property
the sample could not show, and it belongs in the record before anything is
re-run.

NOTE for D2 specifically: D1 passed this check on its six cells, so a
firing here means the disagreement is confined to targets 0.50 or 0.25 -
which is itself the finding, since lower targets spread a campaign's edges
across more institutions.

COST AT FULL SCALE: UNQUANTIFIED, and deliberately no longer quoted. The
1% sample measured the fallback at 1.49-1.64x a cell on 2026-11-28. D1 then
measured the FAST path on full data at 1.302-1.528x isolated - inside that
same range - so the sample's ratios do not transfer and neither does the
gap between its two paths. The numbers would still be bit-identical; only
the clock changes, by an amount nothing at this scale has measured.
THE ONLY INDICATION AVAILABLE, stated as one: the sample's own fast ->
fallback multiplier is ~1.45x, and applied to D1's measured 6.39 h that
puts six fallback cells near 9.3 h, ~2.2 h inside the 12 h limit rather
than the ~4.5 h recorded on 2026-11-29. That multiplier is the same kind
of cross-scale borrow that has just failed once, so it is an indication
and not a budget.
Decide deliberately: record the fragmentation above, then either re-run
accepting an unmeasured slowdown or split for margin.""")
print("\nfast path available in all six cells: the re-derived estimate holds")
