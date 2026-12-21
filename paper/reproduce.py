"""Run from the checkout with python -m paper.reproduce [--plots]."""

import argparse
import json
from pathlib import Path

from maskmean.io import digest, write

from .analysis import checks
from .intervals import comparison_intervals, rebuild
from .secondary import secondary
from .tables import ROOT, column_names, distance, tables


def verify_files():
    for line in (ROOT / "paper/SHA256SUMS").read_text().splitlines():
        value, name = line.split("  ", 1)
        if digest(ROOT / name) != value:
            raise ValueError(f"Changed archived data file: {name}")


def compare(tabs):
    ref = json.loads((ROOT / "tests/paper.json").read_text())
    if len(tabs) != len(ref):
        raise ValueError("Missing paper tables")
    records = []
    for n, tab in enumerate(tabs, 1):
        for i, ((name, origin, values), expected) in enumerate(
            zip(tab, ref[str(n)], strict=True)
        ):
            columns = column_names(n, i)
            for j, (col, x, e) in enumerate(zip(columns, values, expected, strict=True)):
                precision = len(e.partition(".")[2])
                printed = f"{x:.{precision}f}"
                if printed != e:
                    raise ArithmeticError(f"Table {n}, {name}, {col}: {printed} != {e}")
                source = origin
                if n == 2:
                    source = origin.split("/")[j // 2]
                if n == 5 and name == "rba/ugains":
                    source = "ugains_separate_runs.csv" if j >= 2 else "dataset scores"
                records.append(
                    dict(table=n, row=name, metric=col, value=x, printed=printed, source=source)
                )
    return records


def run(out, plots=False):
    verify_files()
    bands = list(distance())
    primary_ci, sos_ci = rebuild()
    matched_ci, transfer_ci = comparison_intervals()
    tabs = tables(bands, sos_ci)
    diagnostics = checks(tabs)
    data = compare(tabs)
    out = Path(out)
    write(out / "cells.csv", data)
    write(out / "primary_intervals.csv", primary_ci)
    write(out / "sos_intervals.csv", sos_ci)
    write(out / "matched_intervals.csv", matched_ci)
    write(out / "transfer_intervals.csv", transfer_ci)
    diagnostics["rebuilt_intervals"] = (
        len(primary_ci) * 2 + len(sos_ci) + len(matched_ci) + len(transfer_ci)
    )
    write(out / "sos_distance.csv", bands)
    for n, tab in enumerate(tabs, 1):
        wide = []
        for name, _, _ in tab:
            chosen = [r for r in data if r["table"] == n and r["row"] == name]
            wide.append(dict(row=name, **{r["metric"]: r["printed"] for r in chosen}))
        keys = dict.fromkeys(k for row in wide for k in row)
        write(out / f"table{n}.csv", [{k: r.get(k, "") for k in keys} for r in wide])
    archived = sum(not x["source"].startswith(("reported", "published")) for x in data)
    diagnostics.update(
        cells=len(data), from_archive=archived, reference_only=len(data) - archived
    )
    (out / "diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2) + "\n", encoding="utf8"
    )
    secondary(out)
    if plots:
        from .figures import plot

        plot(out)
    print(f"7 tables matched at printed precision ({len(data)} numeric cells).")
    print(f"{archived} from archived results, {len(data)-archived} reported or published only.")
    print(
        f"AP rose in {diagnostics['AP_increases']}/16 comparisons. "
        f"FPR95 fell in {diagnostics['FPR95_decreases']}/16. "
        f"All {diagnostics['bootstrap_agreement']} CI checks agree on zero inclusion."
    )
    print(f"Recomputed {diagnostics['rebuilt_intervals']} intervals from metric draws.")
    print(f"Output: {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/paper"))
    parser.add_argument("--plots", action="store_true")
    args = parser.parse_args()
    run(args.out, args.plots)
