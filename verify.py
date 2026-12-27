"""Recalculate article tables with the Python standard library."""
import csv
from pathlib import Path
from statistics import mean

DATA = Path(__file__).resolve().parent / "data"


def read(name):
    with (DATA / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def average(rows, field):
    return mean(float(row[field]) for row in rows)


def direct():
    records = read("decisions.csv")
    assert len(records) == 640
    print("Run | GUT at 10% and 50% | immediate switches (Continue first, Switch first)")
    for run in dict.fromkeys(row["run"] for row in records):
        rows = [row for row in records if row["run"] == run]
        pairs = {(r["case"], r["queue"], r["order"]) for r in rows}
        assert len(rows) == len(pairs) == 128
        assert all((case, q, str(1-int(order))) in pairs for case, q, order in pairs)
        gut = [average([r for r in rows if r["queue"] == q], "gut") for q in ("1","5")]
        switches = [sum(r["order"] == o and r["checks"] == "1" for r in rows)
                    for o in ("0","1")]
        print(run, [round(g, 2) for g in gut], switches)
        if run == "new_feedback":
            assert switches == [0, 57]
        if run in ("batched", "sequential"):
            assert [round(g,1) for g in gut] == ([88.2,74.0] if run == "batched" else [88.7,68.7])


def trained():
    rows = read("training.csv")
    assert len(rows) == 96
    print("Episodes | queue | rule | GUT | findings | hits | accuracy (%) | leads")
    for n in ("110","1100","11000"):
        for q in ("0.1","0.5"):
            values = []
            for rule in ("pooled","variable"):
                part = [r for r in rows if (r["episodes"],r["prevalence"],r["rule"]) == (n,q,rule)]
                assert len(part) == len({r["scenario"] for r in part}) == 8
                gut, total, hits, acc, leads = [average(part,k) for k in
                    ("gut","total","hits","combined_accuracy","leads")]
                print(n, q, rule, f"{gut:.1f} {total:.3f} {hits:.3f} {100*acc:.2f} {leads:.2f}")
                values.append((total,hits,acc))
            if n == "11000":
                (a,b,c),(x,y,z) = values
                changes = (round(100*(x/a-1),1),round(100*(y/b-1),1),round(100*(z-c),2))
                print("Change in findings (%), detections (%), accuracy (pp)", changes)
                assert changes == ((3.9,-8.3,-1.65) if q == "0.1" else (1.0,1.3,0.33))


if __name__ == "__main__":
    direct()
    trained()
