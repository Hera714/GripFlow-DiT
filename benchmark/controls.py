"""Compare the same return pairs, including an offline swap, on one split."""
import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
from score.data import manifest, require
from score.details import write_csv, write_json
from score.metrics import Bootstrap

HERE = Path(__file__).resolve().parent


def load(folder, name):
    with (folder/(name+".csv")).open(encoding="utf-8-sig", newline="") as f:
        return [row for row in csv.DictReader(f) if row["pair"] in ("plus", "minus")]


def measure(folder, mode, samples):
    pairs = load(folder, "pairs")
    dirs = load(folder, "directions")
    require(len(pairs) == len(samples)*2 and len(dirs) == 2*len(pairs), "Incomplete reports")
    swap = mode == "swapped"
    results = []
    for i, r in enumerate(pairs):
        require(int(r["seed"]) == samples[i//2]["seed"] and int(r["parent"]) == i//2
                and r["pair"] == ("plus","minus")[i%2], "Mismatched seed or pair")
        sides = dirs[2*i:2*i+2]
        require([s["branch"] for s in sides] == [r["first"],r["other_branch"]], "Wrong branch order")
        require(all(s["group"] == r["group"] and s["seed"] == r["seed"] and s["pair"] == r["pair"]
                    for s in sides), "Directions do not belong to the pair")
        gt = [int(r[k]) for k in ("gt0","gt1")]
        pred = [int(r[k]) for k in ("pred0","pred1")]
        if swap:
            sides = sides[::-1]
            pred.reverse()
        eligible = r["group"] == "eligible"
        exact = int(gt == pred)
        changed = gt[0] != gt[1]
        different = pred[0] != pred[1]
        rgb = []
        for s in sides:
            val = float(s["score"]) if eligible else None
            if eligible and swap and not int(s["failed"]):
                val = 1.0 - val
            rgb.append(val)
        both = int(min(rgb) == 1) if eligible else None
        results.append(dict(parent=i//2, seed=int(r["seed"]), model=mode, pair=r["pair"], group=r["group"],
            gt0=gt[0], gt1=gt[1], pred0=pred[0], pred1=pred[1], all=exact, changed=exact if changed else None,
            false_change=int(different) if not changed else None, score0=rgb[0], score1=rgb[1], both=both,
            joint=both*exact if changed and eligible else None, failed=sum(int(s["failed"]) for s in sides)))
    return results


def scores(boot, rows, baseline=None):
    metrics = {}
    for key in ("changed","false_change","all","rgb","both","joint"):
        values = []
        for i, r in enumerate(rows):
            for k in (("score0","score1") if key=="rgb" else (key,)):
                value = r[k]
                if baseline is not None:
                    b = baseline[i]
                    require(all(r[f] == b[f] for f in ("parent","seed","pair","group","gt0","gt1"))
                            and (value is None) == (b[k] is None), "Incompatible pairs for resampling")
                    if value is not None:
                        value -= b[k]
                values.append(dict(parent=r["parent"], value=value))
        metrics[key] = boot.value(values, "value")
    if baseline is None:
        metrics["failed"] = sum(r["failed"] for r in rows)
        metrics["below"] = sum(r["group"] == "below" for r in rows)
        metrics["missing"] = sum(r["group"] == "missing" for r in rows)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("test","fresh"), required=True)
    parser.add_argument("--matched", type=Path, required=True)
    parser.add_argument("--shuffle", type=Path, required=True)
    parser.add_argument("--none", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    samples = manifest(HERE/args.split)["samples"]
    boot = Bootstrap(len(samples))
    rows, report, delta = [], {}, {}
    reference = measure(args.matched, "matched", samples)
    for mode in ("matched","swapped","shuffle","none"):
        data = measure(args.matched if mode == "swapped" else getattr(args, mode), mode, samples)
        report[mode] = scores(boot, data)
        if mode != "matched":
            delta[mode] = scores(boot, data, reference)
        rows.extend(data)
        print(mode, "RGB", report[mode]["rgb"], "joint", report[mode]["joint"])
    args.out.mkdir(exist_ok=False, parents=True)
    write_csv(args.out/"controls.csv", rows)
    write_json(args.out/"controls.json", dict(split=args.split, metrics=report, delta_vs_matched=delta,
                                              draws=10000, seed=17, cluster="parent"))


if __name__ == "__main__":
    main()
