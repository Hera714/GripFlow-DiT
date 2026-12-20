"""Score model states and RGB observations independently, resampling whole sources."""
from collections import Counter

import numpy as np

from .data import EVENTS, OBJECTS, require

# (name, reference, intervention, object channel, half of the sequence)
PAIRS = (
    ("plus", 0, 1, 0, 1),
    ("minus", 0, 2, 0, 1),
    ("opposite", 1, 2, 0, 1),
    ("first_late", 0, 3, 0, 1),
    ("second_late", 0, 4, 0, 1),
    ("box_late", 0, 3, 1, 0),
)


def norm(x):
    return np.linalg.norm(x, axis=-1)


def classify(pred, own, other):
    """Compare one prediction with both real tracks in the same visible frames."""
    distance = norm(own - other)
    common = np.isfinite(distance)
    separated = common & (distance >= 5)
    eligible = bool((separated[:-1] & separated[1:]).any())
    group = "eligible" if eligible else ("below" if common.sum() >= .75 * len(common) else "missing")
    valid = common & np.isfinite(pred).all(-1)
    failed = eligible and valid.sum() < max(2, .75 * common.sum())
    a = float(norm(pred - own)[valid].mean()) if valid.any() else None
    b = float(norm(pred - other)[valid].mean()) if valid.any() else None
    score = None
    if eligible:
        score = 0 if failed else (.5 if abs(a - b) <= 1e-8 else int(a < b))
    return dict(group=group, common=int(common.sum()), separated=int(separated.sum()),
                matched=int(valid.sum()), matched_separated=int((valid & separated).sum()),
                failed=int(failed), own=a, other=b, score=score)


def first(binary):
    indices = np.flatnonzero(binary)
    return int(indices[0]) + 1 if len(indices) else None


def score_source(parent, seed, q, tracks, ref, tables):
    """Index zero refers to physical frame 1 in every array passed here."""
    flags = ref["flags"]
    scores = q[..., 25:].reshape(6, 192, 6, 2).transpose(0, 1, 3, 2)
    visible = np.where(ref["visible"][..., None], ref["tracked"], np.nan)
    source = dict(parent=parent, seed=seed)
    for name, a, b, obj, half in PAIRS:
        window = slice(96 * half, 96 * (half + 1))
        gt = flags[[a, b], window, obj, 2].any(axis=1).astype(int).tolist()
        peak = scores[[a, b], window, obj, 2].max(axis=1).tolist()
        pred = [int(x >= .5) for x in peak]
        change = int(gt[0] != gt[1])
        subset = "same" if not change else ("lost" if gt[0] else "gained")
        base = dict(**source, pair=name, first=a, other_branch=b, object=OBJECTS[obj],
                    gt0=gt[0], gt1=gt[1], different=change, subset=subset)
        # Sample physical frames 2..96 or 98..192 at 10 Hz.
        ticks = slice(window.start + 1, window.stop, 2)
        sides = []
        for own, alt in ((a, b), (b, a)):
            result = classify(tracks[own, ticks, obj], visible[own, ticks, obj], visible[alt, ticks, obj])
            sides.append(result)
            tables["directions"].append(dict(**base, branch=own, alternative=alt, **result))
        require(sides[0]["group"] == sides[1]["group"], "Direction denominators differ")
        eligible = sides[0]["group"] == "eligible"
        both = int(all(r["score"] == 1 for r in sides)) if eligible else None
        exact = int(gt == pred)
        tables["pairs"].append(dict(**base, p0=peak[0], p1=peak[1], pred0=pred[0], pred1=pred[1],
            exact=exact, false_change=int(not change and pred[0] != pred[1]),
            invariant=int(pred[0] == pred[1]), reversed=int(change and pred == gt[::-1]),
            group=sides[0]["group"], rgb_both=both, joint=exact * both if eligible else None))

    # Event occurrences and first timestamps, reported on the 20 Hz control grid.
    for j in range(6):
        for obj, label in enumerate(OBJECTS):
            for k, event in enumerate(EVENTS):
                true_step = first(flags[j, :, obj, k])
                pred_step = first(scores[j, :, obj, k] >= .5)
                delta = 50 * abs(true_step - pred_step) if true_step and pred_step else None
                tables["events"].append(dict(**source, branch=j, object=label, event=event,
                    gt=int(true_step is not None), pred=int(pred_step is not None),
                    gt_step=true_step, pred_step=pred_step, abs_ms=delta))

    hand = norm(q[..., :2].astype(float) - ref["hand"])
    world = q[..., 17:23].astype(float).reshape(6, 192, 2, 3)
    error = norm(world - ref["world"]) * 1000
    for j in range(6):
        tables["positions"].append(dict(**source, branch=j,
            hand_px=float(hand[j].mean()), hand_end_px=float(hand[j, -1]),
            can_mm=float(error[j, :, 0].mean()), can_end_mm=float(error[j, -1, 0]),
            box_mm=float(error[j, :, 1].mean()), box_end_mm=float(error[j, -1, 1])))


class Bootstrap:
    """Paired, source-level draws. A single draw matrix serves every statistic."""
    def __init__(self, N):
        draws = np.random.default_rng(17).integers(N, size=(10000, N))
        self.weights = np.zeros(draws.shape, np.float64)
        np.add.at(self.weights, (np.arange(len(draws))[:, None], draws), 1)

    def value(self, rows, key):
        N = self.weights.shape[1]
        totals, counts = np.zeros(N), np.zeros(N)
        for row in rows:
            if row[key] is not None:
                totals[row["parent"]] += row[key]
                counts[row["parent"]] += 1
        n = int(counts.sum())
        parents = int((counts > 0).sum())
        result = dict(n=n, parents=parents, points=float(totals.sum()),
                      mean=float(totals.sum() / n) if n else None, ci95=None, valid_draws=0)
        if n:
            den = self.weights @ counts
            valid = den > 0
            result["valid_draws"] = int(valid.sum())
            if parents > 1:
                means = (self.weights @ totals)[valid] / den[valid]
                result["ci95"] = np.quantile(means, [.025, .975]).tolist()
        return result


def pair_summary(boot, pairs, sides):
    groups = Counter(p["group"] for p in pairs)
    require(len(sides) == 2 * len(pairs), "Incomplete direction rows")
    require(sum(s["score"] is not None for s in sides) == 2 * groups["eligible"], "Invalid denominator")
    return dict(total=len(pairs), changed=sum(p["different"] for p in pairs),
        gained=sum(p["subset"] == "gained" for p in pairs),
        lost=sum(p["subset"] == "lost" for p in pairs),
        exact=boot.value(pairs, "exact"), false_change=boot.value(pairs, "false_change"),
        invariant=boot.value(pairs, "invariant"), reversed=boot.value(pairs, "reversed"),
        eligible=groups["eligible"], below=groups["below"], missing=groups["missing"],
        failed=sum(s["failed"] for s in sides), ties=sum(s["score"] == .5 for s in sides),
        accuracy=boot.value(sides, "score"), both=boot.value(pairs, "rgb_both"),
        joint=boot.value(pairs, "joint"))


def summarize(tables, N):
    boot = Bootstrap(N)
    groups = {"return": ("plus", "minus"), **{p[0]: (p[0],) for p in PAIRS}}
    pairs = {}
    for key, names in groups.items():
        pairs[key] = {}
        for subset in ("all", "changed", "same", "lost", "gained"):
            def select(rows):
                return [r for r in rows if r["pair"] in names and
                        (subset in ("all", r["subset"]) or (subset == "changed" and r["different"]))]
            pairs[key][subset] = pair_summary(boot, select(tables["pairs"]), select(tables["directions"]))
    events = {}
    for obj in OBJECTS:
        events[obj] = {}
        for e in EVENTS:
            rows = [r for r in tables["events"] if r["branch"] < 5 and r["object"] == obj and r["event"] == e]
            tp = sum(r["gt"] * r["pred"] for r in rows)
            fp = sum(r["pred"] for r in rows) - tp
            fn = sum(r["gt"] for r in rows) - tp
            events[obj][e] = dict(n=len(rows), tp=tp, fp=fp, fn=fn, tn=len(rows)-tp-fp-fn,
                                  onset_mae_ms=boot.value(rows, "abs_ms"))
    positions = {}
    for label, static in (("active", False), ("static", True)):
        selected = [r for r in tables["positions"] if (r["branch"] == 5) == static]
        positions[label] = {k: boot.value(selected, k) for k in
                            ("hand_px", "hand_end_px", "can_mm", "can_end_mm", "box_mm", "box_end_mm")}
    return dict(sources=N, branches=6*N, draws=10000, seed=17, pairs=pairs, events=events, positions=positions)
