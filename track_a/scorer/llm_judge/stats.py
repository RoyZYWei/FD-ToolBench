"""Judge-vs-human agreement under stratified sampling, per evaluated model.

Every human-labelled row carries (model, stratum, judge, human) with judge/human in {0, 1}. Rows were drawn from
strata (e.g. judge accepted / judge rejected) whose population sizes are known, so each row is weighted by
N_stratum / n_stratum. That gives population-level estimates of:

  accuracy  P(judge == human)
  kappa     Cohen's kappa on the weighted confusion matrix
  bias      P(judge = 1) - P(human = 1): positive means the judge is more lenient than humans for that model
  gap       bias[model A] - bias[model B]: the fairness number. A judge that favours one model's outputs (for
            instance GPT-4o favouring GPT-Live phrasing) shows up as a non-zero gap.

Confidence intervals come from a stratified bootstrap (resampling rows within each model x stratum cell).
"""
from __future__ import annotations

import random
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Tuple

Row = Tuple[str, str, int, int]  # (model, stratum, judge, human)


def _weights(rows: List[Row], pop: Dict[Tuple[str, str], int]) -> List[float]:
    n = defaultdict(int)
    for m, s, _, _ in rows:
        n[(m, s)] += 1
    return [pop.get((m, s), n[(m, s)]) / n[(m, s)] for m, s, _, _ in rows]


def _confusion(rows: List[Row], w: List[float]) -> Dict[Tuple[int, int], float]:
    c: Dict[Tuple[int, int], float] = defaultdict(float)
    for (_, _, j, h), wi in zip(rows, w):
        c[(j, h)] += wi
    return c


def _metrics(rows: List[Row], pop: Dict[Tuple[str, str], int]) -> Dict[str, Optional[float]]:
    if not rows:
        return {"n": 0, "accuracy": None, "kappa": None, "bias": None, "judge_rate": None, "human_rate": None}
    w = _weights(rows, pop)
    c = _confusion(rows, w)
    tot = sum(c.values())
    po = (c[(1, 1)] + c[(0, 0)]) / tot
    pj = (c[(1, 1)] + c[(1, 0)]) / tot
    ph = (c[(1, 1)] + c[(0, 1)]) / tot
    pe = pj * ph + (1 - pj) * (1 - ph)
    kappa = None if pe >= 1 else (po - pe) / (1 - pe)
    fa = c[(1, 0)] / (c[(1, 0)] + c[(0, 0)]) if (c[(1, 0)] + c[(0, 0)]) else None  # judge yes | human no
    fr = c[(0, 1)] / (c[(0, 1)] + c[(1, 1)]) if (c[(0, 1)] + c[(1, 1)]) else None  # judge no  | human yes
    return {"n": len(rows), "accuracy": po, "kappa": kappa, "bias": pj - ph, "judge_rate": pj, "human_rate": ph,
            "false_accept_rate": fa, "false_reject_rate": fr}


def _ci(samples: List[float]) -> Tuple[Optional[float], Optional[float]]:
    if not samples:
        return None, None
    s = sorted(samples)
    return s[int(0.025 * (len(s) - 1))], s[int(0.975 * (len(s) - 1))]


def agreement_report(
    rows: Iterable[Row],
    pop: Dict[Tuple[str, str], int],
    boot: int = 2000,
    seed: int = 1,
    max_abs_gap: float = 0.03,
    min_kappa: float = 0.80,
) -> Dict[str, object]:
    rows = list(rows)
    models = sorted({r[0] for r in rows})
    out: Dict[str, object] = {"overall": _metrics(rows, pop), "per_model": {}}
    for m in models:
        out["per_model"][m] = _metrics([r for r in rows if r[0] == m], pop)  # type: ignore[index]

    cells: Dict[Tuple[str, str], List[Row]] = defaultdict(list)
    for r in rows:
        cells[(r[0], r[1])].append(r)
    rng = random.Random(seed)
    boot_bias: Dict[str, List[float]] = defaultdict(list)
    boot_gap: List[float] = []
    boot_kappa: List[float] = []
    for _ in range(boot):
        res = [x for cell in cells.values() for x in (rng.choice(cell) for _ in cell)]
        k = _metrics(res, pop)["kappa"]
        if k is not None:
            boot_kappa.append(k)
        bias = {m: _metrics([r for r in res if r[0] == m], pop)["bias"] for m in models}
        for m, b in bias.items():
            if b is not None:
                boot_bias[m].append(b)
        if len(models) == 2 and None not in bias.values():
            boot_gap.append(bias[models[0]] - bias[models[1]])  # type: ignore[operator]

    out["overall"]["kappa_ci95"] = _ci(boot_kappa)  # type: ignore[index]
    for m in models:
        out["per_model"][m]["bias_ci95"] = _ci(boot_bias[m])  # type: ignore[index]
    if len(models) == 2:
        pm = out["per_model"]  # type: ignore[assignment]
        gap = pm[models[0]]["bias"] - pm[models[1]]["bias"]  # type: ignore[index,operator]
        lo, hi = _ci(boot_gap)
        out["fairness_gap"] = {"definition": f"bias[{models[0]}] - bias[{models[1]}]", "value": gap, "ci95": (lo, hi)}
        kappa = out["overall"]["kappa"]  # type: ignore[index]
        checks = {
            f"kappa >= {min_kappa}": kappa is not None and kappa >= min_kappa,
            f"|gap| <= {max_abs_gap}": abs(gap) <= max_abs_gap,
            "gap CI contains 0": lo is not None and lo <= 0 <= hi,
        }
        out["gate"] = {"checks": checks, "passed": all(checks.values()),
                       "note": "CI wider than 0.20 means the sample is too small to show fairness; label more rows."
                       if lo is not None and hi - lo > 0.20 else ""}
    return out
