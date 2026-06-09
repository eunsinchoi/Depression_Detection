# -*- coding: utf-8 -*-
"""seed 앙상블 평가: 같은 fold의 여러 seed patient 확률을 평균 → dev에서 임계값 튜닝 → test 평가.

사용:
  python proposed/ensemble_eval.py --results_dir proposed/results_goal_ens --threshold_metric any
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re

import numpy as np

from proposed.metrics_full import full_classification_metrics


def _objective(met: dict, obj: str) -> float:
    keys = {"acc": "test_accuracy", "f1": "test_f1_depressed", "macro_f1": "test_f1_macro", "ua": "test_UA"}
    if obj == "any":
        return max(met["test_accuracy"], met["test_f1_depressed"])
    return float(met[keys.get(obj, "test_accuracy")])


def _tune_threshold(y: np.ndarray, p: np.ndarray, obj: str) -> float:
    best_thr, best = 0.5, -1.0
    for thr in np.linspace(0.05, 0.95, 37):
        s = _objective(full_classification_metrics(y, p, float(thr)), obj)
        if s > best:
            best, best_thr = s, float(thr)
    return best_thr


def _avg_by_pid(npz_list: list[dict], split: str) -> tuple[np.ndarray, np.ndarray]:
    """seed별 (pid,y,p) → pid 정렬 후 확률 평균. 반환 (y, p_mean)."""
    acc: dict[int, list[float]] = {}
    ymap: dict[int, int] = {}
    for d in npz_list:
        pid = d[f"{split}_pid"]; y = d[f"{split}_y"]; p = d[f"{split}_p"]
        for i in range(len(pid)):
            k = int(pid[i])
            acc.setdefault(k, []).append(float(p[i]))
            ymap[k] = int(y[i])
    pids = sorted(acc.keys())
    return (
        np.array([ymap[k] for k in pids], dtype=np.int64),
        np.array([float(np.mean(acc[k])) for k in pids], dtype=np.float64),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", required=True)
    ap.add_argument("--threshold_metric", default="any")
    ap.add_argument("--n_folds", type=int, default=10)
    args = ap.parse_args()

    accs, aucs, f1s, uas = [], [], [], []
    per_fold = []
    for f in range(args.n_folds):
        files = sorted(glob.glob(os.path.join(args.results_dir, f"fold_{f}_seed*_probs.npz")))
        if not files:
            continue
        data = [dict(np.load(p)) for p in files]
        seeds = [re.search(r"seed(\d+)", os.path.basename(p)).group(1) for p in files]
        yd, pd = _avg_by_pid(data, "dev")
        yt, pt = _avg_by_pid(data, "test")
        thr = _tune_threshold(yd, pd, args.threshold_metric)
        met = full_classification_metrics(yt, pt, thr)
        accs.append(met["test_accuracy"]); aucs.append(met.get("test_auroc", np.nan))
        f1s.append(met["test_f1_depressed"]); uas.append(met["test_UA"])
        goal = max(met["test_accuracy"], met["test_f1_depressed"]) >= 0.8
        per_fold.append({
            "fold": f, "n_seeds": len(files), "seeds": seeds, "thr": thr,
            "acc": met["test_accuracy"], "auroc": met.get("test_auroc"),
            "f1dep": met["test_f1_depressed"], "ua": met["test_UA"], "goal_pass": goal,
        })
        print(f"fold {f}: seeds={len(files)} acc={met['test_accuracy']:.3f} "
              f"auroc={met.get('test_auroc', float('nan')):.3f} f1dep={met['test_f1_depressed']:.3f} "
              f"thr={thr:.2f} goal={'Y' if goal else 'N'}")

    if accs:
        summary = {
            "mean_acc": float(np.mean(accs)), "mean_auroc": float(np.nanmean(aucs)),
            "mean_f1dep": float(np.mean(f1s)), "mean_ua": float(np.mean(uas)),
            "n_folds": len(accs), "folds_goal_pass": int(sum(p["goal_pass"] for p in per_fold)),
        }
        print("\n== ENSEMBLE MEAN ==")
        print(json.dumps(summary, indent=2))
        out = os.path.join(args.results_dir, "ensemble_summary.json")
        json.dump({"summary": summary, "per_fold": per_fold}, open(out, "w"), indent=2)
        print("saved", out)


if __name__ == "__main__":
    main()
