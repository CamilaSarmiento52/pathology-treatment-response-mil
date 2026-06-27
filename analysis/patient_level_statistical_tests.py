import json
import sys
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.yaml_dataclass import load_dataclass_yaml

import numpy as np
import pandas as pd
import matplotlib
from scipy import stats as scipy_stats
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import CalibrationDisplay, calibration_curve
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


# ================================================================================================
# Configuration
# ================================================================================================


@dataclass
class Config:
    predictions_csv: str = ""
    metrics_json: Optional[str] = None
    output_dir: Optional[str] = None
    n_bootstrap: int = 2000
    bootstrap_seed: Optional[int] = 42
    n_permutations: int = 1000
    compare_with: Optional[str] = None


# Metrics we report (five core + specificity for bootstrap CIs)
METRIC_KEYS = ["accuracy", "f1", "precision", "recall", "specificity", "auc"]


def _round_or_none(val: float) -> Optional[float]:
    """Round value for JSON; return None if NaN."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    return round(float(val), 6)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    zero_division: float = 0,
) -> Dict[str, float]:
    """Compute accuracy, f1, precision, recall, specificity; AUC if y_prob provided and both classes present."""
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=zero_division)),
        "precision": float(precision_score(y_true, y_pred, zero_division=zero_division)),
        "recall": float(recall_score(y_true, y_pred, zero_division=zero_division)),
    }
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp = int(cm[0, 0]), int(cm[0, 1])
    specificity = tn / (tn + fp) if (tn + fp) > 0 else zero_division
    metrics["specificity"] = float(specificity)
    if y_prob is not None and len(np.unique(y_true)) >= 2:
        try:
            metrics["auc"] = float(roc_auc_score(y_true, y_prob))
        except Exception:
            metrics["auc"] = None
    else:
        metrics["auc"] = None
    return metrics


def bootstrap_test_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    observed_metrics: Dict[str, float],
    n_bootstrap: int = 2000,
    random_state: Optional[int] = None,
) -> Dict[str, Dict[str, Optional[float]]]:
    """
    Bootstrap 95% CIs for patient-level test metrics.
    """
    rng = np.random.default_rng(random_state)
    n = len(y_true)
    boot_metrics: Dict[str, List[float]] = {k: [] for k in METRIC_KEYS}
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = (y_prob[idx] >= threshold).astype(int)
        yprob = y_prob[idx]
        m = compute_metrics(yt, yp, yprob)
        for k in boot_metrics:
            v = m.get(k)
            if v is not None and not (isinstance(v, float) and np.isnan(v)):
                boot_metrics[k].append(v)
    result = {}
    for k in boot_metrics:
        point = observed_metrics.get(k)
        vals = boot_metrics[k]
        if not vals:
            result[k] = {"point": _round_or_none(point), "ci_low": None, "ci_high": None}
            continue
        arr = np.array(vals)
        result[k] = {
            "point": _round_or_none(point) if point is not None else None,
            "ci_low": round(float(np.percentile(arr, 2.5)), 6),
            "ci_high": round(float(np.percentile(arr, 97.5)), 6),
        }
    return result


def permutation_test_auc(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    observed_auc: Optional[float],
    n_permutations: int = 1000,
    random_state: Optional[int] = 42,
) -> Dict[str, Optional[float]]:
    """
    Permutation test: is model AUC better than chance?
    """
    if observed_auc is None or len(np.unique(y_true)) < 2:
        return {"observed_auc": observed_auc, "p_value": None, "n_permutations": n_permutations}
    rng = np.random.default_rng(random_state)
    permuted_aucs = []
    for _ in range(n_permutations):
        y_perm = rng.permutation(y_true)
        try:
            auc_perm = roc_auc_score(y_perm, y_prob)
            permuted_aucs.append(auc_perm)
        except Exception:
            pass
    if not permuted_aucs:
        return {"observed_auc": observed_auc, "p_value": None, "n_permutations": n_permutations}
    p_value = float(np.mean(np.array(permuted_aucs) >= observed_auc))
    return {
        "observed_auc": round(observed_auc, 6),
        "p_value": round(p_value, 6),
        "n_permutations": n_permutations,
    }


def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> Dict:
    """
    McNemar's test for paired nominal data (compare two classifiers on same patients).
    """
    correct_a = (pred_a == y_true).astype(int)
    correct_b = (pred_b == y_true).astype(int)
    b = int(np.sum((correct_a == 0) & (correct_b == 1)))
    c = int(np.sum((correct_a == 1) & (correct_b == 0)))
    n_discordant = b + c
    if n_discordant == 0:
        return {
            "chi2": 0.0,
            "p_value": 1.0,
            "n_discordant": 0,
            "b": 0,
            "c": 0,
        }
    if n_discordant < 25:
        p_value = 2 * min(
            scipy_stats.binom.cdf(min(b, c), n_discordant, 0.5),
            1 - scipy_stats.binom.cdf(min(b, c) - 1, n_discordant, 0.5),
        )
        p_value = min(1.0, p_value)
        chi2 = (b - c) ** 2 / n_discordant
    else:
        chi2 = (b - c) ** 2 / n_discordant
        p_value = float(scipy_stats.chi2.sf(chi2, df=1))
    return {
        "chi2": round(chi2, 6),
        "p_value": round(p_value, 6),
        "n_discordant": n_discordant,
        "b": b,
        "c": c,
    }


def delong_ci_auc(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    alpha: float = 0.95,
) -> Optional[Dict]:
    """
    DeLong 95% CI for a single model's AUC.
    Uses MLstatkit (calls Delong_test with same model twice to get CI); otherwise returns None.
    """
    if len(np.unique(y_true)) < 2:
        return None
    try:
        from MLstatkit import Delong_test as DelongTest

        result = DelongTest(
            y_true,
            y_prob,
            y_prob,  # same model twice → get DeLong CI for single AUC
            alpha=alpha,
            return_ci=True,
            return_auc=True,
            verbose=0,
        )
        # result: (z, p_value, ci_A, ci_B, auc_A, auc_B, info)
        z, p, ci_a, ci_b, auc_val, _, info = result
        # ci_a == ci_b when comparing model to itself
        ci_low, ci_high = ci_a
        return {
            "auc": round(float(auc_val), 6),
            "ci_low": round(float(ci_low), 6),
            "ci_high": round(float(ci_high), 6),
            "method": info.get("method", "delong"),
        }
    except Exception:
        return None


def delong_ci_auc_no_mlstatkit(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    alpha: float = 0.05,
) -> Optional[Dict]:
    """
    DeLong 1988 single-model AUC with 95% CI (scipy-only, no MLstatkit).
    alpha=0.05 gives 95% CI.
    """
    y_true = np.array(y_true)
    y_prob = np.array(y_prob)

    if len(np.unique(y_true)) < 2:
        return None

    pos = y_prob[y_true == 1]  # scores for positive class
    neg = y_prob[y_true == 0]  # scores for negative class
    n1, n0 = len(pos), len(neg)

    # AUC via Mann-Whitney (equivalent to roc_auc_score)
    auc = roc_auc_score(y_true, y_prob)

    # Placement values — the core of DeLong's variance estimator
    # V10[i]: proportion of negatives that model ranks below positive i
    V10 = np.array([
        np.mean(p > neg) + 0.5 * np.mean(p == neg)
        for p in pos
    ])
    # V01[j]: proportion of positives that model ranks above negative j
    V01 = np.array([
        np.mean(n < pos) + 0.5 * np.mean(n == pos)
        for n in neg
    ])

    # DeLong variance of AUC
    S10 = np.var(V10, ddof=1) / n1
    S01 = np.var(V01, ddof=1) / n0
    se = np.sqrt(S10 + S01)

    # 95% CI on AUC scale
    z = scipy_stats.norm.ppf(1 - alpha / 2)
    ci_low = max(0.0, auc - z * se)
    ci_high = min(1.0, auc + z * se)

    return {
        "auc": round(float(auc), 6),
        "ci_low": round(float(ci_low), 6),
        "ci_high": round(float(ci_high), 6),
        "se": round(float(se), 6),
        "method": "DeLong 1988",
    }


def delong_test(
    y_true: np.ndarray,
    y_prob_a: np.ndarray,
    y_prob_b: np.ndarray,
) -> Optional[Dict]:
    """
    DeLong's test to compare AUCs of two models on same patients.
    Uses MLstatkit if available; otherwise returns None.
    """
    try:
        from MLstatkit import Delong_test as DelongTest

        result = DelongTest(
            y_true,
            y_prob_a,
            y_prob_b,
            return_ci=False,
            return_auc=True,
        )
        z, p, auc_a, auc_b = result
        return {
            "z_statistic": round(float(z), 6),
            "p_value": round(float(p), 6),
            "auc_model_a": round(float(auc_a), 6),
            "auc_model_b": round(float(auc_b), 6),
        }
    except Exception:
        return None


def run_model_comparison(
    df_a: pd.DataFrame,
    compare_path: str,
) -> Optional[Dict]:
    """
    Compare current model with another model's predictions. Returns McNemar and DeLong results.
    """
    if not os.path.isfile(compare_path):
        print(f"Warning: --compare-with file not found: {compare_path}")
        return None
    other = pd.read_csv(compare_path)
    other["patient_id"] = other["patient_id"].astype(str)
    for col in ["patient_id", "true_label", "pred_label", "prob_class_1_mean"]:
        if col not in other.columns:
            print(f"Warning: --compare-with missing column: {col}")
            return None
    merged = df_a[["patient_id", "true_label", "pred_label", "prob_class_1_mean"]].merge(
        other[["patient_id", "true_label", "pred_label", "prob_class_1_mean"]],
        on=["patient_id", "true_label"],
        how="inner",
        suffixes=("_a", "_b"),
    )
    if len(merged) == 0:
        print("Warning: no overlapping patients between models")
        return None
    y_true = merged["true_label"].values
    pred_a = merged["pred_label_a"].values
    pred_b = merged["pred_label_b"].values
    prob_a = merged["prob_class_1_mean_a"].values
    prob_b = merged["prob_class_1_mean_b"].values
    mcnemar_result = mcnemar_test(y_true, pred_a, pred_b)
    delong_result = delong_test(y_true, prob_a, prob_b)
    result = {
        "n_patients_compared": len(merged),
        "mcnemar": mcnemar_result,
        "delong": delong_result,
    }
    if delong_result is None:
        result["delong_note"] = "MLstatkit not installed; pip install MLstatkit for DeLong test"
    return result


def run_statistical_tests(
    predictions_csv: str,
    output_dir: Optional[str] = None,
    metrics_json: Optional[str] = None,
    n_bootstrap: int = 2000,
    bootstrap_seed: Optional[int] = None,
    n_permutations: int = 1000,
    compare_with: Optional[str] = None,
) -> None:
    """
    Load patient-level predictions, run bootstrap CIs, permutation test, optional model comparison,
    Brier/calibration; write statistical_tests.json and optional calibration plot.
    """
    output_dir = output_dir or os.path.dirname(os.path.abspath(predictions_csv))
    os.makedirs(output_dir, exist_ok=True)
    print(f"Output directory: {output_dir}")

    df = pd.read_csv(predictions_csv)
    df["patient_id"] = df["patient_id"].astype(str)
    for col in ["patient_id", "true_label", "pred_label", "prob_class_1_mean"]:
        if col not in df.columns:
            raise ValueError(f"Predictions CSV missing column: {col}. Found: {list(df.columns)}")

    y_true = df["true_label"].values
    y_pred = df["pred_label"].values
    y_prob = df["prob_class_1_mean"].values

    # Threshold: from metrics JSON if provided, else 0.5
    threshold = 0.5
    if metrics_json and os.path.isfile(metrics_json):
        with open(metrics_json) as f:
            meta = json.load(f)
        threshold = float(meta.get("threshold_used", 0.5))

    observed_metrics = compute_metrics(y_true, y_pred, y_prob)

    # Bootstrap 95% CIs
    bootstrap_ci = bootstrap_test_metrics(
        y_true,
        y_prob,
        threshold,
        observed_metrics,
        n_bootstrap=n_bootstrap,
        random_state=bootstrap_seed,
    )

    # Permutation test (AUC vs chance)
    permutation_result = permutation_test_auc(
        y_true,
        y_prob,
        observed_metrics.get("auc"),
        n_permutations=n_permutations,
        random_state=bootstrap_seed,
    )

    # DeLong 95% CI for AUC (both methods for comparison)
    delong_ci_auc_result = delong_ci_auc(y_true, y_prob, alpha=0.95)
    delong_ci_auc_no_mlstatkit_result = delong_ci_auc_no_mlstatkit(y_true, y_prob, alpha=0.05)

    # Brier and calibration
    brier = None
    calibration_curve_data = None
    if len(np.unique(y_true)) >= 2:
        brier = float(brier_score_loss(y_true, y_prob))
        prob_true_cal, prob_pred_cal = calibration_curve(
            y_true, y_prob, n_bins=5, strategy="quantile"
        )
        calibration_curve_data = {
            "prob_true": prob_true_cal.tolist(),
            "prob_pred": prob_pred_cal.tolist(),
        }
        disp = CalibrationDisplay.from_predictions(
            y_true, y_prob, n_bins=5, strategy="quantile", name="Model"
        )
        cal_path = os.path.join(output_dir, "calibration_curve_test.png")
        disp.figure_.savefig(cal_path, dpi=150, bbox_inches="tight")
        plt.close(disp.figure_)
        print(f"Saved: {cal_path}")

    # Model comparison
    model_comparison = None
    if compare_with:
        model_comparison = run_model_comparison(df, compare_with)
        if model_comparison is not None:
            comp_path = os.path.join(output_dir, "model_comparison.json")
            with open(comp_path, "w") as f:
                json.dump(model_comparison, f, indent=2)
            print(f"Saved: {comp_path}")

    # Build and save statistical_tests.json
    out = {
        "n_patients": len(df),
        "threshold_used": threshold,
        "point_estimates": {
            k: _round_or_none(observed_metrics.get(k)) for k in METRIC_KEYS
        },
        "bootstrap_ci": bootstrap_ci,
        "delong_ci_auc": delong_ci_auc_result,
        "delong_ci_auc_no_mlstatkit": delong_ci_auc_no_mlstatkit_result,
        "permutation_test_auc": permutation_result,
        "brier_score": _round_or_none(brier),
        "calibration_curve": calibration_curve_data,
    }
    if model_comparison is not None:
        out["model_comparison"] = {
            k: v for k, v in model_comparison.items() if k != "delong_note"
        }
        if model_comparison.get("delong_note"):
            out["model_comparison_note"] = model_comparison["delong_note"]

    out_path = os.path.join(output_dir, "statistical_tests.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved: {out_path}")

    # Print summary
    print("\n" + "=" * 60)
    print("Statistical tests complete")
    print("=" * 60)
    print(f"Patients: {len(df)}")
    print("Test metrics (95% bootstrap CI):")
    for m in ["accuracy", "f1", "precision", "recall", "auc"]:
        ci = bootstrap_ci.get(m, {})
        pt = observed_metrics.get(m)
        if ci.get("ci_low") is not None:
            print(f"  {m}: {pt:.4f} [{ci['ci_low']:.4f}-{ci['ci_high']:.4f}]")
        else:
            print(f"  {m}: {pt:.4f}" if pt is not None else f"  {m}: N/A")
    if permutation_result.get("p_value") is not None:
        print(f"Permutation test (AUC vs chance): p = {permutation_result['p_value']:.4f}")
    if delong_ci_auc_result is not None:
        d = delong_ci_auc_result
        print(f"DeLong 95% CI for AUC (MLstatkit): {d['auc']:.4f} [{d['ci_low']:.4f}-{d['ci_high']:.4f}]")
    elif observed_metrics.get("auc") is not None:
        print("DeLong 95% CI for AUC (MLstatkit): N/A (pip install MLstatkit)")
    if delong_ci_auc_no_mlstatkit_result is not None:
        d = delong_ci_auc_no_mlstatkit_result
        print(f"DeLong 95% CI for AUC (DeLong 1988, no MLstatkit): {d['auc']:.4f} [{d['ci_low']:.4f}-{d['ci_high']:.4f}] se={d['se']:.4f}")
    if brier is not None:
        print(f"Brier score: {brier:.4f}")
    if model_comparison is not None:
        if model_comparison.get("mcnemar"):
            m = model_comparison["mcnemar"]
            print(f"McNemar: chi2={m['chi2']:.4f}, p={m['p_value']:.4f}")
        if model_comparison.get("delong"):
            d = model_comparison["delong"]
            print(f"DeLong: z={d['z_statistic']:.4f}, p={d['p_value']:.4f}")
        elif model_comparison.get("delong_note"):
            print(model_comparison["delong_note"])


def main(cfg: Config) -> None:
    run_statistical_tests(
        predictions_csv=cfg.predictions_csv,
        output_dir=cfg.output_dir,
        metrics_json=cfg.metrics_json,
        n_bootstrap=cfg.n_bootstrap,
        bootstrap_seed=cfg.bootstrap_seed,
        n_permutations=cfg.n_permutations,
        compare_with=cfg.compare_with,
    )


if __name__ == "__main__":
    cfg_path = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else (
        Path(__file__).resolve().parent.parent / "configs" / "patient_level_statistical_tests.yaml"
    )
    main(load_dataclass_yaml(cfg_path, Config))
