"""Editor checks v5 for the Guarantee_Ratio policy and LinearDML estimate.

Answers editor checks 1 to 5 on the same 27,974 intervened loans as
policy_simulator_v5.py. Reuses that script's champion transform, isotonic
correction, LinearDML helpers, CATE scaling and NPV functions. Does not
retrain CatBoost, does not rerun GCM falsification, and does not overwrite
policy_simulation_v5.json or causal_stability_report_v5.json.

The resolved-loan and raw-row confirmation questions are not part of this
script.
"""

from __future__ import annotations

import json
import os
import sys
import traceback
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from dowhy import CausalModel

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import causal_inference_v5 as causal
import policy_simulator_v5 as policy

EXPECTED_N_INTERVENED = 27_974
HIGH_GUARANTEE = 0.95
YEAR_CAP = 2006
CONFOUNDER_SD_TREATMENT = 0.1697
CONFOUNDER_SD_OUTCOME = 0.4007
CONFOUNDER_STRENGTHS = (0.05, 0.07, 0.10, 0.25)
OUTPUT_NAME = "values_checks_v5.json"
PROTECTED_OUTPUTS = (
    "policy_simulation_v5.json",
    "causal_stability_report_v5.json",
)


def guarantee_pct_points(guar: np.ndarray) -> np.ndarray:
    """Nearest percentage point of Guarantee_Ratio. Missing stays missing."""
    guar = np.asarray(guar, dtype=float)
    out = np.full(len(guar), np.nan, dtype=float)
    finite = np.isfinite(guar)
    out[finite] = np.rint(guar[finite] * 100.0)
    return out


def counts_and_default_rates(guar: np.ndarray, y: np.ndarray) -> list[dict]:
    """Loan counts and default rates by Guarantee_Ratio rounded to the nearest point."""
    pct = guarantee_pct_points(guar)
    y = np.asarray(y, dtype=float)
    rows = []
    missing = ~np.isfinite(pct)
    if missing.any():
        rows.append(
            {
                "guarantee_pct": None,
                "n": int(missing.sum()),
                "n_default": int(y[missing].sum()),
                "default_rate": float(y[missing].mean()),
            }
        )
    for point in sorted({int(v) for v in pct[np.isfinite(pct)]}):
        mask = pct == point
        rows.append(
            {
                "guarantee_pct": int(point),
                "n": int(mask.sum()),
                "n_default": int(y[mask].sum()),
                "default_rate": float(y[mask].mean()) if mask.any() else None,
            }
        )
    return rows


def mean_changes_by_guarantee(
    guar: np.ndarray,
    naive_pre: np.ndarray,
    naive_corrected: np.ndarray,
    causal_change: np.ndarray,
) -> list[dict]:
    pct = guarantee_pct_points(guar)
    rows = []
    for point in sorted({int(v) for v in pct[np.isfinite(pct)]}):
        mask = pct == point
        rows.append(
            {
                "guarantee_pct": int(point),
                "n": int(mask.sum()),
                "mean_naive_change_before_correction": float(np.mean(naive_pre[mask])),
                "mean_naive_change_corrected": float(np.mean(naive_corrected[mask])),
                "mean_causal_change": float(np.mean(causal_change[mask])),
            }
        )
    missing = ~np.isfinite(pct)
    if missing.any():
        rows.append(
            {
                "guarantee_pct": None,
                "n": int(missing.sum()),
                "mean_naive_change_before_correction": float(np.mean(naive_pre[missing])),
                "mean_naive_change_corrected": float(np.mean(naive_corrected[missing])),
                "mean_causal_change": float(np.mean(causal_change[missing])),
            }
        )
    return rows


def print_guarantee_table(title: str, rows: list[dict], default_rates: bool) -> None:
    print(f"  {title}")
    if default_rates:
        print(f"    {'pct':>6}  {'n':>10}  {'defaults':>10}  {'default_rate':>12}")
        for rec in rows:
            label = "NA" if rec["guarantee_pct"] is None else f"{rec['guarantee_pct']:d}"
            print(
                f"    {label:>6}  {rec['n']:10,d}  {rec['n_default']:10,d}  "
                f"{rec['default_rate']:12.6f}"
            )
        return
    print(
        f"    {'pct':>6}  {'n':>8}  {'naive_pre':>12}  "
        f"{'naive_corr':>12}  {'causal':>12}"
    )
    for rec in rows:
        label = "NA" if rec["guarantee_pct"] is None else f"{rec['guarantee_pct']:d}"
        print(
            f"    {label:>6}  {rec['n']:8,d}  "
            f"{rec['mean_naive_change_before_correction']:12.6f}  "
            f"{rec['mean_naive_change_corrected']:12.6f}  "
            f"{rec['mean_causal_change']:12.6f}"
        )


def fit_linear_dml_full(df: pd.DataFrame):
    """Same LinearDML fit as policy_simulator_v5.fit_linear_dml, keeping the DoWhy objects.

    The policy helper returns only the estimate. Check 4 needs the fitted
    CausalModel, estimand and estimate together.
    """
    confounders = [c for c in policy.CONFOUNDERS if c in df.columns]
    common_causes = confounders
    policy.tune_nuisance_lgbm(df[common_causes + [policy.TREATMENT]], df[policy.TARGET])
    graph = causal.build_scientific_dag(common_causes)
    print(
        f"  Identification graph: scientific DAG, "
        f"{graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges"
    )
    gml = causal.graph_to_gml(graph)
    model = CausalModel(
        data=df,
        treatment=policy.TREATMENT,
        outcome=policy.TARGET,
        graph=gml,
        effect_modifiers=confounders,
    )
    estimand = model.identify_effect(proceed_when_unidentifiable=True)
    common_causes = causal.require_adjustment_set(estimand, common_causes)
    confounders = list(common_causes)
    print("  Fitting LinearDML (Guarantee_Ratio; no GCM) ...")
    estimate = model.estimate_effect(
        estimand,
        method_name="backdoor.econml.dml.LinearDML",
        target_units="ate",
        confidence_intervals=False,
        effect_modifiers=confounders,
        method_params={
            "init_params": {
                "model_y": policy.lgbm_regressor(),
                "model_t": policy.lgbm_regressor(),
                "discrete_treatment": False,
                "cv": 3,
                "random_state": policy.RANDOM_STATE,
            },
            "fit_params": {},
        },
    )
    print(f"  LinearDML ATE (Guarantee_Ratio -> default) = {float(estimate.value):.6f}")
    print("  ATE is the change in default probability per unit of guarantee share.")
    return model, estimand, estimate, common_causes


def ate_mean_and_interval(estimate, X: np.ndarray, alpha: float = 0.05) -> dict:
    """Mean CATE and EconML ate_interval on the rows of X."""
    est = causal.unwrap_econml(estimate)
    X_arr = np.asarray(X, dtype=float)
    mean = float(np.ravel(est.ate(X=X_arr, T0=0, T1=1))[0])
    lo, hi = est.ate_interval(X=X_arr, T0=0, T1=1, alpha=alpha)
    return {
        "n": int(len(X_arr)),
        "mean_effect_per_unit_guarantee": mean,
        "ci95": [float(np.ravel(lo)[0]), float(np.ravel(hi)[0])],
        "ci95_source": "EconML LinearDML.ate_interval",
    }


def training_ate_and_ci(estimate, df: pd.DataFrame, confounders: list[str]) -> dict:
    ate = float(estimate.value)
    ci = causal.ate_confidence_interval(estimate, df[confounders], ate)
    return {
        "n": int(len(df)),
        "ate": ate,
        "ci95": ci,
        "ci95_source": "EconML LinearDML.ate_interval (mean CATE over the training rows)",
    }


def cap_approval_year(W: np.ndarray, common_causes: list[str], cap: float = YEAR_CAP) -> np.ndarray:
    """Cap Approval_Year at `cap`. Every other modifier is left unchanged."""
    out = np.asarray(W, dtype=float).copy()
    year_idx = list(common_causes).index(policy.YEAR)
    year = out[:, year_idx]
    finite = np.isfinite(year)
    year[finite] = np.minimum(year[finite], cap)
    out[:, year_idx] = year
    return out


def naive_book_at_causal_value(
    p_causal: np.ndarray,
    approved_naive: np.ndarray,
    principal: np.ndarray,
    horizon_years: float,
    guar_policy: np.ndarray,
) -> float:
    """Value the fixed naive approvals at causal probabilities and the policy guarantee."""
    ev = policy.expected_value_npv(p_causal, principal, horizon_years, guar_policy)
    return float(np.sum(np.where(approved_naive, ev, 0.0)))


def bootstrap_naive_at_causal(
    p_base: np.ndarray,
    approved_naive: np.ndarray,
    intervened: np.ndarray,
    delta: np.ndarray,
    phi: np.ndarray,
    cate_model: policy.LinearCate,
    principal: np.ndarray,
    guar0: np.ndarray,
    guar_policy: np.ndarray,
    horizon_years: float,
    n: int = policy.BOOTSTRAP_ITERS,
) -> dict:
    """Bootstrap naive-at-causal minus baseline, with naive approvals held fixed.

    Uncertainty matches the policy causal-uplift bootstrap: redraw LinearDML
    CATE coefficients and resample out-of-time loans. Champion probabilities
    and the isotonic correction stay fixed.
    """
    rng = np.random.default_rng(policy.RANDOM_STATE)
    m = len(p_base)
    rows = np.flatnonzero(intervened)
    _, ev_base = policy.portfolio_from_proba(p_base, principal, horizon_years, guar0)
    stats = np.empty(n, dtype=float)
    for i in range(n):
        cate = delta[rows] * (phi @ cate_model.draw_coef(rng))
        p_causal = p_base.copy()
        if len(rows):
            p_causal[rows] = policy.clip_p(p_base[rows] + cate)
        ev_naive = policy.expected_value_npv(p_causal, principal, horizon_years, guar_policy)
        ev_naive = np.where(approved_naive, ev_naive, 0.0)
        times_drawn = np.bincount(rng.integers(0, m, size=m), minlength=m)
        stats[i] = float(np.sum(times_drawn * (ev_naive - ev_base)))
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return {
        "horizon_years": float(horizon_years),
        "n_iterations": int(n),
        "uncertainty_included": ["OOT loan resampling", "LinearDML CATE coefficients"],
        "held_fixed": (
            "naive approvals, champion probabilities and their OOT correction"
        ),
        "mean": float(stats.mean()),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
    }


def program_field_record(columns: list[str]) -> dict:
    lowered = {c.lower(): c for c in columns}
    hits = [
        lowered[name]
        for name in lowered
        if "program" in name or name in {"loan_program", "processingmethod", "program"}
    ]
    has_program = bool(hits)
    return {
        "has_7a_504_program_field": has_program,
        "processed_columns": list(columns),
        "program_like_columns_found": hits,
        "note": (
            "The processed training and out-of-time files have a program-like "
            "column: " + ", ".join(hits)
            if has_program
            else (
                "The processed training and out-of-time files have no 7(a)/504 "
                "program field. Guarantee_Ratio is the recorded guarantee share."
            )
        ),
    }


def load_champion_artifacts():
    imputer_path = policy.ARTIFACTS_DIR / "imputer_v5.joblib"
    scaler_path = policy.ARTIFACTS_DIR / "scaler_v5.joblib"
    meta_path = policy.ARTIFACTS_DIR / "champion_metadata_v5.json"
    for p in (imputer_path, scaler_path, meta_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing artifact: {p}. Run scripts/trainer_v5.py first.")
    with open(meta_path, encoding="utf-8") as fh:
        champ_meta = json.load(fh)
    model_path = policy.PROJECT_ROOT / champ_meta["calibrated_path"]
    if not model_path.exists():
        raise FileNotFoundError(f"Missing calibrated champion: {model_path}")
    return imputer_path, scaler_path, champ_meta, model_path


def main() -> int:
    os.chdir(policy.PROJECT_ROOT)
    policy.ensure_dirs()
    print("=" * 78)
    print("Editor checks v5 — naive change, guarantee mix, rejected-loan effect,")
    print("opposite-sign hidden confounder, and naive policy value at causal probabilities")
    print("=" * 78)
    print("  CatBoost is not retrained. GCM falsification is not rerun.")
    print("  Term is not used. NPV horizons are 5, 7 and 10 years.")

    imputer_path, scaler_path, champ_meta, model_path = load_champion_artifacts()

    print("\n[0] Load v5 splits and frozen calibrated champion pipeline")
    champion_name = str(champ_meta["model"])
    print(f"  Champion={champion_name}  metric={champ_meta.get('champion_metric')}")
    X_train, y_train = policy.load_xy("train")
    X_oot, y_oot = policy.load_xy("oot")
    y_train_arr = y_train.to_numpy()
    y_oot_arr = y_oot.to_numpy()
    program = program_field_record(list(X_train.columns))
    print(f"  Program field: {program['note']}")

    print(f"  Loading {imputer_path.relative_to(policy.PROJECT_ROOT)}")
    imputer = policy.load_imputer(imputer_path)
    scaler = joblib.load(scaler_path)
    champion = policy.load_calibrated_champion(model_path)

    print("\n[0b] Fit the main LinearDML on complete-case X_train_v5")
    print(f"  Adjustment set: {policy.CONFOUNDERS}")
    dml_df = policy.complete_case_train(X_train, y_train)
    model, estimand, estimate, common_causes = fit_linear_dml_full(dml_df)
    cate_model = policy.LinearCate(estimate, dml_df[common_causes].to_numpy(dtype=float))
    training_ate = float(estimate.value)

    print(f"\n[0c] Baseline {champion_name} probabilities on OOT")
    X_oot_p = policy.transform_for_champion(X_oot, imputer, scaler, champ_meta)
    p_model = policy.clip_p(champion.predict_proba(X_oot_p)[:, 1])
    fold_of, recal_maps = policy.fit_recalibration(y_oot_arr, p_model)
    p_base = policy.apply_recalibration(p_model, fold_of, recal_maps)
    principal = policy.principal_amount(X_oot)
    guar0 = policy.guarantee_ratio(X_oot)
    guar_raised, delta = policy.raised_guarantee(guar0)

    targeted = p_base >= policy.APPROVE_CUT
    W_oot = X_oot[common_causes].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    has_modifiers = np.isfinite(W_oot).all(axis=1)
    can_raise = np.isfinite(guar0) & (delta > 0)
    intervened = targeted & has_modifiers & can_raise
    n_intervened = int(intervened.sum())
    print(
        f"  Intervened loans (P_base >= {policy.APPROVE_CUT:.2f}, complete adjustment "
        f"set, guarantee can rise by {policy.GUARANTEE_DELTA:g}): {n_intervened:,}"
    )
    if n_intervened != EXPECTED_N_INTERVENED:
        print(
            f"  Stopping: expected {EXPECTED_N_INTERVENED:,} intervened loans, "
            f"got {n_intervened:,}."
        )
        return 1

    guar_policy = policy.guarantee_for_policy(guar0, guar_raised, intervened)
    X_oot_naive = X_oot.copy()
    X_oot_naive.loc[intervened, policy.TREATMENT] = guar_raised[intervened]
    X_oot_naive_p = policy.transform_for_champion(X_oot_naive, imputer, scaler, champ_meta)
    p_model_naive = policy.clip_p(champion.predict_proba(X_oot_naive_p)[:, 1])
    p_naive = policy.apply_recalibration(p_model_naive, fold_of, recal_maps)

    naive_pre = p_model_naive[intervened] - p_model[intervened]
    naive_corrected = p_naive[intervened] - p_base[intervened]
    phi = cate_model.features(W_oot[intervened])
    cate_unit = phi @ cate_model.coef
    causal_change = delta[intervened] * cate_unit
    p_causal = p_base.copy()
    p_causal[intervened] = policy.clip_p(p_base[intervened] + causal_change)
    guar_intervened = guar0[intervened]
    W_intervened = W_oot[intervened]

    # ------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("CHECK 1  Naive change before the out-of-time isotonic correction")
    print("=" * 78)
    pre_summary = policy.delta_p_summary(naive_pre)
    corr_summary = policy.delta_p_summary(naive_corrected)
    n_negative_pre = int((naive_pre < 0).sum())
    policy.print_delta_p("Naive Delta-P before correction", pre_summary)
    policy.print_delta_p("Naive Delta-P after correction", corr_summary)
    print(f"  Loans with a negative pre-correction naive change: {n_negative_pre:,}")
    check1 = {
        "n": n_intervened,
        "naive_change_before_correction": {
            "mean": float(np.mean(naive_pre)),
            "median": float(np.median(naive_pre)),
            "n_negative": n_negative_pre,
            "summary": pre_summary,
        },
        "naive_change_corrected": {
            "mean": float(np.mean(naive_corrected)),
            "median": float(np.median(naive_corrected)),
            "summary": corr_summary,
        },
        "definition_before_correction": (
            "champion probability after raising Guarantee_Ratio by 0.10, minus "
            "the champion probability at the recorded guarantee; same champion "
            "transform as policy_simulator_v5.py; isotonic correction not applied"
        ),
        "definition_corrected": (
            "the already-used corrected naive change from policy_simulator_v5.py"
        ),
    }

    # ------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("CHECK 2  Guarantee mix, program field, and LinearDML without high guarantees")
    print("=" * 78)
    print(f"  {program['note']}")
    train_by_g = counts_and_default_rates(policy.guarantee_ratio(X_train), y_train_arr)
    oot_by_g = counts_and_default_rates(guar0, y_oot_arr)
    intervened_by_g = counts_and_default_rates(guar_intervened, y_oot_arr[intervened])
    changes_by_g = mean_changes_by_guarantee(
        guar_intervened, naive_pre, naive_corrected, causal_change
    )
    print_guarantee_table("Training loans by guarantee percentage point", train_by_g, True)
    print_guarantee_table("Out-of-time loans by guarantee percentage point", oot_by_g, True)
    print_guarantee_table("Intervened loans by guarantee percentage point", intervened_by_g, True)
    print_guarantee_table(
        "Mean naive and causal change on intervened loans by starting guarantee",
        changes_by_g,
        False,
    )

    print(
        f"\n  Refitting LinearDML on complete-case training loans with "
        f"Guarantee_Ratio < {HIGH_GUARANTEE:g}"
    )
    high_train = pd.to_numeric(dml_df[policy.TREATMENT], errors="coerce") >= HIGH_GUARANTEE
    dml_restricted = dml_df.loc[~high_train].reset_index(drop=True)
    print(
        f"  Restricted complete-case train: {len(dml_restricted):,} / {len(dml_df):,}  "
        f"excluded {int(high_train.sum()):,} with Guarantee_Ratio >= {HIGH_GUARANTEE:g}"
    )
    if len(dml_restricted) < 500:
        raise ValueError("Too few complete-case rows to refit LinearDML without high guarantees.")
    _, _, estimate_restricted, causes_restricted = fit_linear_dml_full(dml_restricted)
    restricted_train = training_ate_and_ci(estimate_restricted, dml_restricted, causes_restricted)
    print(
        f"  Restricted training ATE = {restricted_train['ate']:.6f}"
        + (
            f"  95% CI=[{restricted_train['ci95'][0]:.6f}, {restricted_train['ci95'][1]:.6f}]"
            if restricted_train["ci95"]
            else ""
        )
    )

    high_intervened = np.isfinite(guar_intervened) & (guar_intervened >= HIGH_GUARANTEE)
    n_excluded_high = int(high_intervened.sum())
    score_mask = ~high_intervened if n_excluded_high else np.ones(n_intervened, dtype=bool)
    restricted_on_intervened = ate_mean_and_interval(
        estimate_restricted, W_intervened[score_mask]
    )
    print(
        f"  Mean effect on intervened loans"
        f"{' below ' + format(HIGH_GUARANTEE, 'g') if n_excluded_high else ''}: "
        f"n={restricted_on_intervened['n']:,}  "
        f"mean={restricted_on_intervened['mean_effect_per_unit_guarantee']:.6f}  "
        f"95% CI=[{restricted_on_intervened['ci95'][0]:.6f}, "
        f"{restricted_on_intervened['ci95'][1]:.6f}]"
    )
    if n_excluded_high:
        print(
            f"  Excluded {n_excluded_high:,} intervened loans with "
            f"Guarantee_Ratio >= {HIGH_GUARANTEE:g} from the restricted interval."
        )
        unrestricted_mean = float(
            np.ravel(
                causal.unwrap_econml(estimate_restricted).ate(
                    X=W_intervened, T0=0, T1=1
                )
            )[0]
        )
    else:
        unrestricted_mean = restricted_on_intervened["mean_effect_per_unit_guarantee"]

    check2 = {
        "program_field": program,
        "guarantee_rounding": "Guarantee_Ratio rounded to the nearest percentage point",
        "training_by_guarantee": train_by_g,
        "oot_by_guarantee": oot_by_g,
        "intervened_by_guarantee": intervened_by_g,
        "intervened_mean_change_by_starting_guarantee": changes_by_g,
        "restricted_linear_dml": {
            "rule": (
                "same complete-case training rules as policy_simulator_v5.py, "
                f"excluding loans with Guarantee_Ratio >= {HIGH_GUARANTEE:g}"
            ),
            "n_complete_case_train": int(len(dml_df)),
            "n_excluded_training_guarantee_ge_0_95": int(high_train.sum()),
            "n_restricted_train": int(len(dml_restricted)),
            "adjustment_set": list(causes_restricted),
            "training": restricted_train,
            "intervened": {
                "n_intervened": n_intervened,
                "n_excluded_guarantee_ge_0_95": n_excluded_high,
                "scored_on": (
                    "intervened loans with Guarantee_Ratio < 0.95"
                    if n_excluded_high
                    else "all 27,974 intervened loans"
                ),
                "mean_effect_on_all_intervened": unrestricted_mean,
                **restricted_on_intervened,
            },
            "nuisance": (
                "same DAG, adjustment set, nuisance settings and random state as "
                "policy_simulator_v5.py; nuisance hyperparameters reused from the "
                "main complete-case tune"
            ),
        },
    }

    # ------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("CHECK 3  Effect on the 27,974 rejected loans")
    print("=" * 78)
    main_on_intervened = ate_mean_and_interval(estimate, W_intervened)
    print(
        f"  Mean effect per unit of guarantee: "
        f"{main_on_intervened['mean_effect_per_unit_guarantee']:.6f}  "
        f"95% CI=[{main_on_intervened['ci95'][0]:.6f}, "
        f"{main_on_intervened['ci95'][1]:.6f}]"
    )
    W_capped = cap_approval_year(W_intervened, common_causes, YEAR_CAP)
    year_idx = list(common_causes).index(policy.YEAR)
    n_year_capped = int(
        np.sum(
            np.isfinite(W_intervened[:, year_idx])
            & (W_intervened[:, year_idx] > YEAR_CAP)
        )
    )
    capped_on_intervened = ate_mean_and_interval(estimate, W_capped)
    print(
        f"  After capping Approval_Year at {YEAR_CAP} when scoring "
        f"({n_year_capped:,} loans changed): "
        f"mean={capped_on_intervened['mean_effect_per_unit_guarantee']:.6f}  "
        f"95% CI=[{capped_on_intervened['ci95'][0]:.6f}, "
        f"{capped_on_intervened['ci95'][1]:.6f}]"
    )
    n_opp_corrected = int(((naive_corrected < 0) & (causal_change > 0)).sum())
    n_opp_pre = int(((naive_pre < 0) & (causal_change > 0)).sum())
    print(
        f"  Corrected naive change negative and causal change positive: "
        f"{n_opp_corrected:,}"
    )
    print(
        f"  Pre-correction naive change negative and causal change positive: "
        f"{n_opp_pre:,}"
    )
    check3 = {
        "n": n_intervened,
        "main_fit": main_on_intervened,
        "approval_year_capped_at_2006": {
            **capped_on_intervened,
            "n_year_capped": n_year_capped,
            "rule": (
                "Approval_Year capped at 2006 when scoring; LinearDML is not "
                "refit; every other modifier is unchanged. The out-of-time file "
                "contains 2006 loans because the split is October 2006."
            ),
        },
        "opposite_direction": {
            "causal_change": (
                "LinearDML CATE scaled by the actual guarantee increase, "
                "matching policy_simulator_v5.py"
            ),
            "n_corrected_naive_negative_and_causal_positive": n_opp_corrected,
            "n_pre_correction_naive_negative_and_causal_positive": n_opp_pre,
        },
    }

    # ------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("CHECK 4  Opposite-sign hidden confounder")
    print("=" * 78)
    print(f"  Original ATE = {training_ate:.6f}")
    print(
        "  effect_strength_on_treatment = s * 0.1697; "
        "effect_strength_on_outcome = -s * 0.4007; linear effects"
    )
    confounder_rows = []
    for s in CONFOUNDER_STRENGTHS:
        strength_t = float(s * CONFOUNDER_SD_TREATMENT)
        strength_y = float(-s * CONFOUNDER_SD_OUTCOME)
        print(
            f"  s={s:.2f}: strength_t={strength_t:.6f}  strength_y={strength_y:.6f}  "
            "np.random.seed(42) immediately before the call"
        )
        np.random.seed(42)
        try:
            ref = model.refute_estimate(
                estimand,
                estimate,
                method_name="add_unobserved_common_cause",
                confounders_effect_on_treatment="linear",
                confounders_effect_on_outcome="linear",
                effect_strength_on_treatment=strength_t,
                effect_strength_on_outcome=strength_y,
            )
            new_effect = causal._maybe_float(getattr(ref, "new_effect", None))
            rec = {
                "s": float(s),
                "ok": True,
                "effect_strength_on_treatment": strength_t,
                "effect_strength_on_outcome": strength_y,
                "new_effect": new_effect,
                "text": str(ref),
            }
            print(f"    new_effect={new_effect}")
        except Exception as exc:
            rec = {
                "s": float(s),
                "ok": False,
                "effect_strength_on_treatment": strength_t,
                "effect_strength_on_outcome": strength_y,
                "error": str(exc),
            }
            print(f"    FAILED: {exc}")
        confounder_rows.append(rec)
    check4 = {
        "original_ate": training_ate,
        "method": "add_unobserved_common_cause",
        "seed_rule": "np.random.seed(42) immediately before each separate call",
        "confounders_effect_on_treatment": "linear",
        "confounders_effect_on_outcome": "linear",
        "scale": {
            "treatment_sd": CONFOUNDER_SD_TREATMENT,
            "outcome_sd": CONFOUNDER_SD_OUTCOME,
            "treatment": "s * 0.1697",
            "outcome": "-s * 0.4007",
        },
        "by_s": confounder_rows,
    }

    # ------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("CHECK 5  Naive policy value at causal probabilities")
    print("=" * 78)
    approved_naive, _ = policy.portfolio_from_proba(
        p_naive, principal, policy.HORIZONS_YEARS[0], guar_policy
    )
    print(
        f"  Naive approvals held fixed: {int(approved_naive.sum()):,}. "
        f"Bootstrap iterations: {policy.BOOTSTRAP_ITERS}."
    )
    check5_by_horizon = {}
    for horizon in policy.HORIZONS_YEARS:
        _, ev_base = policy.portfolio_from_proba(p_base, principal, horizon, guar0)
        baseline_value = float(ev_base.sum())
        naive_at_causal = naive_book_at_causal_value(
            p_causal, approved_naive, principal, horizon, guar_policy
        )
        point = naive_at_causal - baseline_value
        boot = bootstrap_naive_at_causal(
            p_base,
            approved_naive,
            intervened,
            delta,
            phi,
            cate_model,
            principal,
            guar0,
            guar_policy,
            horizon,
        )
        rec = {
            "horizon_years": float(horizon),
            "n_approved_naive_fixed": int(approved_naive.sum()),
            "Baseline_Portfolio_Value": baseline_value,
            "Naive_Portfolio_Value_at_causal_probabilities": naive_at_causal,
            "point_difference": point,
            "bootstrap": boot,
        }
        check5_by_horizon[f"{horizon:g}"] = rec
        print(
            f"  Horizon {horizon:g} years: point difference={point:,.0f}  "
            f"bootstrap mean={boot['mean']:,.0f}  "
            f"95% CI=[{boot['ci95_low']:,.0f}, {boot['ci95_high']:,.0f}]"
        )

    report = {
        "script": "scripts/run_checks_v5.py",
        "champion": champion_name,
        "term_used": False,
        "n_oot": int(len(X_oot)),
        "n_intervened": n_intervened,
        "intervened_rule": (
            "out-of-time loans with corrected baseline probability >= 0.50, "
            "a complete causal adjustment set, and a guarantee that can rise "
            "by 0.10 without already sitting at 1.0"
        ),
        "linear_dml_ate": training_ate,
        "adjustment_set": list(common_causes),
        "check1_naive_change_before_correction": check1,
        "check2_guarantee_and_program": check2,
        "check3_effect_on_rejected_loans": check3,
        "check4_opposite_sign_hidden_confounder": check4,
        "check5_naive_policy_value_at_causal_probabilities": check5_by_horizon,
        "skipped": (
            "resolved-loan default-rate wording and the raw public-file row count"
        ),
        "protected_outputs_not_written": list(PROTECTED_OUTPUTS),
    }
    out_path = policy.RESULTS_DIR / OUTPUT_NAME
    if out_path.name in PROTECTED_OUTPUTS:
        raise RuntimeError(f"Refusing to overwrite {out_path.name}.")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(causal.json_safe(report), fh, indent=2)
    print(f"\nWrote {out_path.relative_to(policy.PROJECT_ROOT)}")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\nEditor checks failed: {exc}", file=sys.stderr)
        traceback.print_exc()
        raise SystemExit(1) from exc
