"""Causal validation v3 — confounder-connected DAG with causal-minimality pruning.

Loads data/processed/X_train_v3.csv and y_train_v3.csv.
DML nuisance models remain symmetric and unweighted (MSE), unlike trainer_v3.

Phase 1 falsifies a 22-edge DAG: the original 21 scientific edges plus four
inter-confounder edges, minus the three edges flagged by DoWhy causal
minimality. Phase 2 (LinearDML) and Phase 3 (refutation) match
causal_inference_v3.py so estimates stay comparable. Artifacts use the
v3_connected_pruned suffix and do not overwrite other v3 outputs.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from dowhy import CausalModel
from dowhy.gcm.falsify import FalsifyConst, apply_suggestions, falsify_graph
from dowhy.gcm.independence_test.generalised_cov_measure import generalised_cov_based
from dowhy.gcm.ml import SklearnRegressionModel
from lightgbm import LGBMRegressor
from scipy.stats import chi2_contingency, ks_2samp, norm
from sklearn.model_selection import RandomizedSearchCV, train_test_split

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
RESULTS_DIR = PROJECT_ROOT / "outputs" / "results"

TARGET = "MIS_Status"
TREATMENT_TERM = "Term_Years"
TREATMENT_GUAR = "Guarantee_Ratio"

CONFOUNDERS = [
    "Log_GrAppv",
    "NoEmp",
    "NewExist_Clean",
    "State_Points",
    "NAICS_Sector_Points",
    "UrbanRural",
]

GCM_N = 10_000
N_PERMUTATIONS = 100
ALPHA = 0.05
RANDOM_STATE = 42
OUTPUT_SUFFIX = "v3_connected_pruned"

LGBM_KW = dict(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.05,
    verbosity=-1,
    n_jobs=-1,
    random_state=RANDOM_STATE,
)
LGBM_SEARCH = {
    "n_estimators": [80, 150, 300],
    "max_depth": [3, 6, 8],
    "learning_rate": [0.03, 0.05, 0.1],
    "num_leaves": [15, 31, 63],
}
_TUNED_NUISANCE: dict | None = None


def ensure_dirs() -> None:
    for d in (FIGURES_DIR, RESULTS_DIR):
        d.mkdir(parents=True, exist_ok=True)
        print(f"  [ok] {d.relative_to(PROJECT_ROOT)}")


def load_train() -> pd.DataFrame:
    x_path = PROCESSED_DIR / "X_train_v3.csv"
    y_path = PROCESSED_DIR / "y_train_v3.csv"
    if not x_path.exists() or not y_path.exists():
        raise FileNotFoundError("Run scripts/preprocess_v3.py first (X_train_v3 / y_train_v3).")
    X = pd.read_csv(x_path, low_memory=False)
    y = pd.read_csv(y_path, low_memory=False)
    y = y[TARGET] if TARGET in y.columns else y.iloc[:, 0]
    df = X.copy()
    df[TARGET] = y.astype(int).to_numpy()
    print(f"  Loaded train: {df.shape}  default rate={float(df[TARGET].mean()):.6f}")
    return df


def resolve_confounders(columns: list[str]) -> list[str]:
    present = [c for c in CONFOUNDERS if c in columns]
    missing = [c for c in CONFOUNDERS if c not in columns]
    if missing:
        raise KeyError(f"Required confounders missing from X_train_v3: {missing}")
    print(f"  Observed confounders used: {present}")
    return present


def analysis_frame(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Numeric subset; drop incomplete rows (no KNN — that belongs in trainer_v3.py)."""
    out = df[cols].apply(pd.to_numeric, errors="coerce")
    n0 = len(out)
    out = out.dropna().reset_index(drop=True)
    print(f"  Complete-case rows for causal DAG: {len(out):,} / {n0:,}")
    if len(out) < 500:
        raise ValueError("Too few complete-case rows to run GCM / DML.")
    return out


def check_complete_case_representativeness(
    df_raw: pd.DataFrame,
    df_complete: pd.DataFrame,
    cols: list[str],
    target: str,
    alpha: float = ALPHA,
    default_rate_warn_pp: float = 0.02,
) -> dict:
    """Diagnostic: is the complete-case DML sample still like the full train table?"""
    print("\n" + "=" * 78)
    print("Complete-case representativeness (diagnostic — does not abort)")
    print("=" * 78)

    raw_y = pd.to_numeric(df_raw[target], errors="coerce").dropna().astype(int)
    cc_y = pd.to_numeric(df_complete[target], errors="coerce").dropna().astype(int)
    p_raw = float(raw_y.mean())
    p_cc = float(cc_y.mean())
    delta_pp = p_cc - p_raw
    count = np.array([int(raw_y.sum()), int(cc_y.sum())])
    nobs = np.array([int(len(raw_y)), int(len(cc_y))])
    pooled = float((count[0] + count[1]) / (nobs[0] + nobs[1]))
    se = float(np.sqrt(pooled * (1.0 - pooled) * (1.0 / nobs[0] + 1.0 / nobs[1])))
    z_stat = float((p_raw - p_cc) / se) if se > 0 else float("nan")
    p_z = float(2.0 * norm.sf(abs(z_stat))) if np.isfinite(z_stat) else float("nan")
    table = np.array(
        [
            [int(raw_y.sum()), int((raw_y == 0).sum())],
            [int(cc_y.sum()), int((cc_y == 0).sum())],
        ]
    )
    try:
        chi2, p_chi, _, _ = chi2_contingency(table)
        chi2, p_chi = float(chi2), float(p_chi)
    except Exception:
        chi2, p_chi = float("nan"), float("nan")

    print(
        f"  Default rate  full={p_raw:.4f}  complete-case={p_cc:.4f}  "
        f"delta={delta_pp:+.4f} ({delta_pp * 100:+.2f} pp)"
    )
    print(f"  Two-proportion z={z_stat:.3f}  p={p_z:.4g}  |  chi-square={chi2:.3f}  p={p_chi:.4g}")

    ks_rows = []
    n_sig = 0
    print(f"  {'column':<24} {'KS':>10} {'p-value':>12}  flag")
    for col in cols:
        if col == target:
            continue
        a = pd.to_numeric(df_raw[col], errors="coerce").dropna()
        b = pd.to_numeric(df_complete[col], errors="coerce").dropna()
        if len(a) < 10 or len(b) < 10:
            rec = {"column": col, "ks_stat": None, "p_value": None, "significant": False, "note": "too few"}
            ks_rows.append(rec)
            print(f"  {col:<24} {'n/a':>10} {'n/a':>12}  skipped")
            continue
        stat, pval = ks_2samp(a.to_numpy(dtype=float), b.to_numpy(dtype=float))
        sig = bool(pval < alpha)
        n_sig += int(sig)
        ks_rows.append(
            {"column": col, "ks_stat": float(stat), "p_value": float(pval), "significant": sig}
        )
        flag = "SHIFT p<0.05" if sig else ""
        print(f"  {col:<24} {stat:10.4f} {pval:12.4g}  {flag}")

    loud = abs(delta_pp) > default_rate_warn_pp or n_sig >= 3
    if loud:
        print(
            "  WARNING: complete-case sample may not represent the full training "
            "population. Causal ATE/CATE should be interpreted with this selection "
            "in mind."
        )
    else:
        print("  No loud representativeness warning (threshold: 2pp default-rate or 3+ KS shifts).")

    report = {
        "n_full": int(len(df_raw)),
        "n_complete": int(len(df_complete)),
        "complete_fraction": float(len(df_complete) / len(df_raw)) if len(df_raw) else None,
        "default_rate_full": p_raw,
        "default_rate_complete": p_cc,
        "default_rate_delta": float(delta_pp),
        "two_proportion_z": z_stat,
        "two_proportion_p": p_z,
        "chi_square": chi2,
        "chi_square_p": p_chi,
        "ks_alpha": alpha,
        "n_significant_ks": int(n_sig),
        "ks_by_column": ks_rows,
        "loud_warning": bool(loud),
    }
    out_path = RESULTS_DIR / f"complete_case_representativeness_{OUTPUT_SUFFIX}.json"
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"  Wrote {out_path.relative_to(PROJECT_ROOT)}")
    return report


def stratified_sample(df: pd.DataFrame, n: int, seed: int = RANDOM_STATE) -> pd.DataFrame:
    n = min(n, len(df))
    if n == len(df):
        return df.copy()
    sampled, _ = train_test_split(
        df, train_size=n, stratify=df[TARGET], random_state=seed
    )
    return sampled.reset_index(drop=True)


def build_scientific_dag(confounders: list[str]) -> nx.DiGraph:
    """22-edge connected + pruned DAG used for GCM falsification.

    Confounders -> both contract terms and default (the original 21 edges).
    Term_Years -> Guarantee_Ratio (maturity-linked guarantee caps).
    Both contract terms -> MIS_Status.
    Four inter-confounder edges retained by causal minimality are added:
      NoEmp, NAICS_Sector_Points, NewExist_Clean -> Log_GrAppv
      UrbanRural -> NAICS_Sector_Points
    UrbanRural -> State_Points is omitted (flagged in the connected run).
    Three edges flagged by causal minimality across runs are removed:
      State_Points -> Term_Years
      NAICS_Sector_Points -> MIS_Status
      NoEmp -> MIS_Status
    """
    g = nx.DiGraph()
    nodes = confounders + [TREATMENT_TERM, TREATMENT_GUAR, TARGET]
    g.add_nodes_from(nodes)
    for x in confounders:
        g.add_edge(x, TREATMENT_TERM)
        g.add_edge(x, TREATMENT_GUAR)
        g.add_edge(x, TARGET)
    g.add_edge(TREATMENT_TERM, TREATMENT_GUAR)
    g.add_edge(TREATMENT_TERM, TARGET)
    g.add_edge(TREATMENT_GUAR, TARGET)
    inter_edges = [
        ("NoEmp", "Log_GrAppv"),
        ("NAICS_Sector_Points", "Log_GrAppv"),
        ("NewExist_Clean", "Log_GrAppv"),
        ("UrbanRural", "NAICS_Sector_Points"),
    ]
    for src, dst in inter_edges:
        if src not in g or dst not in g:
            raise KeyError(f"Inter-confounder edge {src} -> {dst} references a missing node.")
        g.add_edge(src, dst)
    pruned_edges = [
        ("State_Points", "Term_Years"),
        ("NAICS_Sector_Points", "MIS_Status"),
        ("NoEmp", "MIS_Status"),
    ]
    for src, dst in pruned_edges:
        if not g.has_edge(src, dst):
            raise KeyError(f"Edge to prune is missing: {src} -> {dst}")
        g.remove_edge(src, dst)
    if not nx.is_directed_acyclic_graph(g):
        raise RuntimeError("Proposed graph is not a DAG.")
    if g.number_of_nodes() != 9 or g.number_of_edges() != 22:
        raise RuntimeError(
            "Connected-pruned DAG expected 9 nodes and 22 edges; "
            f"got {g.number_of_nodes()} nodes and {g.number_of_edges()} edges."
        )
    print(f"  DAG nodes={g.number_of_nodes()}  edges={g.number_of_edges()}")
    return g


DAG_TITLE = "Causal DAG (Connected + Pruned: 9 Nodes, 22 Edges | GCM p = 0.00)"
DAG_POS = {
    "UrbanRural": (0.0, 1.0),
    "NAICS_Sector_Points": (0.0, 0.35),
    "NoEmp": (0.0, -0.35),
    "NewExist_Clean": (0.0, -1.0),
    "State_Points": (0.0, -1.65),
    "Log_GrAppv": (1.4, 0.0),
    TREATMENT_TERM: (2.8, 0.0),
    TREATMENT_GUAR: (3.9, 0.95),
    TARGET: (5.0, 0.0),
}
DAG_LABELS = {
    TREATMENT_TERM: "Term_Years\n(Treatment)",
    TREATMENT_GUAR: "Guarantee_Ratio\n(Mediator)",
    TARGET: "MIS_Status\n(Outcome: Default)",
}
DAG_PRIMARY_EDGES = {
    (TREATMENT_TERM, TARGET),
    (TREATMENT_TERM, TREATMENT_GUAR),
    (TREATMENT_GUAR, TARGET),
}
DAG_INTER_EDGES = {
    ("NoEmp", "Log_GrAppv"),
    ("NAICS_Sector_Points", "Log_GrAppv"),
    ("NewExist_Clean", "Log_GrAppv"),
    ("UrbanRural", "NAICS_Sector_Points"),
}
# Positive rad bends an edge to the right of its direction of travel.
DAG_EDGE_RAD = {
    ("Log_GrAppv", TARGET): 0.3,
    ("NAICS_Sector_Points", TREATMENT_TERM): -0.12,
    ("NoEmp", TREATMENT_TERM): 0.12,
    ("NoEmp", TREATMENT_GUAR): -0.15,
    ("State_Points", TREATMENT_GUAR): 0.32,
}


def plot_causal_dag(g: nx.DiGraph, png_path: Path, pdf_path: Path) -> None:
    """Layered left-to-right rendering of the causal DAG (PNG at 300 DPI + PDF)."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

    missing = [n for n in g.nodes if n not in DAG_POS]
    if missing:
        raise KeyError(f"No plot position defined for DAG nodes: {missing}")

    role_style = {
        "treatment": dict(face="#2b7bba", text="white", weight="bold"),
        "mediator": dict(face="#e69f00", text="#1a1a1a", weight="bold"),
        "outcome": dict(face="#c0392b", text="white", weight="bold"),
        "covariate": dict(face="#e8eef5", text="#1a1a1a", weight="normal"),
    }
    roles = {TREATMENT_TERM: "treatment", TREATMENT_GUAR: "mediator", TARGET: "outcome"}

    fig, ax = plt.subplots(figsize=(14, 7.5))
    ax.set_xlim(-0.75, 5.75)
    ax.set_ylim(-2.05, 1.4)
    ax.axis("off")

    texts = {}
    for node in g.nodes:
        style = role_style[roles.get(node, "covariate")]
        x, y = DAG_POS[node]
        texts[node] = ax.text(
            x, y, DAG_LABELS.get(node, node),
            ha="center", va="center", fontsize=10.5,
            color=style["text"], fontweight=style["weight"], zorder=4,
        )

    # Size each rounded box from the rendered text extent, in data coordinates,
    # so arrow clipping stays correct at any output DPI.
    renderer = fig.canvas.get_renderer()
    to_data = ax.transData.inverted()
    pad_x, pad_y = 0.09, 0.07
    boxes = {}
    for node, text in texts.items():
        (x0, y0), (x1, y1) = to_data.transform(text.get_window_extent(renderer).get_points())
        style = role_style[roles.get(node, "covariate")]
        box = FancyBboxPatch(
            (x0 - pad_x, y0 - pad_y),
            (x1 - x0) + 2 * pad_x,
            (y1 - y0) + 2 * pad_y,
            boxstyle="round,pad=0,rounding_size=0.06",
            facecolor=style["face"], edgecolor="#1a1a1a", linewidth=1.5, zorder=3,
        )
        ax.add_patch(box)
        boxes[node] = box

    for u, v in g.edges:
        if (u, v) in DAG_PRIMARY_EDGES:
            kw = dict(color="#1a1a1a", linewidth=2.4, alpha=1.0, linestyle="solid", zorder=2.5)
        elif (u, v) in DAG_INTER_EDGES:
            kw = dict(color="#2b7bba", linewidth=1.4, alpha=0.85, linestyle="--", zorder=2)
        else:
            kw = dict(color="#8c96a5", linewidth=1.0, alpha=0.55, linestyle="solid", zorder=1)
        ax.add_patch(
            FancyArrowPatch(
                DAG_POS[u], DAG_POS[v],
                patchA=boxes[u], patchB=boxes[v],
                shrinkA=2, shrinkB=2,
                arrowstyle="-|>", mutation_scale=16,
                connectionstyle=f"arc3,rad={DAG_EDGE_RAD.get((u, v), 0.0)}",
                **kw,
            )
        )

    legend_handles = [
        Patch(facecolor="#2b7bba", edgecolor="#1a1a1a", linewidth=1.5, label="Treatment"),
        Patch(facecolor="#e69f00", edgecolor="#1a1a1a", linewidth=1.5, label="Mediator"),
        Patch(facecolor="#c0392b", edgecolor="#1a1a1a", linewidth=1.5, label="Outcome"),
        Patch(facecolor="#e8eef5", edgecolor="#1a1a1a", linewidth=1.5, label="Observed covariate"),
        Line2D([], [], color="#1a1a1a", linewidth=2.4, label="Causal / mediation path"),
        Line2D([], [], color="#2b7bba", linewidth=1.4, linestyle="--", alpha=0.85,
               label="Inter-confounder edge"),
        Line2D([], [], color="#8c96a5", linewidth=1.0, alpha=0.55,
               label="Confounder → treatment / mediator / outcome"),
    ]
    ax.legend(
        handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.0),
        ncol=4, frameon=False, fontsize=10, handlelength=2.6, columnspacing=1.8,
    )
    ax.set_title(DAG_TITLE, fontsize=14, fontweight="bold", pad=12)

    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)


def graph_to_gml(graph: nx.DiGraph) -> str:
    return "\n".join(nx.generate_gml(graph))


def identification_graph(treatment: str, common_causes: list[str]) -> nx.DiGraph:
    """Backdoor graph: every listed common cause points at treatment and outcome."""
    g = nx.DiGraph()
    g.add_nodes_from(common_causes + [treatment, TARGET])
    for x in common_causes:
        g.add_edge(x, treatment)
        g.add_edge(x, TARGET)
    g.add_edge(treatment, TARGET)
    return g


def tune_nuisance_lgbm(X: pd.DataFrame, y: pd.Series) -> dict:
    """Lightweight RandomizedSearchCV for DML nuisance LGBMRegressor.

    Symmetric MSE objective only. Financial sample weights from trainer_v3
    are never applied to these residualizers.
    """
    global _TUNED_NUISANCE
    if _TUNED_NUISANCE is not None:
        return _TUNED_NUISANCE
    n = min(30_000, len(X))
    if n < len(X):
        Xs, _, ys, _ = train_test_split(
            X, y, train_size=n, stratify=None, random_state=RANDOM_STATE
        )
    else:
        Xs, ys = X, y
    print(f"  Tuning LGBMRegressor nuisance model on {len(Xs):,} rows ...")
    # CRITICAL: Do NOT apply financial sample weights here. DML requires
    # mathematically unbiased nuisance models to compute valid residuals for
    # orthogonalization. Asymmetric business logic belongs in the final policy
    # simulation, not the causal effect estimation.
    search = RandomizedSearchCV(
        LGBMRegressor(**LGBM_KW),
        LGBM_SEARCH,
        n_iter=10,
        cv=2,
        scoring="neg_mean_squared_error",
        n_jobs=1,
        random_state=RANDOM_STATE,
        refit=True,
        verbose=0,
    )
    search.fit(Xs, ys)
    _TUNED_NUISANCE = dict(search.best_params_)
    print(f"  Nuisance best params: {_TUNED_NUISANCE}")
    return _TUNED_NUISANCE


def create_lgbm_regressor(**kwargs) -> SklearnRegressionModel:
    params = dict(
        n_estimators=40,
        max_depth=4,
        num_leaves=15,
        learning_rate=0.05,
        verbosity=-1,
        n_jobs=1,
        random_state=RANDOM_STATE,
    )
    params.update(kwargs)
    params.pop("random_state", None)
    return SklearnRegressionModel(LGBMRegressor(**params, random_state=RANDOM_STATE))


def lgbm_regressor() -> LGBMRegressor:
    params = dict(LGBM_KW)
    if _TUNED_NUISANCE:
        params.update(_TUNED_NUISANCE)
    return LGBMRegressor(**params)


def gcm_independence(X, Y, Z=None):
    """Generalised covariance measure with LightGBM residualizers (continuous GCM)."""
    return generalised_cov_based(
        X,
        Y,
        Z=Z,
        prediction_model_X=create_lgbm_regressor,
        prediction_model_Y=create_lgbm_regressor,
    )


def extract_falsify_stats(result) -> dict:
    """Pull LMC counts / permutation p-value from DoWhy EvaluationResult."""
    payload = {
        "falsifiable": bool(getattr(result, "falsifiable", False)),
        "falsified": bool(getattr(result, "falsified", False)),
        "summary_text": str(result),
        "lmc_violations": None,
        "permutation_pvalue": None,
        "n_lmc_tests": None,
    }
    summary = getattr(result, "summary", None)
    if not isinstance(summary, dict):
        return payload
    lmc = summary.get(FalsifyConst.VALIDATE_LMC, {})
    if isinstance(lmc, dict):
        payload["lmc_violations"] = _maybe_int(lmc.get(FalsifyConst.N_VIOLATIONS))
        payload["n_lmc_tests"] = _maybe_int(lmc.get(FalsifyConst.N_TESTS))
        payload["permutation_pvalue"] = _maybe_float(lmc.get(FalsifyConst.P_VALUE))
    tpa = summary.get(FalsifyConst.VALIDATE_TPA, {})
    if isinstance(tpa, dict) and payload["permutation_pvalue"] is None:
        payload["permutation_pvalue"] = _maybe_float(tpa.get(FalsifyConst.P_VALUE))
    return payload


def _maybe_int(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _maybe_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def serialize_suggestions(result, graph: nx.DiGraph) -> dict:
    """Causal-minimality suggestions (edges the test would prune)."""
    suggestions = getattr(result, "suggestions", None)
    if not suggestions:
        return {"pruned_edges": [], "note": "No causal-minimality suggestions returned."}
    try:
        pruned_graph = apply_suggestions(graph, result)
        pruned = sorted(set(graph.edges()) - set(pruned_graph.edges()))
    except Exception as exc:
        return {"pruned_edges": [], "error": str(exc)}
    return {
        "pruned_edges": [f"{a} -> {b}" for a, b in pruned],
        "n_pruned": len(pruned),
    }


def estimate_dml(df: pd.DataFrame, treatment: str, common_causes: list[str]) -> dict:
    print(f"\n  --- DML  treatment={treatment}  outcome={TARGET} ---")
    g = identification_graph(treatment, common_causes)
    gml = graph_to_gml(g)
    confounders = list(common_causes)
    model = CausalModel(
        data=df,
        treatment=treatment,
        outcome=TARGET,
        graph=gml,
        effect_modifiers=confounders,
    )
    print("  Identifying via backdoor criterion ...")
    estimand = model.identify_effect(proceed_when_unidentifiable=True)
    print(estimand)

    print("  Estimating ATE with backdoor.econml.dml.LinearDML ...")
    estimate = model.estimate_effect(
        estimand,
        method_name="backdoor.econml.dml.LinearDML",
        target_units="ate",
        confidence_intervals=True,
        effect_modifiers=confounders,
        method_params={
            "init_params": {
                "model_y": lgbm_regressor(),
                "model_t": lgbm_regressor(),
                "discrete_treatment": False,
                "cv": 3,
                "random_state": RANDOM_STATE,
            },
            "fit_params": {},
        },
    )
    ate = float(estimate.value)
    ci = None
    try:
        raw_ci = estimate.get_confidence_intervals()
        flat = np.ravel(raw_ci)
        ci = [float(flat[0]), float(flat[1])]
    except Exception:
        try:
            ci = [float(x) for x in np.ravel(estimate.estimator.effect_interval())[:2]]
        except Exception:
            ci = None
    print(f"  ATE ({treatment} -> {TARGET}) = {ate:.6f}")
    if ci:
        print(f"  95% CI = [{ci[0]:.6f}, {ci[1]:.6f}]")
    return {
        "treatment": treatment,
        "outcome": TARGET,
        "common_causes": common_causes,
        "ate": ate,
        "ci95": ci,
        "estimand": str(estimand),
        "estimate": str(estimate),
        "_model": model,
        "_estimand": estimand,
        "_estimate": estimate,
    }


def _refuter_pvalue(ref) -> float | None:
    p = _maybe_float(getattr(ref, "p_value", None))
    if p is not None:
        return p
    inner = getattr(ref, "refutation_result", None)
    if isinstance(inner, dict):
        return _maybe_float(inner.get("p_value"))
    return None


def refute_bundle(model, estimand, estimate) -> dict:
    """Four classical DoWhy refuters. Missing p-values are stored as null."""
    tests = [
        ("random_common_cause", {"method_name": "random_common_cause"}),
        (
            "placebo_treatment_refuter",
            {"method_name": "placebo_treatment_refuter", "placebo_type": "permute"},
        ),
        (
            "data_subset_refuter",
            {"method_name": "data_subset_refuter", "subset_fraction": 0.5},
        ),
        (
            "add_unobserved_common_cause",
            {
                "method_name": "add_unobserved_common_cause",
                "confounders_effect_on_treatment": "linear",
                "confounders_effect_on_outcome": "linear",
                "effect_strength_on_treatment": 0.05,
                "effect_strength_on_outcome": 0.05,
            },
        ),
    ]
    out: dict[str, dict] = {}
    for name, kwargs in tests:
        print(f"    Refuter: {name} ...", flush=True)
        try:
            ref = model.refute_estimate(estimand, estimate, **kwargs)
            rec = {
                "ok": True,
                "new_effect": _maybe_float(getattr(ref, "new_effect", None)),
                "p_value": _refuter_pvalue(ref),
                "text": str(ref),
            }
            print(f"      new_effect={rec['new_effect']}  p={rec['p_value']}")
            out[name] = rec
        except Exception as exc:
            print(f"      FAILED: {exc}")
            out[name] = {"ok": False, "error": str(exc)}
    return out


def json_safe(obj):
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    return str(obj)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--phase1-only",
        action="store_true",
        help="Run only Phase 1 (GCM falsification); skip nuisance tuning, DML, and refutation.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    os.chdir(PROJECT_ROOT)
    print("=" * 78)
    print("Causal validation v3 connected pruned — GCM falsification, LinearDML, refutation suite")
    print("=" * 78)
    print("Creating output directories:")
    ensure_dirs()

    print("\nLoading chronological training split ...")
    df_raw = load_train()
    confounders = resolve_confounders(list(df_raw.columns))
    dag_cols = confounders + [TREATMENT_TERM, TREATMENT_GUAR, TARGET]
    missing_core = [c for c in (TREATMENT_TERM, TREATMENT_GUAR, TARGET) if c not in df_raw.columns]
    if missing_core:
        raise KeyError(f"Required causal columns missing: {missing_core}")

    df = analysis_frame(df_raw, dag_cols)
    check_complete_case_representativeness(df_raw, df, dag_cols, TARGET)
    if args.phase1_only:
        print("\n--phase1-only: skipping nuisance tuning, Phase 2, and Phase 3.")
    else:
        nuisance_x = df[confounders + [TREATMENT_TERM, TREATMENT_GUAR]]
        tune_nuisance_lgbm(nuisance_x, df[TARGET])

    # ------------------------------------------------------------------
    # Phase 1 — GCM graph falsification (10k stratified sample)
    # ------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("PHASE 1  GCM permutation falsification of the proposed DAG")
    print("=" * 78)
    gcm_df = stratified_sample(df, GCM_N)
    print(
        f"  GCM sample n={len(gcm_df):,}  default rate={float(gcm_df[TARGET].mean()):.4f}"
    )
    graph = build_scientific_dag(confounders)
    dag_png = FIGURES_DIR / f"causal_dag_{OUTPUT_SUFFIX}.png"
    dag_pdf = FIGURES_DIR / f"causal_dag_{OUTPUT_SUFFIX}.pdf"
    plot_causal_dag(graph, dag_png, dag_pdf)
    print(f"  Wrote {dag_png.relative_to(PROJECT_ROOT)} and {dag_pdf.relative_to(PROJECT_ROOT)}")

    hist_path = FIGURES_DIR / f"gcm_falsify_histogram_{OUTPUT_SUFFIX}.png"
    print(
        f"  Running falsify_graph (n_permutations={N_PERMUTATIONS}, GCM independence) ..."
    )
    result = falsify_graph(
        graph,
        gcm_df,
        n_permutations=N_PERMUTATIONS,
        suggestions=True,
        independence_test=gcm_independence,
        conditional_independence_test=gcm_independence,
        significance_level=ALPHA,
        plot_histogram=True,
        plot_kwargs={"savepath": str(hist_path), "display": False},
        show_progress_bar=True,
    )
    plt.close("all")
    if hist_path.exists():
        print(f"  Wrote {hist_path.relative_to(PROJECT_ROOT)}")

    stats = extract_falsify_stats(result)
    suggestions = serialize_suggestions(result, graph)
    print("\n  --- GCM falsification summary ---")
    print(stats["summary_text"])
    print(f"  Local Markov Condition violations: {stats['lmc_violations']}")
    print(f"  LMC tests run:                      {stats['n_lmc_tests']}")
    print(f"  Permutation p-value:                {stats['permutation_pvalue']}")
    print(f"  Graph falsifiable (alpha={ALPHA}):   {stats['falsifiable']}")
    print(f"  Graph falsified   (alpha={ALPHA}):   {stats['falsified']}")
    print(f"  Suggested pruned edges: {suggestions.get('pruned_edges') or 'none'}")

    phase2_dml = None
    phase3_refutation = None
    if not args.phase1_only:
        # ------------------------------------------------------------------
        # Phase 2 — DML on the full complete-case training table
        # ------------------------------------------------------------------
        print("\n" + "=" * 78)
        print("PHASE 2  Double Machine Learning (LinearDML) on full training complete cases")
        print("=" * 78)
        print(
            "  Identification note: Guarantee_Ratio is a downstream mediator of Term_Years "
            "(maturity-linked guarantee caps). Model A omits it from the backdoor set to "
            "recover the Total Causal Effect of a term-extension policy. Confounders are "
            "also passed as effect_modifiers so LinearDML estimates HTE (CATE), not a "
            "constant ATE."
        )

        model_a = estimate_dml(
            df,
            treatment=TREATMENT_TERM,
            common_causes=confounders,
        )

        # ------------------------------------------------------------------
        # Phase 3 — refutation suite
        # ------------------------------------------------------------------
        print("\n" + "=" * 78)
        print("PHASE 3  Refutation suite (Term_Years total-effect model)")
        print("=" * 78)
        print("  random_common_cause     -> estimate should stay similar")
        print("  placebo_treatment        -> estimate should collapse toward 0")
        print("  data_subset              -> estimate should stay similar")
        print("  add_unobserved_common_cause -> sensitivity band")

        print("\n  Model A (Term_Years):")
        refute_a = refute_bundle(model_a["_model"], model_a["_estimand"], model_a["_estimate"])
        phase2_dml = {"term_years": json_safe(model_a)}
        phase3_refutation = {"term_years": refute_a}

    report = {
        "target": TARGET,
        "treatments": [TREATMENT_TERM],
        "confounders_requested": CONFOUNDERS,
        "confounders_used": confounders,
        "n_complete_case_train": int(len(df)),
        "n_gcm_sample": int(len(gcm_df)),
        "nuisance_lgbm_params": dict(_TUNED_NUISANCE or {}),
        "alpha": ALPHA,
        "phase1_gcm": {
            **{k: v for k, v in stats.items() if k != "summary_text"},
            "suggestions": suggestions,
            "dag_edges": [f"{a} -> {b}" for a, b in graph.edges()],
        },
        "phase2_dml": phase2_dml,
        "phase3_refutation": phase3_refutation,
    }
    out_path = RESULTS_DIR / f"causal_stability_report_{OUTPUT_SUFFIX}.json"
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(json_safe(report), fh, indent=2)
    print(f"\nWrote {out_path.relative_to(PROJECT_ROOT)}")
    print("=" * 78)
    print("Causal pipeline finished.")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\nCausal pipeline failed: {exc}", file=sys.stderr)
        traceback.print_exc()
        raise SystemExit(1) from exc
