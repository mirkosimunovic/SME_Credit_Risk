"""Causal validation v5 — Guarantee_Ratio as a continuous treatment, no Term.

Loads data/processed/X_train_v5.csv and y_train_v5.csv.
DML nuisance models remain symmetric and unweighted (MSE), unlike trainer_v5.

Changes from causal_inference_v4.py:
  - Term is gone. The treatment is Guarantee_Ratio, kept continuous, and the
    estimand is the effect of a higher guarantee share on default.
  - The DAG is rebuilt around the program rules that set the guarantee:
    loan size (Log_GrAppv), revolving status (RevLine_Flag), the LowDoc
    program, and the approval year. Approval_Year is a node because both the
    guarantee mix and the default rate changed over the sample period.
  - The adjustment set adds RevLine_Flag, LowDoc_Binary and Approval_Year to
    the six v4 confounders.
  - UrbanRural code 0 on a loan approved before 2000 means the field was not
    recorded. Those values are set to missing and the loan leaves the causal
    complete cases. Code 0 from 2000 onward is kept.
  - The DAG was revised after the first v5 test was rejected. Phase 1 therefore
    draws a new stratified sample (seed 2026). The adjustment set is unchanged.
  - Phase 2 identifies the guarantee effect on that same scientific DAG.
    Phase 3 refutes the Phase 2 model, so the estimate and the refuters use
    the tested graph. The script stops if DoWhy returns an adjustment set
    other than the nine variables that point to the guarantee and to default.
  - The unobserved-confounder strength is scaled to the guarantee's own SD.

Phase 1 falsifies the DAG with DoWhy's GCM permutation test. Phase 2 fits
LinearDML on that DAG, with the adjustment variables as effect modifiers.
Phase 3 runs the four refuters on the Phase 2 model.

Artifacts use the v5 suffix and do not overwrite earlier outputs.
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
TREATMENT = "Guarantee_Ratio"
YEAR = "Approval_Year"
REVOLVING = "RevLine_Flag"
LOWDOC = "LowDoc_Binary"

# Adjustment set: the six v4 confounders plus the program and period variables
# that set the guarantee. RevLine_Flag is encoded from RevLineCr on load.
CONFOUNDERS = [
    "Log_GrAppv",
    "NoEmp",
    "NewExist_Clean",
    "State_Points",
    "NAICS_Sector_Points",
    "UrbanRural",
    REVOLVING,
    LOWDOC,
    YEAR,
]

GCM_N = 10_000
N_PERMUTATIONS = 100
ALPHA = 0.05
RANDOM_STATE = 42
OUTPUT_SUFFIX = "v5"
# The first v5 graph was tested on seed 42 and rejected. This revised graph
# is confirmed on a different stratified sample.
GCM_SEED = 2026
URBAN_RECORDED_FROM = 2000

# add_unobserved_common_cause: per standard deviation of the simulated
# confounder, treatment and outcome each move by this share of their own SD.
UNOBSERVED_CONFOUNDER_SD = 0.25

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


def encode_revolving(series: pd.Series) -> pd.Series:
    """RevLineCr -> 1 for a revolving line (Y or T), 0 for N or 0, NaN otherwise.

    Same mapping as the v5 review: Y and T loans carry a 50% guarantee in
    97% of cases, so the flag marks the program, not the borrower's choice.
    """
    token = series.astype(str).str.upper().str.strip()
    out = pd.Series(np.nan, index=series.index, dtype=float)
    out[token.isin(["Y", "T"])] = 1.0
    out[token.isin(["N", "0"])] = 0.0
    return out


def mask_unrecorded_urban_rural(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Treat pre-2000 UrbanRural code 0 as unrecorded.

    Before 2000 the field is almost always 0, and 0 means undefined. From 2000
    the field is populated, so a remaining 0 is kept.
    """
    out = df.copy()
    year = pd.to_numeric(out[YEAR], errors="coerce")
    urban = pd.to_numeric(out["UrbanRural"], errors="coerce")
    unrecorded = (year < URBAN_RECORDED_FROM) & (urban == 0)
    n_unrecorded = int(unrecorded.sum())
    out.loc[unrecorded, "UrbanRural"] = np.nan
    print(
        f"  UrbanRural set to missing: {n_unrecorded:,} loans approved before "
        f"{URBAN_RECORDED_FROM} with code 0"
    )
    return out, n_unrecorded


def load_train() -> pd.DataFrame:
    x_path = PROCESSED_DIR / "X_train_v5.csv"
    y_path = PROCESSED_DIR / "y_train_v5.csv"
    if not x_path.exists() or not y_path.exists():
        raise FileNotFoundError("Run scripts/preprocess_v5.py first (X_train_v5 / y_train_v5).")
    X = pd.read_csv(x_path, low_memory=False)
    y = pd.read_csv(y_path, low_memory=False)
    y = y[TARGET] if TARGET in y.columns else y.iloc[:, 0]
    for col in ("Term", "Term_Years"):
        if col in X.columns:
            raise ValueError(f"v5 causal inputs must not contain {col}.")
    df = X.copy()
    if "RevLineCr" not in df.columns:
        raise KeyError("RevLineCr is required to encode RevLine_Flag.")
    df[REVOLVING] = encode_revolving(df["RevLineCr"])
    df[TARGET] = y.astype(int).to_numpy()
    df, n_unrecorded = mask_unrecorded_urban_rural(df)
    df.attrs["n_urban_rural_marked_missing"] = n_unrecorded
    print(
        f"  Loaded train: {df.shape}  default rate={float(df[TARGET].mean()):.6f}  "
        f"revolving flag missing={int(df[REVOLVING].isna().sum()):,}"
    )
    return df


def resolve_confounders(columns: list[str]) -> list[str]:
    present = [c for c in CONFOUNDERS if c in columns]
    missing = [c for c in CONFOUNDERS if c not in columns]
    if missing:
        raise KeyError(f"Required confounders missing from X_train_v5: {missing}")
    print(f"  Observed confounders used: {present}")
    return present


def analysis_frame(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Numeric subset; drop incomplete rows (no KNN — that belongs in trainer_v5.py)."""
    out = df[cols].apply(pd.to_numeric, errors="coerce")
    n0 = len(out)
    out = out.dropna().reset_index(drop=True)
    print(f"  Complete-case rows for causal DAG: {len(out):,} / {n0:,}")
    if len(out) < 500:
        raise ValueError("Too few complete-case rows to run GCM / DML.")
    return out


def check_complete_case_representativeness(
    df_raw: pd.DataFrame,
    cols: list[str],
    target: str,
    alpha: float = ALPHA,
    default_rate_warn_pp: float = 0.02,
) -> dict:
    """Diagnostic: do the rows dropped for missing values differ from the rows kept?

    The two groups compared are disjoint: complete-case rows vs dropped rows.
    v3 compared the complete cases with the full table that contains them,
    which cannot detect a difference when few rows are dropped.
    """
    print("\n" + "=" * 78)
    print("Complete-case representativeness: kept vs dropped rows (diagnostic — does not abort)")
    print("=" * 78)

    numeric = df_raw[cols].apply(pd.to_numeric, errors="coerce")
    is_complete = numeric.notna().all(axis=1)
    kept, dropped = numeric.loc[is_complete], numeric.loc[~is_complete]
    n_full, n_kept, n_dropped = len(numeric), len(kept), len(dropped)
    kept_y = kept[target].astype(int)
    dropped_y = dropped[target].dropna().astype(int)
    p_full = float(numeric[target].mean())
    p_kept = float(kept_y.mean())
    p_dropped = float(dropped_y.mean()) if len(dropped_y) else float("nan")
    delta_pp = p_dropped - p_kept

    z_stat = p_z = chi2 = p_chi = float("nan")
    if len(dropped_y):
        pooled = float((kept_y.sum() + dropped_y.sum()) / (n_kept + len(dropped_y)))
        se = float(np.sqrt(pooled * (1.0 - pooled) * (1.0 / n_kept + 1.0 / len(dropped_y))))
        if se > 0:
            z_stat = float(delta_pp / se)
            p_z = float(2.0 * norm.sf(abs(z_stat)))
        table = np.array(
            [
                [int(kept_y.sum()), int((kept_y == 0).sum())],
                [int(dropped_y.sum()), int((dropped_y == 0).sum())],
            ]
        )
        try:
            chi2, p_chi, _, _ = chi2_contingency(table)
            chi2, p_chi = float(chi2), float(p_chi)
        except Exception:
            chi2, p_chi = float("nan"), float("nan")

    print(
        f"  Rows  full={n_full:,}  complete={n_kept:,}  dropped={n_dropped:,} "
        f"({n_dropped / n_full:.2%} of the table)"
    )
    print(
        f"  Default rate  complete={p_kept:.4f}  dropped={p_dropped:.4f}  "
        f"delta={delta_pp:+.4f} ({delta_pp * 100:+.2f} pp)  [full table={p_full:.4f}]"
    )
    print(f"  Two-proportion z={z_stat:.3f}  p={p_z:.4g}  |  chi-square={chi2:.3f}  p={p_chi:.4g}")

    ks_rows = []
    n_sig = 0
    print(f"  {'column':<24} {'KS':>10} {'p-value':>12}  flag")
    for col in cols:
        if col == target:
            continue
        a = kept[col]
        b = dropped[col].dropna()  # dropped rows are missing at least one column, not all
        if len(a) < 10 or len(b) < 10:
            rec = {
                "column": col,
                "ks_stat": None,
                "p_value": None,
                "significant": False,
                "n_dropped_nonnull": int(len(b)),
                "note": "too few non-missing values among dropped rows",
            }
            ks_rows.append(rec)
            print(f"  {col:<24} {'n/a':>10} {'n/a':>12}  skipped (n={len(b)})")
            continue
        stat, pval = ks_2samp(a.to_numpy(dtype=float), b.to_numpy(dtype=float))
        sig = bool(pval < alpha)
        n_sig += int(sig)
        ks_rows.append(
            {
                "column": col,
                "ks_stat": float(stat),
                "p_value": float(pval),
                "significant": sig,
                "n_dropped_nonnull": int(len(b)),
            }
        )
        flag = "SHIFT p<0.05" if sig else ""
        print(f"  {col:<24} {stat:10.4f} {pval:12.4g}  {flag}")

    loud = (abs(delta_pp) > default_rate_warn_pp and p_z < alpha) or n_sig >= 3
    if loud:
        print(
            "  WARNING: rows dropped for missing values differ from the complete cases. "
            f"They are {n_dropped / n_full:.2%} of the training table, which bounds how far "
            "this selection can move the causal ATE/CATE."
        )
    else:
        print(
            "  No representativeness warning "
            "(rule: default-rate gap above 2pp at p<0.05, or 3+ KS shifts)."
        )

    report = {
        "comparison": "complete-case rows vs rows dropped for missing values",
        "n_full": int(n_full),
        "n_complete": int(n_kept),
        "n_dropped": int(n_dropped),
        "complete_fraction": float(n_kept / n_full),
        "default_rate_full": p_full,
        "default_rate_complete": p_kept,
        "default_rate_dropped": p_dropped,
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


def gcm_sample(df: pd.DataFrame, n: int, seed: int = GCM_SEED) -> pd.DataFrame:
    """Stratified sample for the GCM test, drawn once from the complete cases."""
    if len(df) <= n:
        return df.reset_index(drop=True)
    sampled, _ = train_test_split(df, train_size=n, stratify=df[TARGET], random_state=seed)
    return sampled.reset_index(drop=True)


def build_scientific_dag(confounders: list[str]) -> nx.DiGraph:
    """v5 DAG: Guarantee_Ratio as treatment, Approval_Year as a node, no Term.

    Every adjustment variable points to the guarantee and to default.
    Program rules add three edges into the guarantee:
      Log_GrAppv -> Guarantee_Ratio     (85% up to $150,000, 75% above)
      RevLine_Flag -> Guarantee_Ratio   (revolving lines carry 50%)
      LowDoc_Binary -> Guarantee_Ratio  (LowDoc cap)
    Approval_Year points to loan size, revolving status, LowDoc, and sector
    mix, because those shares changed over the sample period.
    Borrower and program edges:
      NoEmp, NAICS_Sector_Points, NewExist_Clean, RevLine_Flag -> Log_GrAppv
      NewExist_Clean -> RevLine_Flag, LowDoc_Binary
      UrbanRural -> LowDoc_Binary
      RevLine_Flag -> LowDoc_Binary
    UrbanRural does not point to NAICS_Sector_Points. After pre-2000 code 0
    is treated as missing, sector scores are essentially the same for urban
    and rural loans.
    Guarantee_Ratio -> MIS_Status is the effect under study.
    """
    g = nx.DiGraph()
    nodes = confounders + [TREATMENT, TARGET]
    g.add_nodes_from(nodes)
    for x in confounders:
        g.add_edge(x, TREATMENT)
        g.add_edge(x, TARGET)
    g.add_edge(TREATMENT, TARGET)
    if YEAR in g:
        for dst in ("Log_GrAppv", REVOLVING, LOWDOC, "NAICS_Sector_Points"):
            if dst in g:
                g.add_edge(YEAR, dst)
    inter_edges = [
        ("NoEmp", "Log_GrAppv"),
        ("NAICS_Sector_Points", "Log_GrAppv"),
        ("NewExist_Clean", "Log_GrAppv"),
        (REVOLVING, "Log_GrAppv"),
        ("NewExist_Clean", REVOLVING),
        ("NewExist_Clean", LOWDOC),
        ("UrbanRural", LOWDOC),
        (REVOLVING, LOWDOC),
    ]
    for src, dst in inter_edges:
        if src not in g or dst not in g:
            raise KeyError(f"Inter-confounder edge {src} -> {dst} references a missing node.")
        g.add_edge(src, dst)
    if not nx.is_directed_acyclic_graph(g):
        raise RuntimeError("Proposed graph is not a DAG.")
    # 9 adjustment variables x 2 edges, treatment -> outcome, 4 year edges,
    # 8 edges among borrower, program and loan-size variables.
    expected_nodes, expected_edges = 11, 31
    if g.number_of_nodes() != expected_nodes or g.number_of_edges() != expected_edges:
        raise RuntimeError(
            f"v5 DAG expected {expected_nodes} nodes and {expected_edges} edges; "
            f"got {g.number_of_nodes()} nodes and {g.number_of_edges()} edges."
        )
    print(f"  DAG nodes={g.number_of_nodes()}  edges={g.number_of_edges()}")
    return g


def dag_title(g: nx.DiGraph, p_value: float | None, n_permutations: int = N_PERMUTATIONS) -> str:
    """Figure title carrying the permutation p-value measured in this run.

    A permutation test with N permutations cannot resolve p below 1/N, so a
    result of zero is written as "p < 1/N" rather than "p = 0.00".
    """
    title = (
        f"Causal DAG v5 (Guarantee_Ratio treatment: {g.number_of_nodes()} Nodes, "
        f"{g.number_of_edges()} Edges"
    )
    if p_value is None:
        return title + ")"
    if p_value <= 0:
        return f"{title} | GCM p < {1.0 / n_permutations:g})"
    return f"{title} | GCM p = {p_value:.2f})"


DAG_POS = {
    YEAR: (-1.6, 0.0),
    "UrbanRural": (0.0, 1.3),
    "NAICS_Sector_Points": (0.0, 0.7),
    "NoEmp": (0.0, 0.1),
    "NewExist_Clean": (0.0, -0.5),
    "State_Points": (0.0, -1.1),
    REVOLVING: (0.0, -1.7),
    LOWDOC: (0.0, -2.3),
    "Log_GrAppv": (1.5, 0.0),
    TREATMENT: (3.1, 0.0),
    TARGET: (4.7, 0.0),
}
DAG_LABELS = {
    YEAR: "Approval_Year",
    REVOLVING: "RevLine_Flag",
    LOWDOC: "LowDoc",
    TREATMENT: "Guarantee_Ratio\n(Treatment)",
    TARGET: "MIS_Status\n(Outcome: Default)",
}
DAG_PRIMARY_EDGES = {
    (TREATMENT, TARGET),
}
DAG_INTER_EDGES = {
    ("NoEmp", "Log_GrAppv"),
    ("NAICS_Sector_Points", "Log_GrAppv"),
    ("NewExist_Clean", "Log_GrAppv"),
    (REVOLVING, "Log_GrAppv"),
    ("NewExist_Clean", REVOLVING),
    ("NewExist_Clean", LOWDOC),
    ("UrbanRural", LOWDOC),
    (REVOLVING, LOWDOC),
    (YEAR, "Log_GrAppv"),
    (YEAR, REVOLVING),
    (YEAR, LOWDOC),
    (YEAR, "NAICS_Sector_Points"),
}
# Positive rad bends an edge to the right of its direction of travel.
DAG_EDGE_RAD = {
    ("Log_GrAppv", TARGET): 0.3,
    ("Log_GrAppv", TREATMENT): -0.1,
    (REVOLVING, TREATMENT): -0.2,
    (LOWDOC, TREATMENT): -0.25,
    (YEAR, TARGET): 0.35,
    (YEAR, "NAICS_Sector_Points"): -0.2,
    ("UrbanRural", LOWDOC): 0.45,
    ("NewExist_Clean", LOWDOC): 0.25,
    ("NewExist_Clean", REVOLVING): -0.2,
    (REVOLVING, "Log_GrAppv"): -0.15,
}


def plot_causal_dag(g: nx.DiGraph, png_path: Path, pdf_path: Path, title: str) -> None:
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
    roles = {TREATMENT: "treatment", TARGET: "outcome"}

    fig, ax = plt.subplots(figsize=(14, 8.5))
    ax.set_xlim(-2.4, 5.5)
    ax.set_ylim(-2.7, 1.7)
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
        Patch(facecolor="#c0392b", edgecolor="#1a1a1a", linewidth=1.5, label="Outcome"),
        Patch(facecolor="#e8eef5", edgecolor="#1a1a1a", linewidth=1.5, label="Observed covariate"),
        Line2D([], [], color="#1a1a1a", linewidth=2.4, label="Guarantee → default"),
        Line2D([], [], color="#2b7bba", linewidth=1.4, linestyle="--", alpha=0.85,
               label="Program, period and loan-size edges"),
        Line2D([], [], color="#8c96a5", linewidth=1.0, alpha=0.55,
               label="Covariate → guarantee / default"),
    ]
    ax.legend(
        handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.0),
        ncol=4, frameon=False, fontsize=10, handlelength=2.6, columnspacing=1.8,
    )
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)

    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)


def graph_to_gml(graph: nx.DiGraph) -> str:
    return "\n".join(nx.generate_gml(graph))


def backdoor_variables(estimand) -> list[str]:
    """Adjustment variables DoWhy identified from the graph."""
    getter = getattr(estimand, "get_backdoor_variables", None)
    found = getter() if callable(getter) else None
    if not found:
        found = getattr(estimand, "backdoor_variables", None)
    if not found and isinstance(getattr(estimand, "estimands", None), dict):
        backdoor = estimand.estimands.get("backdoor") or {}
        if isinstance(backdoor, dict):
            found = backdoor.get("backdoor_variables")
    if not found:
        raise RuntimeError("DoWhy did not return a backdoor adjustment set.")
    return [str(v) for v in found]


def require_adjustment_set(estimand, expected: list[str]) -> list[str]:
    """Keep the estimate on the nine DAG confounders, or stop."""
    found = backdoor_variables(estimand)
    if set(found) != set(expected):
        raise RuntimeError(
            "The tested DAG identified a different adjustment set. "
            f"Expected {sorted(expected)}; DoWhy returned {sorted(found)}."
        )
    print("  Backdoor adjustment set from the tested DAG: " + ", ".join(expected))
    return list(expected)


def tune_nuisance_lgbm(X: pd.DataFrame, y: pd.Series) -> dict:
    """Lightweight RandomizedSearchCV for DML nuisance LGBMRegressor.

    Symmetric MSE objective only. Financial sample weights from trainer_v5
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
        # DoWhy stores the given DAG's count under GIVEN_VIOLATIONS. N_VIOLATIONS
        # exists only in the per-graph intermediate results, so v3 always read None.
        payload["lmc_violations"] = _maybe_int(lmc.get(FalsifyConst.GIVEN_VIOLATIONS))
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


def unwrap_econml(estimate):
    """The fitted EconML estimator behind a DoWhy CausalEstimate."""
    wrapper = getattr(estimate, "estimator", None)
    for obj in (
        getattr(estimate, "_estimator_object", None),
        getattr(wrapper, "estimator", None),
        wrapper,
    ):
        if obj is not None and hasattr(obj, "ate_interval"):
            return obj
    raise AttributeError("Could not find the EconML estimator on the DoWhy estimate.")


def ate_confidence_interval(
    estimate, X: pd.DataFrame, ate: float, alpha: float = ALPHA
) -> list[float] | None:
    """Confidence interval for the ATE, i.e. the mean CATE over the rows of `X`.

    v3 took the first two numbers of DoWhy's per-loan interval array, which are
    the lower bounds for loans 0 and 1. EconML's ate_interval is the interval
    for the average itself.
    """
    est = unwrap_econml(estimate)
    X_arr = X.to_numpy(dtype=float)
    ate_econml = float(np.ravel(est.ate(X=X_arr, T0=0, T1=1))[0])
    if not np.isclose(ate_econml, ate, rtol=1e-6, atol=1e-9):
        # The interval must belong to the reported point estimate. A mismatch
        # means X is not in the column order the estimator was fitted with.
        print(
            f"  WARNING: EconML ATE {ate_econml:.6f} != DoWhy ATE {ate:.6f}; "
            "no confidence interval reported."
        )
        return None
    lo, hi = est.ate_interval(X=X_arr, T0=0, T1=1, alpha=alpha)
    return [float(np.ravel(lo)[0]), float(np.ravel(hi)[0])]


def estimate_dml(
    df: pd.DataFrame,
    treatment: str,
    common_causes: list[str],
    graph: nx.DiGraph,
) -> dict:
    print(f"\n  --- DML  treatment={treatment}  outcome={TARGET} ---")
    print(
        f"  Identification graph: tested scientific DAG, "
        f"{graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges"
    )
    gml = graph_to_gml(graph)
    model = CausalModel(
        data=df,
        treatment=treatment,
        outcome=TARGET,
        graph=gml,
        effect_modifiers=list(common_causes),
    )
    print("  Identifying via backdoor criterion ...")
    estimand = model.identify_effect(proceed_when_unidentifiable=True)
    print(estimand)
    confounders = require_adjustment_set(estimand, list(common_causes))

    print("  Estimating ATE with backdoor.econml.dml.LinearDML ...")
    estimate = model.estimate_effect(
        estimand,
        method_name="backdoor.econml.dml.LinearDML",
        target_units="ate",
        confidence_intervals=False,  # DoWhy's intervals are per loan; the ATE CI is taken below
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
    ci = ate_confidence_interval(estimate, df[confounders], ate)
    print(f"  ATE ({treatment} -> {TARGET}) = {ate:.6f}")
    if ci:
        print(f"  95% CI for the ATE = [{ci[0]:.6f}, {ci[1]:.6f}]")
    return {
        "treatment": treatment,
        "outcome": TARGET,
        "common_causes": confounders,
        "identification_graph": "scientific DAG tested in Phase 1",
        "ate": ate,
        "ci95": ci,
        "ci95_source": "EconML LinearDML.ate_interval (mean CATE over the training rows)",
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


def refute_bundle(model, estimand, estimate, strength_t: float, strength_y: float) -> dict:
    """Four classical DoWhy refuters. Missing p-values are stored as null.

    `strength_t` / `strength_y` are how far one standard deviation of the
    simulated unobserved confounder moves the treatment (in years) and the
    outcome (in default probability).
    """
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
                "effect_strength_on_treatment": strength_t,
                "effect_strength_on_outcome": strength_y,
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
    print("Causal validation v5 — Guarantee_Ratio treatment, GCM, LinearDML, refutation")
    print("=" * 78)
    print("Creating output directories:")
    ensure_dirs()

    print("\nLoading chronological training split ...")
    df_raw = load_train()
    confounders = resolve_confounders(list(df_raw.columns))
    dag_cols = confounders + [TREATMENT, TARGET]
    missing_core = [c for c in (TREATMENT, TARGET) if c not in df_raw.columns]
    if missing_core:
        raise KeyError(f"Required causal columns missing: {missing_core}")

    df = analysis_frame(df_raw, dag_cols)
    check_complete_case_representativeness(df_raw, dag_cols, TARGET)
    if args.phase1_only:
        print("\n--phase1-only: skipping nuisance tuning, Phase 2, and Phase 3.")
    else:
        nuisance_x = df[confounders + [TREATMENT]]
        tune_nuisance_lgbm(nuisance_x, df[TARGET])

    # ------------------------------------------------------------------
    # Phase 1 — GCM graph falsification (10k stratified sample)
    # ------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("PHASE 1  GCM permutation falsification of the proposed DAG")
    print("=" * 78)
    gcm_df = gcm_sample(df, GCM_N)
    print(
        f"  GCM sample n={len(gcm_df):,}  default rate={float(gcm_df[TARGET].mean()):.4f}  "
        f"(seed={GCM_SEED}; revised DAG, sample drawn after the first v5 test)"
    )
    graph = build_scientific_dag(confounders)
    print(f"  Treatment node: {TREATMENT} (continuous)")
    print(f"  Approval_Year in DAG: {YEAR in graph}")
    print(f"  Term in DAG: {'Term' in graph or 'Term_Years' in graph}")
    print("  DAG nodes: " + ", ".join(graph.nodes()))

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

    # Drawn after the test so the title carries this run's p-value.
    dag_png = FIGURES_DIR / f"causal_dag_{OUTPUT_SUFFIX}.png"
    dag_pdf = FIGURES_DIR / f"causal_dag_{OUTPUT_SUFFIX}.pdf"
    plot_causal_dag(graph, dag_png, dag_pdf, dag_title(graph, stats["permutation_pvalue"]))
    print(f"  Wrote {dag_png.relative_to(PROJECT_ROOT)} and {dag_pdf.relative_to(PROJECT_ROOT)}")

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
            "  Identification note: Guarantee_Ratio is the treatment. The effect is "
            "identified on the same scientific DAG tested in Phase 1. The backdoor set "
            "is the nine adjustment variables, including Approval_Year, RevLine_Flag and "
            "LowDoc_Binary. Term is not used. The treatment is continuous, and the effect "
            "is reported per unit of guarantee share (1.0 = the whole loan). Adjustment "
            "variables are also effect_modifiers, so LinearDML estimates HTE (CATE)."
        )

        model_a = estimate_dml(
            df,
            treatment=TREATMENT,
            common_causes=confounders,
            graph=graph,
        )

        # ------------------------------------------------------------------
        # Phase 3 — refutation suite
        # ------------------------------------------------------------------
        print("\n" + "=" * 78)
        print("PHASE 3  Refutation suite (Guarantee_Ratio effect model)")
        print("=" * 78)
        print("  random_common_cause     -> estimate should stay similar")
        print("  placebo_treatment        -> estimate should collapse toward 0")
        print("  data_subset              -> estimate should stay similar")
        strength_t = UNOBSERVED_CONFOUNDER_SD * float(df[TREATMENT].std())
        strength_y = UNOBSERVED_CONFOUNDER_SD * float(df[TARGET].std())
        print(
            f"  add_unobserved_common_cause -> a confounder worth {UNOBSERVED_CONFOUNDER_SD} SD "
            f"of treatment and outcome ({strength_t:.4f} of guarantee share, "
            f"{strength_y:.3f} of default probability)"
        )

        print("\n  Guarantee_Ratio model:")
        refute_a = refute_bundle(
            model_a["_model"], model_a["_estimand"], model_a["_estimate"], strength_t, strength_y
        )
        phase2_dml = {"guarantee_ratio": json_safe(model_a)}
        phase3_refutation = {
            "guarantee_ratio": refute_a,
            "unobserved_confounder_strength": {
                "sd_share": UNOBSERVED_CONFOUNDER_SD,
                "effect_strength_on_treatment": strength_t,
                "effect_strength_on_outcome": strength_y,
            },
        }

    report = {
        "target": TARGET,
        "treatments": [TREATMENT],
        "treatment_scale": "Guarantee_Ratio in [0, 1]; effect per unit of guarantee share",
        "term_used": False,
        "confounders_requested": CONFOUNDERS,
        "confounders_used": confounders,
        "n_complete_case_train": int(len(df)),
        "n_urban_rural_marked_missing": int(df_raw.attrs.get("n_urban_rural_marked_missing", 0)),
        "urban_rural_rule": (
            "UrbanRural code 0 on a loan approved before 2000 is missing; "
            "code 0 from 2000 onward is kept"
        ),
        "n_gcm_sample": int(len(gcm_df)),
        "gcm_sample": {
            "role": "confirmation sample for the revised DAG",
            "seed": GCM_SEED,
        },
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
