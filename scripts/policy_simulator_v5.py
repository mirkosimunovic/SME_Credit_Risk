"""OOT policy simulator v5: calibrated champion vs LinearDML guarantee CATE.

Bridges trainer_v5.py (isotonic-calibrated champion, selected on CV) and the
LinearDML model of causal_inference_v5.py (Guarantee_Ratio as a continuous
treatment; Approval_Year, RevLine_Flag and LowDoc_Binary in the adjustment set).

Intervention: raise Guarantee_Ratio by 0.10, capped at 1.0, for baseline-rejected
OOT loans (P_base >= 0.50). Portfolio value uses discounted economic NPV
(Xu, Kou, & Ergu 2025 / Stein 2005 parameters).

Changes from v4:
  - Term is not used. Every loan is valued at the same fixed horizon, and NPV
    is reported at 5, 7 and 10 years. The horizon enters only the performing
    margin. Default loss does not depend on the horizon.
  - The treatment is Guarantee_Ratio. Raising it has two separate effects,
    both reported: a mechanical fall in default loss, because the bank's
    unsecured share shrinks, and any change in default probability.
  - Approval_Year is dropped before the champion scores a loan. RevLine_Flag
    is encoded from RevLineCr for the causal step only.
  - LinearDML uses the same UrbanRural rule as causal_inference_v5.py:
    code 0 on a loan approved before 2000 is missing. The champion still
    scores the recorded UrbanRural value.
  - LinearDML identifies the guarantee effect on the same scientific DAG
    tested by causal_inference_v5.py.
  - The policy report saves the average change in default probability on the
    loans whose guarantee was raised, for both the naive re-score and the
    causal CATE.
  - The same fitted LinearDML model is scored on every out-of-time loan with
    a complete adjustment set. The report gives the average effect for all
    those loans, for baseline approvals, and for baseline rejects.
  - The same OOT probability correction, cross-fitted in 2 parts, is kept.
  - The uplift bootstrap redraws the LinearDML CATE coefficients and resamples
    loans. It is reported at each horizon.

Artifacts use the v5 suffix and do not overwrite earlier outputs.
"""

from __future__ import annotations

import json
import os
import pickle
import sys
import traceback
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from causal_inference_v5 import build_scientific_dag, graph_to_gml, require_adjustment_set
from dowhy import CausalModel
from fknni import FastKNNImputer
from lightgbm import LGBMRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "outputs" / "results"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
ARTIFACTS_DIR = PROJECT_ROOT / "models" / "artifacts"

TARGET = "MIS_Status"
TREATMENT = "Guarantee_Ratio"
YEAR = "Approval_Year"
REVOLVING = "RevLine_Flag"
LOWDOC = "LowDoc_Binary"
APPROVE_CUT = 0.50
GUARANTEE_DELTA = 0.10
GUARANTEE_CAP = 1.0
P_CLIP = 1e-5
BOOTSTRAP_ITERS = 1_000
RANDOM_STATE = 42
# One horizon for every loan. Recorded Term, an average Term and a kNN Term
# are not used.
HORIZONS_YEARS = (5.0, 7.0, 10.0)
RECALIBRATION_FOLDS = 2

# Xu, Kou, & Ergu (2025) / Stein (2005) NPV parameters
NET_INTEREST_MARGIN = 0.02
UNDERWRITING_FEE = 0.005
WORKOUT_FEE = 0.02
LGD = 0.35
RISK_FREE_RATE = 0.04

# Same adjustment set as causal_inference_v5.py. RevLine_Flag is encoded on load.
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

URBAN_RECORDED_FROM = 2000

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
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def encode_revolving(series: pd.Series) -> pd.Series:
    """RevLineCr -> 1 for a revolving line (Y or T), 0 for N or 0, NaN otherwise."""
    token = series.astype(str).str.upper().str.strip()
    out = pd.Series(np.nan, index=series.index, dtype=float)
    out[token.isin(["Y", "T"])] = 1.0
    out[token.isin(["N", "0"])] = 0.0
    return out


def load_xy(split: str) -> tuple[pd.DataFrame, pd.Series]:
    x_path = PROCESSED_DIR / f"X_{split}_v5.csv"
    y_path = PROCESSED_DIR / f"y_{split}_v5.csv"
    if not x_path.exists() or not y_path.exists():
        raise FileNotFoundError(
            f"Missing {split} v5 split. Run scripts/preprocess_v5.py first."
        )
    X = pd.read_csv(x_path, low_memory=False)
    y = pd.read_csv(y_path, low_memory=False)
    y = y[TARGET] if TARGET in y.columns else y.iloc[:, 0]
    y = y.astype(int)
    if len(X) != len(y):
        raise ValueError(f"{split}: X/y length mismatch.")
    for col in ("Term", "Term_Years"):
        if col in X.columns:
            raise ValueError(f"{split}: v5 policy inputs must not contain {col}.")
    if YEAR not in X.columns:
        raise KeyError(f"{split}: Approval_Year is required for the causal adjustment set.")
    if "RevLineCr" not in X.columns:
        raise KeyError(f"{split}: RevLineCr is required to encode RevLine_Flag.")
    X = X.copy()
    X[REVOLVING] = encode_revolving(X["RevLineCr"])
    print(f"  Loaded {split}: X={X.shape}  default rate={float(y.mean()):.6f}")
    return X, y


def champion_features(X: pd.DataFrame) -> pd.DataFrame:
    """Drop columns the champion never saw: Approval_Year and the encoded flag."""
    return X.drop(columns=[c for c in (YEAR, REVOLVING) if c in X.columns])


# ---------------------------------------------------------------------------
# Frozen trainer_v5 imputer (pickle namespace remap)
# ---------------------------------------------------------------------------
def _to_numpy(frame: pd.DataFrame) -> np.ndarray:
    return frame.to_numpy(dtype=np.float64, copy=True)


def encode_with_mapping(
    X: pd.DataFrame, encodings: dict, feature_columns: list[str]
) -> pd.DataFrame:
    out = pd.DataFrame(index=X.index)
    for col in feature_columns:
        if col not in X.columns:
            out[col] = np.nan
            continue
        series = X[col]
        if col in encodings:
            tokens = series.where(series.notna(), np.nan).astype("string")
            out[col] = tokens.map(encodings[col]).astype(float)
        else:
            out[col] = pd.to_numeric(series, errors="coerce")
    return out


def impute_from_reference(
    X_ref_imp: pd.DataFrame,
    X_apply_enc: pd.DataFrame,
    knn_stats: dict | None = None,
) -> pd.DataFrame:
    n_ref = len(X_ref_imp)
    X_apply_aligned = X_apply_enc.reindex(columns=list(X_ref_imp.columns))
    ref_s = _apply_knn_scale(X_ref_imp, knn_stats, invert=False)
    apply_s = _apply_knn_scale(X_apply_aligned, knn_stats, invert=False)
    stacked = np.vstack([_to_numpy(ref_s), _to_numpy(apply_s)])
    print(
        f"    FastKNNImputer.fit_transform on stacked reference+apply "
        f"({stacked.shape[0]:,} rows) ...",
        flush=True,
    )
    imputed = FastKNNImputer(n_neighbors=5, strategy="mean").fit_transform(stacked)
    if hasattr(imputed, "get"):
        imputed = imputed.get()
    stacked_imp = np.asarray(imputed, dtype=np.float64)
    apply_imp = pd.DataFrame(
        stacked_imp[n_ref:],
        columns=X_ref_imp.columns,
        index=X_apply_enc.index,
    )
    return _apply_knn_scale(apply_imp, knn_stats, invert=True)


def _apply_knn_scale(X: pd.DataFrame, stats: dict | None, invert: bool = False) -> pd.DataFrame:
    if not stats or not stats.get("cols"):
        return X.copy()
    out = X.copy()
    for col in stats["cols"]:
        if col not in out.columns:
            continue
        mu = float(stats["mean"][col])
        sd = float(stats["scale"][col])
        vals = pd.to_numeric(out[col], errors="coerce").to_numpy(dtype=float)
        out[col] = vals * sd + mu if invert else (vals - mu) / sd
    return out


MISSING_CAT = "__MISSING__"


def _as_cat_tokens(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        num = pd.to_numeric(series, errors="coerce")
        out = pd.Series(pd.NA, index=series.index, dtype="string")
        ok = num.notna()
        if ok.any():
            vals = num.loc[ok].to_numpy(dtype=float)
            rounded = np.rint(vals)
            whole = np.isclose(vals, rounded, equal_nan=False)
            tokens = np.where(whole, rounded.astype(np.int64).astype(str), np.array([f"{v:.6g}" for v in vals]))
            out.loc[ok] = tokens
        return out
    tokens = series.where(series.notna(), np.nan).astype("string").str.strip()
    return tokens.replace({"": pd.NA, "<NA>": pd.NA, "nan": pd.NA, "None": pd.NA, "NaN": pd.NA})


def apply_category_columns(X: pd.DataFrame, cat_cols: list[str], modes: dict[str, str]) -> pd.DataFrame:
    out = pd.DataFrame(index=X.index)
    for col in cat_cols:
        if col not in X.columns:
            out[col] = modes.get(col, MISSING_CAT)
            continue
        tokens = _as_cat_tokens(X[col])
        out[col] = tokens.fillna(modes.get(col, MISSING_CAT)).astype(str)
    return out


def prepare_catboost_frame(X_raw, X_numeric, cat_cols, modes) -> pd.DataFrame:
    out = X_numeric.copy()
    if not cat_cols:
        return out
    cat_frame = apply_category_columns(X_raw.reindex(index=X_numeric.index), cat_cols, modes)
    for col in cat_cols:
        out[col] = cat_frame[col].astype(str)
    return out


class StackedFastKNNImputer:
    def __init__(self, n_neighbors: int = 5, strategy: str = "mean"):
        self.n_neighbors = n_neighbors
        self.strategy = strategy
        self.reference_: pd.DataFrame | None = None
        self.encodings_: dict = {}
        self.feature_columns_: list[str] = []
        self.knn_scale_stats_: dict | None = None
        self.cat_columns_: list[str] = []
        self.cat_modes_: dict = {}

    def transform(self, X_raw: pd.DataFrame) -> pd.DataFrame:
        if self.reference_ is None:
            raise RuntimeError("StackedFastKNNImputer has no training reference.")
        X_enc = encode_with_mapping(X_raw, self.encodings_, self.feature_columns_)
        return impute_from_reference(self.reference_, X_enc, getattr(self, "knn_scale_stats_", None))


class CloneSafeCatBoostClassifier(CatBoostClassifier):
    """Same class as trainer_v5.py so joblib can unpickle the calibrated champion."""

    def __init__(self, cat_feature_names=None, **kwargs):
        kwargs.pop("cat_features", None)
        super().__init__(**kwargs)
        self.cat_feature_names = cat_feature_names

    def get_params(self, deep=True):
        params = super().get_params(deep=deep)
        params.pop("cat_features", None)
        params["cat_feature_names"] = self.cat_feature_names
        return params

    def set_params(self, **params):
        if "cat_feature_names" in params:
            self.cat_feature_names = params.pop("cat_feature_names")
        params.pop("cat_features", None)
        super().set_params(**params)
        return self

    def fit(self, X, y=None, **kwargs):
        names = self.cat_feature_names
        if names:
            kwargs.setdefault("cat_features", list(names))
        return super().fit(X, y, **kwargs)


def _register_imputer_for_unpickle() -> None:
    this = sys.modules[__name__]
    for name in (
        "trainer_v5",
        "scripts.trainer_v5",
        "__main__",
    ):
        sys.modules.setdefault(name, this)
        mod = sys.modules[name]
        setattr(mod, "StackedFastKNNImputer", StackedFastKNNImputer)
        setattr(mod, "CloneSafeCatBoostClassifier", CloneSafeCatBoostClassifier)


def _remap_unpickler(path: Path):
    class _RemapUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if name == "StackedFastKNNImputer":
                return StackedFastKNNImputer
            if name == "CloneSafeCatBoostClassifier":
                return CloneSafeCatBoostClassifier
            return super().find_class(module, name)

    with open(path, "rb") as fh:
        return _RemapUnpickler(fh).load()


def load_imputer(path: Path) -> StackedFastKNNImputer:
    _register_imputer_for_unpickle()
    try:
        obj = joblib.load(path)
    except Exception as exc:
        print(f"  joblib.load failed ({exc}); retrying with class remap ...")
        obj = _remap_unpickler(path)
    if not hasattr(obj, "reference_") or obj.reference_ is None:
        raise RuntimeError(f"{path} did not contain a fitted StackedFastKNNImputer.")
    return obj


def load_calibrated_champion(path: Path):
    """Load CalibratedClassifierCV; remap CloneSafeCatBoostClassifier if needed."""
    _register_imputer_for_unpickle()
    try:
        return joblib.load(path)
    except Exception as exc:
        print(f"  joblib.load champion failed ({exc}); retrying with class remap ...")
        return _remap_unpickler(path)


def apply_frozen_scaler(X_imp: pd.DataFrame, scaler) -> pd.DataFrame:
    X_out = X_imp.copy()
    if hasattr(scaler, "feature_names_in_"):
        cols = [c for c in scaler.feature_names_in_ if c in X_out.columns]
    else:
        cols = []
    if cols:
        X_out[cols] = scaler.transform(X_out[cols])
    return X_out


def transform_for_champion(X_raw: pd.DataFrame, imputer, scaler, meta: dict) -> pd.DataFrame:
    X_feat = champion_features(X_raw)
    X_num = apply_frozen_scaler(imputer.transform(X_feat), scaler)
    if str(meta.get("model")) != "CatBoost":
        return X_num
    cat_cols = list(getattr(imputer, "cat_columns_", None) or meta.get("cat_features") or [])
    cat_modes = dict(getattr(imputer, "cat_modes_", None) or {})
    return prepare_catboost_frame(X_feat, X_num, cat_cols, cat_modes)


# ---------------------------------------------------------------------------
# Cashflows. Horizon is one number for every loan. Guarantee enters default loss.
# ---------------------------------------------------------------------------
def clip_p(p) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float), P_CLIP, 1.0 - P_CLIP)


def principal_amount(X: pd.DataFrame) -> np.ndarray:
    if "GrAppv" in X.columns:
        g = pd.to_numeric(X["GrAppv"], errors="coerce").to_numpy(dtype=float)
    elif "Log_GrAppv" in X.columns:
        g = np.expm1(pd.to_numeric(X["Log_GrAppv"], errors="coerce").to_numpy(dtype=float))
    else:
        raise KeyError("Need GrAppv or Log_GrAppv.")
    return np.where(np.isfinite(g) & (g > 0), g, 0.0)


def guarantee_ratio(X: pd.DataFrame) -> np.ndarray:
    g = pd.to_numeric(X[TREATMENT], errors="coerce").to_numpy(dtype=float)
    return g


def raised_guarantee(guar: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Raise each finite guarantee by GUARANTEE_DELTA, capped at GUARANTEE_CAP.

    Returns (new guarantee, actual increase). A missing guarantee is left missing
    and its increase is 0.
    """
    guar = np.asarray(guar, dtype=float)
    finite = np.isfinite(guar)
    raised = guar.copy()
    raised[finite] = np.minimum(guar[finite] + GUARANTEE_DELTA, GUARANTEE_CAP)
    delta = np.zeros(len(guar), dtype=float)
    delta[finite] = raised[finite] - guar[finite]
    return raised, delta


def npv_components(
    principal: np.ndarray,
    horizon_years: float,
    guarantee_ratio: np.ndarray,
    net_interest_margin: float = NET_INTEREST_MARGIN,
    underwriting_fee: float = UNDERWRITING_FEE,
    workout_fee: float = WORKOUT_FEE,
    lgd: float = LGD,
    risk_free_rate: float = RISK_FREE_RATE,
) -> tuple[np.ndarray, np.ndarray]:
    """Per originated loan: (NPV if it performs, NPV loss if it defaults).

    horizon_years is one fixed horizon for every loan. Default loss depends on
    the guarantee and not on the horizon.
    """
    principal = np.asarray(principal, dtype=float)
    guar = np.asarray(guarantee_ratio, dtype=float)
    guar = np.where(np.isfinite(guar), np.clip(guar, 0.0, 1.0), 0.0)
    horizon = float(horizon_years)
    if horizon <= 0:
        raise ValueError(f"Horizon must be positive, got {horizon_years}.")

    if risk_free_rate > 0:
        pv_annuity_factor = (1.0 - (1.0 + risk_free_rate) ** (-horizon)) / risk_free_rate
    else:
        pv_annuity_factor = horizon
    npv_performing = principal * (net_interest_margin * pv_annuity_factor + underwriting_fee)
    unsecured_principal = principal * (1.0 - guar)
    npv_default_loss = (
        (unsecured_principal * lgd + principal * workout_fee) / (1.0 + risk_free_rate)
    ) - (principal * underwriting_fee)
    return npv_performing, npv_default_loss


def expected_value_npv(p, principal, horizon_years, guarantee_ratio, **npv_kwargs) -> np.ndarray:
    """NPV economic profit per originated loan.

    EV_i = (1 - p_i) * NPV_performing_i - p_i * NPV_default_loss_i
    """
    p = clip_p(p)
    npv_performing, npv_default_loss = npv_components(
        principal, horizon_years, guarantee_ratio, **npv_kwargs
    )
    return (1.0 - p) * npv_performing - p * npv_default_loss


def realized_value_npv(defaulted, principal, horizon_years, guarantee_ratio, **npv_kwargs) -> np.ndarray:
    """The same NPV per originated loan, using the observed outcome instead of p."""
    npv_performing, npv_default_loss = npv_components(
        principal, horizon_years, guarantee_ratio, **npv_kwargs
    )
    return np.where(np.asarray(defaulted) == 1, -npv_default_loss, npv_performing)


def fit_recalibration(y: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, list[IsotonicRegression]]:
    """Cross-fitted isotonic correction of the champion's probabilities on OOT."""
    fold_of = np.empty(len(p), dtype=int)
    maps: list[IsotonicRegression] = []
    splitter = StratifiedKFold(
        n_splits=RECALIBRATION_FOLDS, shuffle=True, random_state=RANDOM_STATE
    )
    for k, (fit_rows, apply_rows) in enumerate(splitter.split(p.reshape(-1, 1), y)):
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso.fit(p[fit_rows], y[fit_rows])
        maps.append(iso)
        fold_of[apply_rows] = k
    return fold_of, maps


def apply_recalibration(
    p: np.ndarray, fold_of: np.ndarray, maps: list[IsotonicRegression]
) -> np.ndarray:
    """Correct champion probabilities, each loan with the map of its own part."""
    out = np.empty(len(p), dtype=float)
    for k, iso in enumerate(maps):
        rows = fold_of == k
        out[rows] = iso.predict(p[rows])
    return clip_p(out)


def calibration_report(y, p, n_bins: int = 10) -> dict:
    """How well a set of probabilities matches the OOT outcomes."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)

    def group(mask: np.ndarray) -> dict:
        if not mask.any():
            return {"n": 0, "mean_predicted": None, "observed_default_rate": None}
        return {
            "n": int(mask.sum()),
            "mean_predicted": float(p[mask].mean()),
            "observed_default_rate": float(y[mask].mean()),
        }

    bins = []
    ece = 0.0
    for chunk in np.array_split(np.argsort(p, kind="mergesort"), n_bins):
        if len(chunk) == 0:
            continue
        mask = np.zeros(len(p), dtype=bool)
        mask[chunk] = True
        rec = group(mask)
        ece += rec["n"] / len(p) * abs(rec["mean_predicted"] - rec["observed_default_rate"])
        bins.append(rec)
    approved = p < APPROVE_CUT
    return {
        "auc_roc": float(roc_auc_score(y, p)),
        "brier": float(np.mean((p - y) ** 2)),
        "mean_predicted": float(p.mean()),
        "observed_default_rate": float(y.mean()),
        "expected_calibration_error": float(ece),
        "approved": group(approved),
        "rejected": group(~approved),
        "bins": bins,
    }


def portfolio_from_proba(p, principal, horizon_years, guar) -> tuple[np.ndarray, np.ndarray]:
    """Approve if p < 0.50. Returns (approved_mask, per-loan NPV EV with rejects = 0)."""
    p = clip_p(p)
    approved = p < APPROVE_CUT
    ev = expected_value_npv(p, principal, horizon_years, guar)
    ev = np.where(approved, ev, 0.0)
    return approved, ev


def delta_p_summary(delta_p: np.ndarray) -> dict:
    """Average and spread of a probability change on the intervened loans."""
    values = np.asarray(delta_p, dtype=float)
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p05": float(np.percentile(values, 5)),
        "p95": float(np.percentile(values, 95)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "n_increasing_default_probability": int((values > 0).sum()),
        "n_decreasing_default_probability": int((values < 0).sum()),
    }


def cate_group_summary(unit_effect: np.ndarray, training_ate: float) -> dict:
    """Average LinearDML effect per unit of guarantee share."""
    values = np.asarray(unit_effect, dtype=float)
    if len(values) == 0:
        return {
            "n": 0,
            "mean_effect_per_unit_guarantee": None,
            "median_effect_per_unit_guarantee": None,
            "p05": None,
            "p95": None,
            "difference_from_training_ate": None,
            "mean_effect_for_0_10_increase": None,
        }
    mean = float(np.mean(values))
    return {
        "n": int(len(values)),
        "mean_effect_per_unit_guarantee": mean,
        "median_effect_per_unit_guarantee": float(np.median(values)),
        "p05": float(np.percentile(values, 5)),
        "p95": float(np.percentile(values, 95)),
        "difference_from_training_ate": mean - training_ate,
        "mean_effect_for_0_10_increase": mean * GUARANTEE_DELTA,
    }


def print_delta_p(label: str, summary: dict) -> None:
    print(
        f"  {label}: mean={summary['mean']:.6f}  "
        f"median={summary['median']:.6f}  "
        f"5th-95th pct=[{summary['p05']:.6f}, {summary['p95']:.6f}]  "
        f"n_down={summary['n_decreasing_default_probability']:,}  "
        f"n_up={summary['n_increasing_default_probability']:,}"
    )


def guarantee_for_policy(guar0: np.ndarray, guar_raised: np.ndarray, intervened: np.ndarray) -> np.ndarray:
    out = np.asarray(guar0, dtype=float).copy()
    out[intervened] = guar_raised[intervened]
    return out


# ---------------------------------------------------------------------------
# LinearDML (causal_inference_v5.py) — fit only, no GCM
# ---------------------------------------------------------------------------
def lgbm_regressor() -> LGBMRegressor:
    params = dict(LGBM_KW)
    if _TUNED_NUISANCE:
        params.update(_TUNED_NUISANCE)
    return LGBMRegressor(**params)


def tune_nuisance_lgbm(X: pd.DataFrame, y: pd.Series) -> dict:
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


def mask_unrecorded_urban_rural(df: pd.DataFrame) -> pd.DataFrame:
    """Same rule as causal_inference_v5.py: pre-2000 UrbanRural code 0 is missing."""
    out = df.copy()
    year = pd.to_numeric(out[YEAR], errors="coerce")
    urban = pd.to_numeric(out["UrbanRural"], errors="coerce")
    unrecorded = (year < URBAN_RECORDED_FROM) & (urban == 0)
    out.loc[unrecorded, "UrbanRural"] = np.nan
    print(
        f"  UrbanRural set to missing: {int(unrecorded.sum()):,} training loans "
        f"approved before {URBAN_RECORDED_FROM} with code 0"
    )
    return out


def complete_case_train(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    confounders = [c for c in CONFOUNDERS if c in X.columns]
    missing = [c for c in CONFOUNDERS if c not in X.columns]
    if missing:
        raise KeyError(f"Required confounders missing from X_train_v5: {missing}")
    cols = confounders + [TREATMENT, TARGET]
    df = mask_unrecorded_urban_rural(X)
    df[TARGET] = np.asarray(y, dtype=int)
    out = df[cols].apply(pd.to_numeric, errors="coerce").dropna().reset_index(drop=True)
    print(f"  Complete-case train for LinearDML: {len(out):,} / {len(X):,}")
    if len(out) < 500:
        raise ValueError("Too few complete-case rows to fit LinearDML.")
    return out


def fit_linear_dml(df: pd.DataFrame):
    """Guarantee_Ratio effect. Adjustment set includes Approval_Year."""
    confounders = [c for c in CONFOUNDERS if c in df.columns]
    common_causes = confounders
    tune_nuisance_lgbm(df[common_causes + [TREATMENT]], df[TARGET])
    graph = build_scientific_dag(common_causes)
    print(
        f"  Identification graph: scientific DAG, "
        f"{graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges"
    )
    gml = graph_to_gml(graph)
    model = CausalModel(
        data=df,
        treatment=TREATMENT,
        outcome=TARGET,
        graph=gml,
        effect_modifiers=confounders,
    )
    estimand = model.identify_effect(proceed_when_unidentifiable=True)
    common_causes = require_adjustment_set(estimand, common_causes)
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
                "model_y": lgbm_regressor(),
                "model_t": lgbm_regressor(),
                "discrete_treatment": False,
                "cv": 3,
                "random_state": RANDOM_STATE,
            },
            "fit_params": {},
        },
    )
    print(f"  LinearDML ATE (Guarantee_Ratio -> default) = {float(estimate.value):.6f}")
    print("  ATE is the change in default probability per unit of guarantee share.")
    return estimate, common_causes


def unwrap_econml(estimate):
    """The fitted EconML estimator behind a DoWhy CausalEstimate."""
    wrapper = getattr(estimate, "estimator", None)
    for obj in (
        getattr(estimate, "_estimator_object", None),
        getattr(wrapper, "estimator", None),
        wrapper,
    ):
        if obj is not None and hasattr(obj, "const_marginal_effect_inference"):
            return obj
    raise AttributeError("Could not find the EconML estimator on the DoWhy estimate.")


class LinearCate:
    """LinearDML's effect per unit of guarantee share: theta(x) = [1, (x - center) / scale] @ coef."""

    def __init__(self, estimate, X_fit: np.ndarray, seed: int = RANDOM_STATE):
        est = unwrap_econml(estimate)
        self.center = X_fit.mean(axis=0)
        scale = X_fit.std(axis=0)
        self.scale = np.where(scale > 0, scale, 1.0)
        n_params = X_fit.shape[1] + 1
        upper = np.triu_indices(n_params)
        n_probes = 4 * len(upper[0])
        z = np.random.default_rng(seed).standard_normal((n_probes, X_fit.shape[1]))
        inference = est.const_marginal_effect_inference(X=self.center + z * self.scale)
        theta = np.ravel(inference.point_estimate)
        variance = np.ravel(inference.stderr) ** 2

        phi = np.column_stack([np.ones(n_probes), z])
        self.coef = np.linalg.lstsq(phi, theta, rcond=None)[0]
        quad = phi[:, upper[0]] * phi[:, upper[1]] * np.where(upper[0] == upper[1], 1.0, 2.0)
        cov_upper = np.linalg.lstsq(quad, variance, rcond=None)[0]
        self.cov = np.zeros((n_params, n_params))
        self.cov[upper] = cov_upper
        self.cov = self.cov + self.cov.T - np.diag(np.diag(self.cov))

        err_theta = float(np.max(np.abs(phi @ self.coef - theta)) / np.max(np.abs(theta)))
        err_var = float(np.max(np.abs(quad @ cov_upper - variance)) / np.max(variance))
        if not (err_theta < 1e-6 and err_var < 1e-6):
            raise RuntimeError(
                "LinearDML CATE is not reproduced by a linear form in the effect modifiers "
                f"(relative error: effect {err_theta:.2e}, variance {err_var:.2e})."
            )
        ate = float(np.mean(self.features(X_fit) @ self.coef))
        if not np.isclose(ate, float(estimate.value), rtol=1e-6, atol=1e-9):
            raise RuntimeError(
                f"Recovered CATE averages to {ate:.8f} but DoWhy reports ATE {float(estimate.value):.8f}."
            )
        eigvals, eigvecs = np.linalg.eigh(self.cov)
        self._cov_root = eigvecs * np.sqrt(np.clip(eigvals, 0.0, None))

    def features(self, X: np.ndarray) -> np.ndarray:
        return np.column_stack([np.ones(len(X)), (X - self.center) / self.scale])

    def draw_coef(self, rng: np.random.Generator) -> np.ndarray:
        """One draw from the estimated sampling distribution of the coefficients."""
        return self.coef + self._cov_root @ rng.standard_normal(len(self.coef))


def decompose_guarantee_effect(
    p_base: np.ndarray,
    p_policy: np.ndarray,
    approved_policy: np.ndarray,
    principal: np.ndarray,
    horizon_years: float,
    guar0: np.ndarray,
    guar_policy: np.ndarray,
    intervened: np.ndarray,
) -> dict:
    """Split a policy's NPV change into a mechanical guarantee effect and a probability effect.

    The mechanical piece holds default probability at the baseline and changes
    only the guarantee on intervened loans that the policy approves. Default
    loss falls because the unsecured share falls. The probability piece is the
    rest of the NPV change on those approved loans, from the policy probability
    differing from the baseline probability. Loans the policy rejects contribute
    nothing, matching the portfolio rule.
    """
    approved = np.asarray(approved_policy, dtype=bool) & np.asarray(intervened, dtype=bool)
    if not approved.any():
        return {
            "n_approved_intervened": 0,
            "mechanical_npv": 0.0,
            "probability_npv": 0.0,
            "mechanical_default_loss_reduction": 0.0,
        }
    ev_base_g0 = expected_value_npv(p_base, principal, horizon_years, guar0)
    ev_base_g1 = expected_value_npv(p_base, principal, horizon_years, guar_policy)
    ev_policy = expected_value_npv(p_policy, principal, horizon_years, guar_policy)
    _, loss0 = npv_components(principal, horizon_years, guar0)
    _, loss1 = npv_components(principal, horizon_years, guar_policy)
    mechanical = float(np.sum(ev_base_g1[approved] - ev_base_g0[approved]))
    probability = float(np.sum(ev_policy[approved] - ev_base_g1[approved]))
    # Expected default-loss reduction at the baseline probability. Independent of horizon.
    loss_reduction = float(np.sum(clip_p(p_base)[approved] * (loss0[approved] - loss1[approved])))
    return {
        "n_approved_intervened": int(approved.sum()),
        "mechanical_npv": mechanical,
        "probability_npv": probability,
        "mechanical_default_loss_reduction": loss_reduction,
    }


def bootstrap_uplift(
    p_base: np.ndarray,
    intervened: np.ndarray,
    delta: np.ndarray,
    phi: np.ndarray,
    cate_model: LinearCate,
    principal: np.ndarray,
    guar0: np.ndarray,
    guar_policy: np.ndarray,
    horizon_years: float,
    n: int = BOOTSTRAP_ITERS,
) -> dict:
    """Bootstrap of causal minus baseline portfolio value at one fixed horizon.

    The baseline book keeps the recorded guarantee. The causal book uses the
    raised guarantee on intervened loans.
    """
    rng = np.random.default_rng(RANDOM_STATE)
    m = len(p_base)
    rows = np.flatnonzero(intervened)
    _, ev_base = portfolio_from_proba(p_base, principal, horizon_years, guar0)
    stats = np.empty(n, dtype=float)
    for i in range(n):
        cate = delta[rows] * (phi @ cate_model.draw_coef(rng))
        p_causal = p_base.copy()
        if len(rows):
            p_causal[rows] = clip_p(p_base[rows] + cate)
        _, ev_causal = portfolio_from_proba(p_causal, principal, horizon_years, guar_policy)
        times_drawn = np.bincount(rng.integers(0, m, size=m), minlength=m)
        stats[i] = float(np.sum(times_drawn * (ev_causal - ev_base)))
    lo, hi = np.percentile(stats, [2.5, 97.5])
    p_le = float(np.mean(stats <= 0.0))
    p_ge = float(np.mean(stats >= 0.0))
    p_val = min(1.0, 2.0 * min(p_le, p_ge))
    return {
        "horizon_years": float(horizon_years),
        "n_iterations": int(n),
        "uncertainty_included": ["OOT loan resampling", "LinearDML CATE coefficients"],
        "held_fixed": "champion probabilities and their OOT correction",
        "mean": float(stats.mean()),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "p_value_two_sided": p_val,
        "significant_at_0.05": bool((lo > 0.0) or (hi < 0.0)),
    }


def main() -> int:
    os.chdir(PROJECT_ROOT)
    ensure_dirs()
    print("=" * 78)
    print("Policy simulator v5 — Guarantee_Ratio intervention, fixed NPV horizons")
    print("=" * 78)
    print(
        "  NPV horizons: "
        + ", ".join(f"{h:g}" for h in HORIZONS_YEARS)
        + " years. One fixed horizon for every loan. Term is not used."
    )
    print(
        f"  Treatment: Guarantee_Ratio, continuous. Intervention: +{GUARANTEE_DELTA:g}, "
        f"capped at {GUARANTEE_CAP:g}, on baseline rejects."
    )

    imputer_path = ARTIFACTS_DIR / "imputer_v5.joblib"
    scaler_path = ARTIFACTS_DIR / "scaler_v5.joblib"
    meta_path = ARTIFACTS_DIR / "champion_metadata_v5.json"
    for p in (imputer_path, scaler_path, meta_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing artifact: {p}. Run scripts/trainer_v5.py first.")
    with open(meta_path, encoding="utf-8") as fh:
        champ_meta = json.load(fh)
    model_path = PROJECT_ROOT / champ_meta["calibrated_path"]
    if not model_path.exists():
        raise FileNotFoundError(f"Missing calibrated champion: {model_path}")

    print("\n[1] Load v5 splits and frozen calibrated champion pipeline")
    champion_name = str(champ_meta["model"])
    print(f"  Champion={champion_name}  metric={champ_meta.get('champion_metric')}")
    X_train, y_train = load_xy("train")
    X_oot, y_oot = load_xy("oot")
    y_oot = y_oot.to_numpy()

    print(f"  Loading {imputer_path.relative_to(PROJECT_ROOT)}")
    imputer = load_imputer(imputer_path)
    scaler = joblib.load(scaler_path)
    champion = load_calibrated_champion(model_path)

    print("\n[2] Fit LinearDML on complete-case X_train_v5")
    print(f"  Adjustment set: {CONFOUNDERS}")
    print("  Approval_Year is in the adjustment set. Term is not used.")
    dml_df = complete_case_train(X_train, y_train)
    estimate, common_causes = fit_linear_dml(dml_df)
    cate_model = LinearCate(estimate, dml_df[common_causes].to_numpy(dtype=float))

    print(f"\n[3] Baseline {champion_name} probabilities on OOT")
    X_oot_p = transform_for_champion(X_oot, imputer, scaler, champ_meta)
    p_model = clip_p(champion.predict_proba(X_oot_p)[:, 1])
    fold_of, recal_maps = fit_recalibration(y_oot, p_model)
    p_base = apply_recalibration(p_model, fold_of, recal_maps)
    principal = principal_amount(X_oot)
    guar0 = guarantee_ratio(X_oot)
    guar_raised, delta = raised_guarantee(guar0)

    print(
        "\n[3b] Champion probabilities against the observed OOT outcomes, "
        f"before and after the {RECALIBRATION_FOLDS}-part cross-fitted correction"
    )
    calibration_before = calibration_report(y_oot, p_model)
    calibration = calibration_report(y_oot, p_base)
    for stage, rep in (("as trained", calibration_before), ("corrected", calibration)):
        print(
            f"  {stage}: AUC={rep['auc_roc']:.4f}  Brier={rep['brier']:.4f}  "
            f"ECE={rep['expected_calibration_error']:.4f}  "
            f"mean predicted={rep['mean_predicted']:.4f}  "
            f"observed default rate={rep['observed_default_rate']:.4f}"
        )

    targeted = p_base >= APPROVE_CUT
    n_targeted = int(targeted.sum())
    print(
        f"\n[4] All baseline-rejected loans: P_base >= {APPROVE_CUT:.2f}  "
        f"n={n_targeted:,}"
    )
    W_oot = X_oot[common_causes].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    has_modifiers = np.isfinite(W_oot).all(axis=1)
    can_raise = np.isfinite(guar0) & (delta > 0)
    intervened = targeted & has_modifiers & can_raise
    n_intervened = int(intervened.sum())
    n_no_modifiers = int((targeted & ~has_modifiers).sum())
    n_cannot_raise = int((targeted & has_modifiers & ~can_raise).sum())
    print(
        f"  Guarantee raised for {n_intervened:,}; left unchanged: "
        f"{n_no_modifiers:,} with a missing effect modifier, "
        f"{n_cannot_raise:,} whose guarantee is missing or already at {GUARANTEE_CAP:g}"
    )
    if n_intervened:
        print(
            f"  Actual guarantee increase: mean={float(delta[intervened].mean()):.4f}  "
            f"min={float(delta[intervened].min()):.4f}  max={float(delta[intervened].max()):.4f}"
        )

    guar_policy = guarantee_for_policy(guar0, guar_raised, intervened)

    print(f"\n[5] Naive ML policy — {champion_name} re-scored on the raised Guarantee_Ratio")
    X_oot_naive = X_oot.copy()
    X_oot_naive.loc[intervened, TREATMENT] = guar_raised[intervened]
    X_oot_naive_p = transform_for_champion(X_oot_naive, imputer, scaler, champ_meta)
    p_naive = apply_recalibration(
        clip_p(champion.predict_proba(X_oot_naive_p)[:, 1]), fold_of, recal_maps
    )
    naive_delta_p = None
    if n_intervened:
        naive_delta_p = delta_p_summary(p_naive[intervened] - p_base[intervened])
        print_delta_p("Naive Delta-P on intervened loans", naive_delta_p)

    print("\n[6] Causal policy — LinearDML CATE as Delta-P on the intervened loans")
    phi = cate_model.features(W_oot[intervened]) if n_intervened else np.zeros((0, len(common_causes) + 1))
    cate_unit = phi @ cate_model.coef if n_intervened else np.zeros(0)
    cate = delta[intervened] * cate_unit if n_intervened else np.zeros(0)
    p_causal = p_base.copy()
    if n_intervened:
        p_causal[intervened] = clip_p(p_base[intervened] + cate)
    cate_diagnostics = None
    causal_delta_p = None
    if n_intervened:
        cate_diagnostics = delta_p_summary(cate)
        cate_diagnostics["mean_effect_per_unit_guarantee"] = float(np.mean(cate_unit))
        causal_delta_p = delta_p_summary(p_causal[intervened] - p_base[intervened])
        print_delta_p("Causal CATE Delta-P on intervened loans", cate_diagnostics)
        print_delta_p("Causal realized Delta-P after clipping", causal_delta_p)

    print("\n[6b] Training LinearDML effect on the whole OOT book")
    print(
        "  Same fitted model. Effect is per unit of guarantee share, "
        f"on the scale of the training ATE {float(estimate.value):.6f}."
    )
    training_ate = float(estimate.value)
    unit_effect = np.full(len(W_oot), np.nan, dtype=float)
    if int(has_modifiers.sum()):
        unit_effect[has_modifiers] = cate_model.features(W_oot[has_modifiers]) @ cate_model.coef
    approved_complete = (~targeted) & has_modifiers
    rejected_complete = targeted & has_modifiers
    oot_cate = {
        "scale": "change in default probability per unit of Guarantee_Ratio",
        "model": "LinearDML fitted on the training complete cases; OOT outcomes are not used",
        "training_ate": training_ate,
        "n_oot": int(len(W_oot)),
        "n_missing_effect_modifier": int((~has_modifiers).sum()),
        "all_complete": cate_group_summary(unit_effect[has_modifiers], training_ate),
        "baseline_approved": cate_group_summary(unit_effect[approved_complete], training_ate),
        "baseline_rejected": cate_group_summary(unit_effect[rejected_complete], training_ate),
    }
    for label, key in (
        ("all complete OOT loans", "all_complete"),
        ("baseline approved", "baseline_approved"),
        ("baseline rejected", "baseline_rejected"),
    ):
        group = oot_cate[key]
        if group["n"] == 0:
            print(f"  {label}: n=0")
            continue
        print(
            f"  {label}: n={group['n']:,}  "
            f"mean={group['mean_effect_per_unit_guarantee']:.6f}  "
            f"minus training ATE={group['difference_from_training_ate']:+.6f}  "
            f"mean for +{GUARANTEE_DELTA:g}={group['mean_effect_for_0_10_increase']:+.6f}"
        )

    print("\n[7] NPV at fixed horizons of 5, 7 and 10 years")
    by_horizon = {}
    baseline_by_h = []
    naive_by_h = []
    causal_by_h = []
    for horizon in HORIZONS_YEARS:
        appr_base, ev_base = portfolio_from_proba(p_base, principal, horizon, guar0)
        appr_naive, ev_naive = portfolio_from_proba(p_naive, principal, horizon, guar_policy)
        appr_causal, ev_causal = portfolio_from_proba(p_causal, principal, horizon, guar_policy)
        baseline_value = float(ev_base.sum())
        naive_value = float(ev_naive.sum())
        causal_value = float(ev_causal.sum())
        realized = realized_value_npv(y_oot, principal, horizon, guar0)
        baseline_realized = float(realized[appr_base].sum())
        naive_at_causal = float(
            expected_value_npv(p_causal, principal, horizon, guar_policy)[appr_naive].sum()
        )
        causal_split = decompose_guarantee_effect(
            p_base, p_causal, appr_causal, principal, horizon, guar0, guar_policy, intervened
        )
        naive_split = decompose_guarantee_effect(
            p_base, p_naive, appr_naive, principal, horizon, guar0, guar_policy, intervened
        )
        print(
            f"  Horizon {horizon:g} years: "
            f"baseline={baseline_value:,.0f}  naive={naive_value:,.0f}  causal={causal_value:,.0f}  "
            f"baseline observed={baseline_realized:,.0f}"
        )
        print(
            f"    Causal split on approved intervened loans: "
            f"mechanical={causal_split['mechanical_npv']:,.0f}  "
            f"probability={causal_split['probability_npv']:,.0f}  "
            f"default-loss reduction at baseline p={causal_split['mechanical_default_loss_reduction']:,.0f}"
        )
        print(
            f"    Naive split on approved intervened loans: "
            f"mechanical={naive_split['mechanical_npv']:,.0f}  "
            f"probability={naive_split['probability_npv']:,.0f}"
        )
        by_horizon[f"{horizon:g}"] = {
            "horizon_years": float(horizon),
            "horizon_rule": "one fixed horizon for every loan; Term is not used",
            "n_approved_baseline": int(appr_base.sum()),
            "n_approved_naive": int(appr_naive.sum()),
            "n_approved_causal": int(appr_causal.sum()),
            "Baseline_Portfolio_Value": baseline_value,
            "Baseline_Portfolio_Value_observed_outcomes": baseline_realized,
            "Naive_Portfolio_Value": naive_value,
            "Naive_delta_from_baseline": naive_value - baseline_value,
            "Naive_Portfolio_Value_at_causal_probabilities": naive_at_causal,
            "Causal_Portfolio_Value": causal_value,
            "Causal_delta_from_baseline": causal_value - baseline_value,
            "causal_effect_split": causal_split,
            "naive_effect_split": naive_split,
        }
        baseline_by_h.append(baseline_value)
        naive_by_h.append(naive_value)
        causal_by_h.append(causal_value)

    # Approval counts do not depend on the horizon. Report them from the 5-year book.
    appr_base, _ = portfolio_from_proba(p_base, principal, HORIZONS_YEARS[0], guar0)
    appr_naive, _ = portfolio_from_proba(p_naive, principal, HORIZONS_YEARS[0], guar_policy)
    appr_causal, _ = portfolio_from_proba(p_causal, principal, HORIZONS_YEARS[0], guar_policy)
    print(
        f"  Approved baseline={int(appr_base.sum()):,}  "
        f"naive={int(appr_naive.sum()):,}  causal={int(appr_causal.sum()):,}"
    )

    print("\n[7b] Confounded danger zone — naive approve, causal deny")
    dangerous_approvals = (p_naive < APPROVE_CUT) & (p_causal >= APPROVE_CUT)
    n_dangerous = int(dangerous_approvals.sum())
    print(f"  n_dangerous_naive_approvals={n_dangerous:,}")

    print(
        f"\n[8] Bootstrap of causal − baseline EV at each horizon: {BOOTSTRAP_ITERS} replicates"
    )
    boot_by_horizon = {}
    for horizon in HORIZONS_YEARS:
        boot = bootstrap_uplift(
            p_base, intervened, delta, phi, cate_model, principal, guar0, guar_policy, horizon
        )
        boot_by_horizon[f"{horizon:g}"] = boot
        print(
            f"  Horizon {horizon:g}: bootstrap mean={boot['mean']:,.0f}  "
            f"95% CI=[{boot['ci95_low']:,.0f}, {boot['ci95_high']:,.0f}]  "
            f"p={boot['p_value_two_sided']:.4f}"
        )

    fig_path = FIGURES_DIR / "policy_ev_comparison_v5.png"
    x = np.arange(len(HORIZONS_YEARS))
    width = 0.25
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - width, baseline_by_h, width, label=f"Baseline {champion_name}", color="#4C78A8")
    ax.bar(x, naive_by_h, width, label=f"Naive ML +{GUARANTEE_DELTA:g} guarantee", color="#F58518")
    ax.bar(x + width, causal_by_h, width, label="Causal LinearDML", color="#54A24B")
    ax.axhline(0.0, color="gray", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{h:g} years" for h in HORIZONS_YEARS])
    ax.set_ylabel("Portfolio NPV economic profit ($)")
    ax.set_title("OOT policy value at fixed horizons — guarantee increase for baseline rejects")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Wrote {fig_path.relative_to(PROJECT_ROOT)}")

    report = {
        "champion": champion_name,
        "ev_formulation": "Discounted Economic NPV (Xu, Kou, & Ergu 2025)",
        "term_used": False,
        "horizon_rule": "one fixed horizon for every loan; recorded Term, average Term and kNN Term are not used",
        "horizons_years": [float(h) for h in HORIZONS_YEARS],
        "treatment": TREATMENT,
        "treatment_scale": "continuous Guarantee_Ratio in [0, 1]",
        "adjustment_set": CONFOUNDERS,
        "approval_year_in_adjustment_set": True,
        "identification_graph": "scientific DAG tested by causal_inference_v5.py",
        "urban_rural_rule": (
            "LinearDML training drops UrbanRural code 0 on loans approved before 2000; "
            "the champion scores the recorded UrbanRural value"
        ),
        "guarantee_increase": GUARANTEE_DELTA,
        "guarantee_cap": GUARANTEE_CAP,
        "approval_threshold": APPROVE_CUT,
        "npv_parameters": {
            "net_interest_margin": NET_INTEREST_MARGIN,
            "underwriting_fee": UNDERWRITING_FEE,
            "workout_fee": WORKOUT_FEE,
            "lgd": LGD,
            "risk_free_rate": RISK_FREE_RATE,
        },
        "n_oot": int(len(X_oot)),
        "n_targeted_rejected": n_targeted,
        "intervention": {
            "n_guarantee_raised": n_intervened,
            "n_skipped_missing_effect_modifier": n_no_modifiers,
            "n_skipped_guarantee_cannot_rise": n_cannot_raise,
            "mean_actual_increase": float(delta[intervened].mean()) if n_intervened else None,
            "cate_delta_p": cate_diagnostics,
            "naive_delta_p": naive_delta_p,
            "causal_realized_delta_p": causal_delta_p,
            "delta_p_sample": "baseline-rejected OOT loans whose guarantee was raised",
        },
        "n_approved_baseline": int(appr_base.sum()),
        "n_approved_naive": int(appr_naive.sum()),
        "n_approved_causal": int(appr_causal.sum()),
        "linear_dml_ate": float(estimate.value),
        "linear_dml_ate_scale": "change in default probability per unit of Guarantee_Ratio",
        "oot_cate_transport": oot_cate,
        "probability_correction": {
            "method": "isotonic regression of the OOT outcome on the champion's probability",
            "n_parts": RECALIBRATION_FOLDS,
            "split": "random, stratified by outcome",
            "seed": RANDOM_STATE,
        },
        "oot_calibration_before_correction": calibration_before,
        "oot_calibration_after_correction": calibration,
        "npv_by_horizon": by_horizon,
        "n_dangerous_naive_approvals": n_dangerous,
        "causal_uplift_bootstrap_by_horizon": boot_by_horizon,
        "note": (
            "Every loan uses the same fixed horizon. NPV is reported at 5, 7 and 10 years. "
            "Default loss does not depend on the horizon. Raising Guarantee_Ratio lowers "
            "default loss mechanically, because the unsecured share falls, and may also "
            "change default probability. Those two effects are reported separately. "
            "The causal probability adds the LinearDML CATE, scaled by each loan's actual "
            "guarantee increase, to the corrected baseline probability. "
            "The naive policy re-scores the raised Guarantee_Ratio through the champion."
        ),
    }
    out_path = RESULTS_DIR / "policy_simulation_v5.json"
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"\nWrote {out_path.relative_to(PROJECT_ROOT)}")
    print("PROOF: NPV reported at 5, 7, and 10 years without a loan-level Term horizon.")
    print("PROOF: treatment is continuous Guarantee_Ratio; Approval_Year is in the adjustment set.")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\nPolicy simulator failed: {exc}", file=sys.stderr)
        traceback.print_exc()
        raise SystemExit(1) from exc
