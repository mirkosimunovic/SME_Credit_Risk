"""OOT policy simulator v4: calibrated champion vs LinearDML CATE.

Bridges trainer_v4.py (isotonic-calibrated champion, selected on CV) and the
LinearDML Model A of causal_inference_v4.py (Term_Years total effect;
Guarantee_Ratio omitted as a mediator).

Intervention: extend Term_Years by 5 for baseline-rejected OOT loans
(P_base >= 0.50). Portfolio value uses discounted economic NPV
(Xu, Kou, & Ergu 2025 / Stein 2005 parameters).

Changes from v3:
  - The calibrated champion is scored against the OOT outcomes (AUC, Brier,
    reliability), and the baseline book is also valued with those outcomes.
  - The champion's probabilities are corrected on OOT before any policy uses
    them, because as trained they understate the default rate of risky loans.
    The correction is cross-fitted: each loan is corrected with a map fitted
    on the other loans, so its own outcome never sets its own probability.
  - The naive policy's approvals are also valued at the causal probabilities.
  - The uplift bootstrap redraws the LinearDML CATE coefficients in every
    replicate as well as resampling loans. The champion is held fixed.
  - The extension is applied only where the CATE can be evaluated and the
    extended term stays inside the range of terms the DML was fitted on.
  - Logs, figure and report name the actual champion.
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
TREATMENT_TERM = "Term_Years"
TREATMENT_GUAR = "Guarantee_Ratio"
APPROVE_CUT = 0.50
TERM_DELTA = 5.0
P_CLIP = 1e-5
BOOTSTRAP_ITERS = 1_000
RANDOM_STATE = 42
# A loan's term is extended only if the extended term stays within the range
# covering this share of the terms the DML was fitted on. Beyond it, the
# linear effect of term is extrapolated to terms the model never saw.
TERM_SUPPORT_QUANTILE = 0.99
# Number of random parts the OOT loans are split into for the probability
# correction. Each part is corrected with a map fitted on the other parts.
RECALIBRATION_FOLDS = 2

# Xu, Kou, & Ergu (2025) / Stein (2005) NPV parameters
NET_INTEREST_MARGIN = 0.02
UNDERWRITING_FEE = 0.005
WORKOUT_FEE = 0.02
LGD = 0.35
RISK_FREE_RATE = 0.04

# Exact Model A confounder list from causal_inference_v4.py.
CONFOUNDERS = [
    "Log_GrAppv",
    "NoEmp",
    "NewExist_Clean",
    "State_Points",
    "NAICS_Sector_Points",
    "UrbanRural",
]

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


def load_xy(split: str) -> tuple[pd.DataFrame, pd.Series]:
    x_path = PROCESSED_DIR / f"X_{split}_v4.csv"
    y_path = PROCESSED_DIR / f"y_{split}_v4.csv"
    if not x_path.exists() or not y_path.exists():
        raise FileNotFoundError(
            f"Missing {split} v4 split. Run scripts/preprocess_v4.py first."
        )
    X = pd.read_csv(x_path, low_memory=False)
    y = pd.read_csv(y_path, low_memory=False)
    y = y[TARGET] if TARGET in y.columns else y.iloc[:, 0]
    y = y.astype(int)
    if len(X) != len(y):
        raise ValueError(f"{split}: X/y length mismatch.")
    print(f"  Loaded {split}: X={X.shape}  default rate={float(y.mean()):.6f}")
    return X, y


# ---------------------------------------------------------------------------
# Frozen trainer_v4 imputer (pickle namespace remap)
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
    """Same class as trainer_v4.py so joblib can unpickle the calibrated champion.

    The trainer script pickles this as __main__.CloneSafeCatBoostClassifier.
    When this file is __main__, pickle finds this class. Aliases below also
    cover trainer_v4.CloneSafeCatBoostClassifier.
    """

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
        "trainer_v4",
        "scripts.trainer_v4",
        "trainer_v2",
        "scripts.trainer_v2",
        "trainer",
        "scripts.trainer",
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
    X_num = apply_frozen_scaler(imputer.transform(X_raw), scaler)
    if str(meta.get("model")) != "CatBoost":
        return X_num
    cat_cols = list(getattr(imputer, "cat_columns_", None) or meta.get("cat_features") or [])
    cat_modes = dict(getattr(imputer, "cat_modes_", None) or {})
    return prepare_catboost_frame(X_raw, X_num, cat_cols, cat_modes)


# ---------------------------------------------------------------------------
# Cashflows (unscaled features; GrAppv recovered from log1p if needed)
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


def term_years(X: pd.DataFrame) -> np.ndarray:
    t = pd.to_numeric(X[TREATMENT_TERM], errors="coerce").to_numpy(dtype=float)
    return np.where(np.isfinite(t) & (t > 0), t, 0.0)


def guarantee_ratio(X: pd.DataFrame) -> np.ndarray:
    g = pd.to_numeric(X[TREATMENT_GUAR], errors="coerce").to_numpy(dtype=float)
    g = np.where(np.isfinite(g), g, 0.0)
    return np.clip(g, 0.0, 1.0)


def npv_components(
    principal: np.ndarray,
    term_years: np.ndarray,
    guarantee_ratio: np.ndarray,
    net_interest_margin: float = NET_INTEREST_MARGIN,
    underwriting_fee: float = UNDERWRITING_FEE,
    workout_fee: float = WORKOUT_FEE,
    lgd: float = LGD,
    risk_free_rate: float = RISK_FREE_RATE,
) -> tuple[np.ndarray, np.ndarray]:
    """Per originated loan: (NPV if it performs, NPV loss if it defaults)."""
    principal = np.asarray(principal, dtype=float)
    term = np.asarray(term_years, dtype=float)
    guar = np.asarray(guarantee_ratio, dtype=float)
    term = np.maximum(term, 0.0)

    pv_annuity_factor = np.where(
        risk_free_rate > 0,
        (1.0 - (1.0 + risk_free_rate) ** (-term)) / risk_free_rate,
        term,
    )
    npv_performing = principal * (net_interest_margin * pv_annuity_factor + underwriting_fee)
    unsecured_principal = principal * (1.0 - guar)
    npv_default_loss = (
        (unsecured_principal * lgd + principal * workout_fee) / (1.0 + risk_free_rate)
    ) - (principal * underwriting_fee)
    return npv_performing, npv_default_loss


def expected_value_npv(p, principal, term_years, guarantee_ratio, **npv_kwargs) -> np.ndarray:
    """NPV economic profit per originated loan (Xu, Kou, & Ergu 2025).

    EV_i = (1 - p_i) * NPV_performing_i - p_i * NPV_default_loss_i
    Rejected loans should be zeroed by the caller.
    """
    p = clip_p(p)
    npv_performing, npv_default_loss = npv_components(
        principal, term_years, guarantee_ratio, **npv_kwargs
    )
    return (1.0 - p) * npv_performing - p * npv_default_loss


def realized_value_npv(defaulted, principal, term_years, guarantee_ratio, **npv_kwargs) -> np.ndarray:
    """The same NPV per originated loan, using the observed outcome instead of p."""
    npv_performing, npv_default_loss = npv_components(
        principal, term_years, guarantee_ratio, **npv_kwargs
    )
    return np.where(np.asarray(defaulted) == 1, -npv_default_loss, npv_performing)


def fit_recalibration(y: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, list[IsotonicRegression]]:
    """Cross-fitted isotonic correction of the champion's probabilities on OOT.

    The OOT loans are split at random into RECALIBRATION_FOLDS parts, stratified
    by outcome. For each part, a monotone map from the champion's probability
    to the observed default rate is fitted on the loans outside that part.
    Returns (part index of every loan, the map to use for each part).
    """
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
    # Equal-size bins by predicted probability (isotonic output has many ties).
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


def portfolio_from_proba(p, principal, term, guar) -> tuple[np.ndarray, np.ndarray]:
    """Approve if p < 0.50. Returns (approved_mask, per-loan NPV EV with rejects = 0)."""
    p = clip_p(p)
    approved = p < APPROVE_CUT
    ev = expected_value_npv(p, principal, term, guar)
    ev = np.where(approved, ev, 0.0)
    return approved, ev


# ---------------------------------------------------------------------------
# LinearDML Model A (causal_inference_v4.py) — fit only, no GCM
# ---------------------------------------------------------------------------
def graph_to_gml(graph: nx.DiGraph) -> str:
    return "\n".join(nx.generate_gml(graph))


def identification_graph(treatment: str, common_causes: list[str]) -> nx.DiGraph:
    g = nx.DiGraph()
    g.add_nodes_from(common_causes + [treatment, TARGET])
    for x in common_causes:
        g.add_edge(x, treatment)
        g.add_edge(x, TARGET)
    g.add_edge(treatment, TARGET)
    return g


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


def complete_case_train(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    confounders = [c for c in CONFOUNDERS if c in X.columns]
    missing = [c for c in CONFOUNDERS if c not in X.columns]
    if missing:
        raise KeyError(f"Required confounders missing from X_train_v4: {missing}")
    cols = confounders + [TREATMENT_TERM, TREATMENT_GUAR, TARGET]
    df = X.copy()
    df[TARGET] = np.asarray(y, dtype=int)
    out = df[cols].apply(pd.to_numeric, errors="coerce").dropna().reset_index(drop=True)
    print(f"  Complete-case train for LinearDML: {len(out):,} / {len(X):,}")
    if len(out) < 500:
        raise ValueError("Too few complete-case rows to fit LinearDML.")
    return out


def fit_linear_dml_model_a(df: pd.DataFrame):
    """Model A: Term_Years total effect. Guarantee_Ratio is a mediator, not a confounder."""
    confounders = [c for c in CONFOUNDERS if c in df.columns]
    common_causes = confounders
    tune_nuisance_lgbm(df[common_causes + [TREATMENT_TERM]], df[TARGET])
    gml = graph_to_gml(identification_graph(TREATMENT_TERM, common_causes))
    model = CausalModel(
        data=df,
        treatment=TREATMENT_TERM,
        outcome=TARGET,
        graph=gml,
        effect_modifiers=confounders,
    )
    estimand = model.identify_effect(proceed_when_unidentifiable=True)
    print("  Fitting LinearDML (Model A: Term_Years; no GCM) ...")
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
    print(f"  LinearDML ATE (Term_Years -> default) = {float(estimate.value):.6f}")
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
    """LinearDML's per-year effect in closed form: theta(x) = [1, (x - center) / scale] @ coef.

    LinearDML models the effect of one more year of term as linear in the
    effect modifiers. Its point estimate is therefore a linear form in [1, x]
    and its variance a quadratic form, `phi @ cov @ phi`. Both are recovered
    by least squares from the estimator's public inference output at random
    probe points. Having `coef` and `cov` lets the bootstrap redraw the whole
    CATE surface, which per-loan standard errors alone cannot do.
    """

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

        # If the estimator were not linear in [1, x], these fits would not be exact.
        err_theta = float(np.max(np.abs(phi @ self.coef - theta)) / np.max(np.abs(theta)))
        err_var = float(np.max(np.abs(quad @ cov_upper - variance)) / np.max(variance))
        if not (err_theta < 1e-6 and err_var < 1e-6):
            raise RuntimeError(
                "LinearDML CATE is not reproduced by a linear form in the effect modifiers "
                f"(relative error: effect {err_theta:.2e}, variance {err_var:.2e})."
            )
        # Averaged over the fitting rows it must give DoWhy's ATE; a different
        # column order between the two libraries would show up here.
        ate = float(np.mean(self.features(X_fit) @ self.coef))
        if not np.isclose(ate, float(estimate.value), rtol=1e-6, atol=1e-9):
            raise RuntimeError(
                f"Recovered CATE averages to {ate:.8f} but DoWhy reports ATE {float(estimate.value):.8f}."
            )
        # Matrix square root for sampling; tiny negative eigenvalues are rounding.
        eigvals, eigvecs = np.linalg.eigh(self.cov)
        self._cov_root = eigvecs * np.sqrt(np.clip(eigvals, 0.0, None))

    def features(self, X: np.ndarray) -> np.ndarray:
        return np.column_stack([np.ones(len(X)), (X - self.center) / self.scale])

    def draw_coef(self, rng: np.random.Generator) -> np.ndarray:
        """One draw from the estimated sampling distribution of the coefficients."""
        return self.coef + self._cov_root @ rng.standard_normal(len(self.coef))


# ---------------------------------------------------------------------------
# Bootstrap of causal vs baseline portfolio value
# ---------------------------------------------------------------------------
def bootstrap_uplift(
    p_base: np.ndarray,
    ev_base: np.ndarray,
    intervened: np.ndarray,
    phi: np.ndarray,
    cate_model: LinearCate,
    principal: np.ndarray,
    term_extended: np.ndarray,
    guar: np.ndarray,
    n: int = BOOTSTRAP_ITERS,
) -> dict:
    """Bootstrap of causal minus baseline portfolio value.

    Each replicate redraws the LinearDML CATE coefficients from their estimated
    sampling distribution, re-decides every intervened loan with that draw, and
    resamples the OOT loans with replacement. v3 resampled loans only, which
    treated the estimated CATE as known.

    The champion's probabilities and their OOT correction are held fixed:
    refitting the champion per replicate is too slow, so their estimation error
    is not in this interval. `p_base` is the corrected probability. `phi` holds
    the CATE features of the intervened loans, in their row order.
    """
    rng = np.random.default_rng(RANDOM_STATE)
    m = len(p_base)
    rows = np.flatnonzero(intervened)  # only these loans can differ from baseline
    stats = np.empty(n, dtype=float)
    for i in range(n):
        cate = TERM_DELTA * (phi @ cate_model.draw_coef(rng))
        _, ev_causal = portfolio_from_proba(
            p_base[rows] + cate, principal[rows], term_extended[rows], guar[rows]
        )
        times_drawn = np.bincount(rng.integers(0, m, size=m), minlength=m)[rows]
        stats[i] = float(np.sum(times_drawn * (ev_causal - ev_base[rows])))
    lo, hi = np.percentile(stats, [2.5, 97.5])
    # Two-sided bootstrap p-value against uplift = 0.
    p_le = float(np.mean(stats <= 0.0))
    p_ge = float(np.mean(stats >= 0.0))
    p_val = min(1.0, 2.0 * min(p_le, p_ge))
    return {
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
    print("Policy simulator v4 — calibrated champion vs LinearDML term extension")
    print("=" * 78)

    imputer_path = ARTIFACTS_DIR / "imputer_v4.joblib"
    scaler_path = ARTIFACTS_DIR / "scaler_v4.joblib"
    meta_path = ARTIFACTS_DIR / "champion_metadata_v4.json"
    for p in (imputer_path, scaler_path, meta_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing artifact: {p}. Run scripts/trainer_v4.py first.")
    with open(meta_path, encoding="utf-8") as fh:
        champ_meta = json.load(fh)
    model_path = PROJECT_ROOT / champ_meta["calibrated_path"]
    if not model_path.exists():
        raise FileNotFoundError(f"Missing calibrated champion: {model_path}")

    print("\n[1] Load v4 splits and frozen calibrated champion pipeline")
    champion_name = str(champ_meta["model"])
    print(f"  Champion={champion_name}  metric={champ_meta.get('champion_metric')}")
    X_train, y_train = load_xy("train")
    X_oot, y_oot = load_xy("oot")
    y_oot = y_oot.to_numpy()

    print(f"  Loading {imputer_path.relative_to(PROJECT_ROOT)}")
    imputer = load_imputer(imputer_path)
    scaler = joblib.load(scaler_path)
    champion = load_calibrated_champion(model_path)

    print("\n[2] Fit LinearDML Model A on complete-case X_train_v4")
    dml_df = complete_case_train(X_train, y_train)
    estimate, common_causes = fit_linear_dml_model_a(dml_df)
    cate_model = LinearCate(estimate, dml_df[common_causes].to_numpy(dtype=float))

    print(f"\n[3] Baseline {champion_name} probabilities on OOT")
    X_oot_p = transform_for_champion(X_oot, imputer, scaler, champ_meta)
    p_model = clip_p(champion.predict_proba(X_oot_p)[:, 1])
    # Every policy below uses the corrected probability, not the champion's own.
    fold_of, recal_maps = fit_recalibration(y_oot, p_model)
    p_base = apply_recalibration(p_model, fold_of, recal_maps)
    principal = principal_amount(X_oot)
    term0 = term_years(X_oot)
    guar = guarantee_ratio(X_oot)
    appr_base, ev_base = portfolio_from_proba(p_base, principal, term0, guar)
    baseline_value = float(ev_base.sum())
    print(
        f"  Approved={int(appr_base.sum()):,} / {len(X_oot):,}  "
        f"Baseline_Portfolio_Value={baseline_value:,.0f}"
    )

    print(
        "\n[3b] Champion probabilities against the observed OOT outcomes, "
        f"before and after the {RECALIBRATION_FOLDS}-part cross-fitted correction"
    )
    calibration_before = calibration_report(y_oot, p_model)
    calibration = calibration_report(y_oot, p_base)
    realized = realized_value_npv(y_oot, principal, term0, guar)
    baseline_realized = float(realized[appr_base].sum())
    rejected_realized = float(realized[~appr_base].sum())
    for stage, rep in (("as trained", calibration_before), ("corrected", calibration)):
        print(
            f"  {stage}: AUC={rep['auc_roc']:.4f}  Brier={rep['brier']:.4f}  "
            f"ECE={rep['expected_calibration_error']:.4f}  "
            f"mean predicted={rep['mean_predicted']:.4f}  "
            f"observed default rate={rep['observed_default_rate']:.4f}"
        )
        for label in ("approved", "rejected"):
            grp = rep[label]
            if grp["n"]:
                print(
                    f"    {label}: n={grp['n']:,}  mean predicted={grp['mean_predicted']:.4f}  "
                    f"observed default rate={grp['observed_default_rate']:.4f}"
                )
    print(
        f"  Baseline book valued with observed outcomes={baseline_realized:,.0f}  "
        f"(expected {baseline_value:,.0f})"
    )
    print(f"  Rejected loans, had they been approved, valued with observed outcomes={rejected_realized:,.0f}")

    targeted = p_base >= APPROVE_CUT
    n_targeted = int(targeted.sum())
    print(
        f"\n[4] All baseline-rejected loans: P_base >= {APPROVE_CUT:.2f}  "
        f"n={n_targeted:,}"
    )
    W_oot = X_oot[common_causes].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    has_modifiers = np.isfinite(W_oot).all(axis=1)
    term_support_max = float(dml_df[TREATMENT_TERM].quantile(TERM_SUPPORT_QUANTILE))
    in_term_support = (term0 > 0) & (term0 + TERM_DELTA <= term_support_max)
    intervened = targeted & has_modifiers & in_term_support
    n_intervened = int(intervened.sum())
    n_no_modifiers = int((targeted & ~has_modifiers).sum())
    n_out_of_support = int((targeted & has_modifiers & ~in_term_support).sum())
    print(
        f"  Term extended for {n_intervened:,}; left unchanged: "
        f"{n_no_modifiers:,} with a missing effect modifier, "
        f"{n_out_of_support:,} whose extended term would exceed {term_support_max:.2f} years "
        f"(the {100 * TERM_SUPPORT_QUANTILE:.0f}th percentile of the DML training terms)"
    )
    if n_intervened == 0:
        print("  No loans to intervene on; causal/naive portfolios equal the baseline.")

    print(f"\n[5] Naive ML policy — {champion_name} re-scored on Term_Years + {TERM_DELTA:g}")
    X_oot_naive = X_oot.copy()
    X_oot_naive.loc[intervened, TREATMENT_TERM] = (
        pd.to_numeric(X_oot_naive.loc[intervened, TREATMENT_TERM], errors="coerce") + TERM_DELTA
    )
    term_naive = term0.copy()
    term_naive[intervened] = term0[intervened] + TERM_DELTA
    X_oot_naive_p = transform_for_champion(X_oot_naive, imputer, scaler, champ_meta)
    # The re-scored probability goes through the same correction as the baseline.
    p_naive = apply_recalibration(
        clip_p(champion.predict_proba(X_oot_naive_p)[:, 1]), fold_of, recal_maps
    )
    appr_naive, ev_naive = portfolio_from_proba(p_naive, principal, term_naive, guar)
    naive_value = float(ev_naive.sum())
    print(
        f"  Approved={int(appr_naive.sum()):,}  "
        f"Naive_Portfolio_Value={naive_value:,.0f}  "
        f"delta={naive_value - baseline_value:,.0f}"
    )

    print("\n[6] Causal policy — LinearDML CATE as Delta-P on the intervened loans")
    phi = cate_model.features(W_oot[intervened])
    cate = TERM_DELTA * (phi @ cate_model.coef)
    p_shifted = p_base[intervened] + cate
    p_causal = p_base.copy()
    p_causal[intervened] = clip_p(p_shifted)
    cate_diagnostics = None
    if n_intervened:
        cate_diagnostics = {
            "mean": float(np.mean(cate)),
            "median": float(np.median(cate)),
            "p05": float(np.percentile(cate, 5)),
            "p95": float(np.percentile(cate, 95)),
            "min": float(np.min(cate)),
            "max": float(np.max(cate)),
            "n_increasing_default_probability": int((cate > 0).sum()),
            "n_probability_floored_at_clip": int((p_shifted < P_CLIP).sum()),
        }
        print(
            f"  CATE (Delta-P for +{TERM_DELTA:g} years): mean={cate_diagnostics['mean']:.6f}  "
            f"median={cate_diagnostics['median']:.6f}  "
            f"5th-95th pct=[{cate_diagnostics['p05']:.6f}, {cate_diagnostics['p95']:.6f}]"
        )
        print(
            f"  P_base + CATE falls below {P_CLIP:g} and is clipped for "
            f"{cate_diagnostics['n_probability_floored_at_clip']:,} loans"
        )
    term_causal = term_naive  # the same loans get the same extension in both policies
    appr_causal, ev_causal = portfolio_from_proba(p_causal, principal, term_causal, guar)
    causal_value = float(ev_causal.sum())
    print(
        f"  Approved={int(appr_causal.sum()):,}  "
        f"Causal_Portfolio_Value={causal_value:,.0f}  "
        f"delta={causal_value - baseline_value:,.0f}"
    )
    # What the naive policy's approvals are worth if the causal probabilities hold.
    naive_value_at_causal = float(
        expected_value_npv(p_causal, principal, term_causal, guar)[appr_naive].sum()
    )
    print(
        f"  Naive approvals valued at the causal probabilities={naive_value_at_causal:,.0f}  "
        f"delta={naive_value_at_causal - baseline_value:,.0f}"
    )

    print("\n[6b] Confounded danger zone — naive approve, causal deny")
    dangerous_approvals = (p_naive < APPROVE_CUT) & (p_causal >= APPROVE_CUT)
    n_dangerous = int(dangerous_approvals.sum())
    p_base_danger = p_base[dangerous_approvals]
    if n_dangerous:
        toxic_principal = float(
            (principal[dangerous_approvals] * (1.0 - guar[dangerous_approvals])).sum()
        )
        ev_dangerous = float(
            expected_value_npv(
                p_causal[dangerous_approvals],
                principal[dangerous_approvals],
                term_causal[dangerous_approvals],
                guar[dangerous_approvals],
            ).sum()
        )
        n_severe = int((p_base_danger > 0.70).sum())
        p_base_dist = {
            "mean": float(np.mean(p_base_danger)),
            "median": float(np.median(p_base_danger)),
            "p10": float(np.percentile(p_base_danger, 10)),
            "p25": float(np.percentile(p_base_danger, 25)),
            "p75": float(np.percentile(p_base_danger, 75)),
            "p90": float(np.percentile(p_base_danger, 90)),
            "min": float(np.min(p_base_danger)),
            "max": float(np.max(p_base_danger)),
            "n_p_base_gt_0_70": n_severe,
            "share_p_base_gt_0_70": float(n_severe / n_dangerous),
        }
    else:
        toxic_principal = 0.0
        ev_dangerous = 0.0
        p_base_dist = {}
        n_severe = 0
    npv_loss_avoided = float(-ev_dangerous)
    print(f"  n_dangerous_naive_approvals={n_dangerous:,}")
    if n_dangerous:
        print(
            f"  P_base (danger zone): mean={p_base_dist['mean']:.3f}  "
            f"median={p_base_dist['median']:.3f}  "
            f"min={p_base_dist['min']:.3f}  max={p_base_dist['max']:.3f}"
        )
        print(
            f"  P_base > 0.70 (severe confounding): {n_severe:,}  "
            f"({100.0 * p_base_dist['share_p_base_gt_0_70']:.1f}%)"
        )
    print(f"  toxic_principal_exposure_avoided={toxic_principal:,.0f}")
    print(f"  true_npv_ev_of_dangerous_approvals={ev_dangerous:,.0f}")
    print(f"  npv_economic_value_loss_avoided_by_rejecting={npv_loss_avoided:,.0f}")

    print(
        f"\n[7] Bootstrap of causal − baseline EV: {BOOTSTRAP_ITERS} replicates, "
        "each with resampled OOT loans and redrawn CATE coefficients"
    )
    boot = bootstrap_uplift(
        p_base, ev_base, intervened, phi, cate_model, principal, term_causal, guar
    )
    print(
        f"  Point estimate={causal_value - baseline_value:,.0f}  "
        f"bootstrap mean={boot['mean']:,.0f}  "
        f"95% CI=[{boot['ci95_low']:,.0f}, {boot['ci95_high']:,.0f}]  "
        f"p={boot['p_value_two_sided']:.4f}  "
        f"sig@0.05={boot['significant_at_0.05']}"
    )

    fig_path = FIGURES_DIR / "policy_ev_comparison_v4.png"
    plt.figure(figsize=(8, 5))
    labels = [f"Baseline\n{champion_name}", f"Naive ML\nTerm+{TERM_DELTA:g}", "Causal\nLinearDML"]
    values = [baseline_value, naive_value, causal_value]
    colors = ["#4C78A8", "#F58518", "#54A24B"]
    bars = plt.bar(labels, values, color=colors)
    plt.axhline(0.0, color="gray", linewidth=0.8)
    plt.ylabel("Portfolio NPV economic profit ($)")
    plt.title(f"OOT policy value — term extension for baseline rejects (P ≥ {APPROVE_CUT:.2f}), NPV EV")
    for bar, val in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            val,
            f"{val:,.0f}",
            ha="center",
            va="bottom" if val >= 0 else "top",
            fontsize=8,
        )
    plt.tight_layout()
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Wrote {fig_path.relative_to(PROJECT_ROOT)}")

    report = {
        "champion": champion_name,
        "ev_formulation": "Discounted Economic NPV (Xu, Kou, & Ergu 2025)",
        "targeted_scope": (
            f"Baseline rejects (p_base >= {APPROVE_CUT:.2f}) with complete effect modifiers "
            f"whose extended term stays within the {TERM_SUPPORT_QUANTILE:.0%} quantile of "
            "the terms the DML was fitted on. Loans left unchanged are counted in intervention."
        ),
        "marginal_band": [0.50, 1.00],
        "approval_threshold": APPROVE_CUT,
        "term_extension_years": TERM_DELTA,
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
            "n_term_extended": n_intervened,
            "n_skipped_missing_effect_modifier": n_no_modifiers,
            "n_skipped_term_out_of_support": n_out_of_support,
            "term_support_quantile": TERM_SUPPORT_QUANTILE,
            "term_support_max_years": term_support_max,
            "cate_delta_p": cate_diagnostics,
        },
        "n_approved_baseline": int(appr_base.sum()),
        "n_approved_naive": int(appr_naive.sum()),
        "n_approved_causal": int(appr_causal.sum()),
        "linear_dml_ate": float(estimate.value),
        "mean_cate_extended": cate_diagnostics["mean"] if cate_diagnostics else None,
        "probability_correction": {
            "method": "isotonic regression of the OOT outcome on the champion's probability",
            "n_parts": RECALIBRATION_FOLDS,
            "split": "random, stratified by outcome",
            "seed": RANDOM_STATE,
            "applied_to": "baseline and naive re-scored probabilities",
            "note": (
                "Each loan is corrected with a map fitted on the other parts, so its own "
                "outcome is not used. The correction does use OOT outcomes of other loans."
            ),
        },
        "oot_calibration_before_correction": calibration_before,
        "oot_calibration_after_correction": calibration,
        "Baseline_Portfolio_Value": baseline_value,
        "Baseline_Portfolio_Value_observed_outcomes": baseline_realized,
        "Rejected_Loans_Value_observed_outcomes_if_approved": rejected_realized,
        "Naive_Portfolio_Value": naive_value,
        "Naive_delta_from_baseline": naive_value - baseline_value,
        "Naive_Portfolio_Value_at_causal_probabilities": naive_value_at_causal,
        "Naive_delta_from_baseline_at_causal_probabilities": naive_value_at_causal - baseline_value,
        "Causal_Portfolio_Value": causal_value,
        "Causal_delta_from_baseline": causal_value - baseline_value,
        "n_dangerous_naive_approvals": n_dangerous,
        "p_base_dangerous_distribution": p_base_dist,
        "toxic_principal_exposure_avoided": toxic_principal,
        "true_ev_of_dangerous_approvals": ev_dangerous,
        "npv_economic_value_loss_avoided_by_rejecting": npv_loss_avoided,
        "causal_uplift_bootstrap": boot,
        "note": (
            "All probabilities are the champion's, corrected on OOT (see probability_correction). "
            f"Naive ML re-scores Term_Years+{TERM_DELTA:g} through the calibrated {champion_name} champion "
            "and applies the same correction. "
            "Causal adds the LinearDML CATE (Delta-P) to the corrected baseline probabilities. "
            "The CATE is linear in term, so the extension counts as "
            f"{TERM_DELTA:g} times the per-year effect whatever the starting term. "
            "Naive and causal portfolio values are expected values; only the baseline "
            "book can also be valued with observed outcomes, because the extension "
            "was never applied to these loans. "
            "EV is discounted NPV economic profit (Xu, Kou, & Ergu 2025)."
        ),
    }
    out_path = RESULTS_DIR / "policy_simulation_v4.json"
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"\nWrote {out_path.relative_to(PROJECT_ROOT)}")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\nPolicy simulator failed: {exc}", file=sys.stderr)
        traceback.print_exc()
        raise SystemExit(1) from exc
