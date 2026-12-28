from __future__ import annotations

import html
import logging
import time
import warnings
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold

from fldataprofiler.config import get_global_config, get_module_config
from fldataprofiler.modules.base import ModuleResult
from fldataprofiler.modules.progress import ModuleProgress
from fldataprofiler.modules.statistics import DatasetShape
from fldataprofiler.utils import (
    _date_columns,
    _format_duration,
    _html_markdown_details,
    _markdown_table,
    _merge_inputs,
    _numeric_feature_columns,
    _numeric_series,
    _read_table_with_date_index,
    _round,
    _sample_rows,
    _select_targets,
    _write_csv,
    _write_json,
)

MAX_ROWS = 10_000
MAX_LABEL_CLASSES = 50
MIN_NON_NULL = 30
RANDOM_STATE = 42
DEFAULT_MAX_CANDIDATES = 12
DEFAULT_TAU_MAX = 2
DEFAULT_PC_ALPHA = 0.05
DEFAULT_ESTIMATOR = "causal_forest_dml"
DEFAULT_CV_FOLDS = 3
DEFAULT_N_ESTIMATORS = 60
DEFAULT_MAX_REFUTE_CANDIDATES = 8
DEFAULT_REFUTE_SIMULATIONS = 10
DEFAULT_SIGNIFICANCE_LEVEL = 0.05
DEFAULT_MAX_TARGET_CLASSES = 3
MIN_ESTIMATION_ROWS = 40

CAUSAL_SCORE_COLUMNS = [
    "feature",
    "target",
    "target_class",
    "task",
    "samples",
    "in_discovered_dag",
    "reverse_causality",
    "identification_status",
    "estimator",
    "naive_effect",
    "naive_p_value",
    "ate",
    "ate_std_err",
    "ate_ci_low",
    "ate_ci_high",
    "ate_p_value",
    "confounding_bias",
    "bias_pct",
    "cate_mean",
    "cate_std",
    "cate_min",
    "cate_max",
    "cate_iqr",
    "adjustment_set",
    "excluded_colliders",
    "excluded_mediators",
    "effect_modifiers",
    "placebo_effect",
    "placebo_p_value",
    "placebo_pass",
    "rcc_effect",
    "rcc_p_value",
    "rcc_pass",
    "subset_effect",
    "subset_p_value",
    "subset_pass",
    "causal_grade",
]

DAG_EDGE_COLUMNS = [
    "target",
    "source",
    "destination",
    "lag",
    "partial_corr",
    "p_value",
    "edge_origin",
]

CATE_REGIME_COLUMNS = [
    "feature",
    "target",
    "target_class",
    "modifier_feature",
    "regime_bin",
    "modifier_min",
    "modifier_max",
    "samples",
    "mean_cate",
    "std_cate",
]


@dataclass(frozen=True)
class CausalInferenceConfig:
    max_rows: int = MAX_ROWS
    max_candidates: int = DEFAULT_MAX_CANDIDATES
    graph_mode: str = "auto"
    tau_max: int = DEFAULT_TAU_MAX
    pc_alpha: float = DEFAULT_PC_ALPHA
    estimator: str = DEFAULT_ESTIMATOR
    cv_folds: int = DEFAULT_CV_FOLDS
    n_estimators: int = DEFAULT_N_ESTIMATORS
    max_refute_candidates: int = DEFAULT_MAX_REFUTE_CANDIDATES
    refute_simulations: int = DEFAULT_REFUTE_SIMULATIONS
    significance_level: float = DEFAULT_SIGNIFICANCE_LEVEL
    max_target_classes: int = DEFAULT_MAX_TARGET_CLASSES
    max_label_classes: int = MAX_LABEL_CLASSES
    min_non_null: int = MIN_NON_NULL
    random_state: int = RANDOM_STATE
    dag_edges: tuple[tuple[str, str], ...] = ()
    confounders: tuple[str, ...] = ()
    effect_modifiers: tuple[str, ...] = ()


@dataclass(frozen=True)
class CausalInferenceRunMetadata:
    module: str
    created_at: str
    execution_time: str
    feature_csv: str
    label_csv: str
    join_strategy: str
    feature_shape: DatasetShape
    label_shape: DatasetShape
    merged_shape: DatasetShape
    model_rows: int
    graph_mode: str
    estimator: str
    tau_max: int
    pc_alpha: float
    features: list[str]
    targets: list[str]
    evaluated_pairs: int
    strong_causal_count: int
    moderate_causal_count: int
    confounded_count: int
    collider_warnings: int
    spurious_count: int


def _resolve_config(
    override: CausalInferenceConfig | None = None,
) -> CausalInferenceConfig:
    if override is not None:
        return override
    mod_cfg = get_module_config("causal_inference")
    global_cfg = get_global_config()
    raw_edges = mod_cfg.get("dag_edges", []) or []
    parsed_edges: list[tuple[str, str]] = []
    for edge in raw_edges:
        if isinstance(edge, (list, tuple)) and len(edge) == 2:
            parsed_edges.append((str(edge[0]), str(edge[1])))
    return CausalInferenceConfig(
        max_rows=int(mod_cfg.get("max_rows", MAX_ROWS)),
        max_candidates=int(mod_cfg.get("max_candidates", DEFAULT_MAX_CANDIDATES)),
        graph_mode=str(mod_cfg.get("graph_mode", "auto")).lower(),
        tau_max=max(0, int(mod_cfg.get("tau_max", DEFAULT_TAU_MAX))),
        pc_alpha=float(mod_cfg.get("pc_alpha", DEFAULT_PC_ALPHA)),
        estimator=str(mod_cfg.get("estimator", DEFAULT_ESTIMATOR)).lower(),
        cv_folds=max(2, int(mod_cfg.get("cv_folds", DEFAULT_CV_FOLDS))),
        n_estimators=max(12, int(mod_cfg.get("n_estimators", DEFAULT_N_ESTIMATORS))),
        max_refute_candidates=max(
            0, int(mod_cfg.get("max_refute_candidates", DEFAULT_MAX_REFUTE_CANDIDATES))
        ),
        refute_simulations=max(
            2, int(mod_cfg.get("refute_simulations", DEFAULT_REFUTE_SIMULATIONS))
        ),
        significance_level=float(mod_cfg.get("significance_level", DEFAULT_SIGNIFICANCE_LEVEL)),
        max_target_classes=max(
            1, int(mod_cfg.get("max_target_classes", DEFAULT_MAX_TARGET_CLASSES))
        ),
        max_label_classes=int(
            mod_cfg.get("max_label_classes", global_cfg.get("max_label_classes", MAX_LABEL_CLASSES))
        ),
        min_non_null=int(mod_cfg.get("min_non_null", MIN_NON_NULL)),
        random_state=int(mod_cfg.get("random_state", global_cfg.get("random_state", RANDOM_STATE))),
        dag_edges=tuple(parsed_edges),
        confounders=tuple(str(c) for c in (mod_cfg.get("confounders", []) or [])),
        effect_modifiers=tuple(str(c) for c in (mod_cfg.get("effect_modifiers", []) or [])),
    )


def _is_categorical_target(series: pd.Series, max_label_classes: int) -> bool:
    clean = series.dropna()
    if clean.empty:
        return False
    if (
        pd.api.types.is_bool_dtype(clean)
        or pd.api.types.is_object_dtype(clean)
        or isinstance(clean.dtype, pd.CategoricalDtype)
        or pd.api.types.is_string_dtype(clean)
    ):
        return True
    numeric = pd.to_numeric(clean, errors="coerce").dropna()
    if len(numeric) < len(clean) * 0.9:
        return True
    unique_vals = numeric.unique()
    if len(unique_vals) <= min(10, max_label_classes) and np.all(
        np.isclose(unique_vals, np.round(unique_vals))
    ):
        return True
    return False


def _prepare_target_outcomes(
    frame: pd.DataFrame,
    target_col: str,
    config: CausalInferenceConfig,
) -> list[tuple[str, str, pd.Series]]:
    """Return list of (target_class_label, task_type, numeric_outcome_series)."""
    raw = frame[target_col]
    clean = raw.dropna()
    if len(clean) < MIN_ESTIMATION_ROWS or clean.nunique() < 2:
        return []

    if _is_categorical_target(raw, config.max_label_classes):
        n_unique = clean.nunique()
        if n_unique > config.max_label_classes:
            return []
        str_series = raw.astype("object")
        value_counts = clean.value_counts()
        if n_unique == 2:
            # Prefer positive-looking label ("1", "up", "buy", "true", or larger numeric value)
            classes = list(value_counts.index)
            chosen = _pick_positive_binary_class(classes)
            outcome = pd.Series(np.nan, index=frame.index, dtype="float64")
            valid_mask = raw.notna()
            outcome.loc[valid_mask] = (str_series.loc[valid_mask] == chosen).astype(float)
            return [(str(chosen), "classification", outcome)]

        outcomes: list[tuple[str, str, pd.Series]] = []
        for cls_val in value_counts.index[: config.max_target_classes]:
            outcome = pd.Series(np.nan, index=frame.index, dtype="float64")
            valid_mask = raw.notna()
            outcome.loc[valid_mask] = (str_series.loc[valid_mask] == cls_val).astype(float)
            if outcome.dropna().nunique() >= 2:
                outcomes.append((str(cls_val), "classification", outcome))
        return outcomes

    numeric = _numeric_series(raw)
    if numeric.dropna().nunique() < 2:
        return []
    return [("continuous", "regression", numeric)]


def _pick_positive_binary_class(classes: list[Any]) -> Any:
    positive_tokens = {"1", "1.0", "true", "yes", "up", "buy", "long", "positive", "win"}
    for cls_val in classes:
        if str(cls_val).strip().lower() in positive_tokens:
            return cls_val
    try:
        return max(classes, key=float)
    except (TypeError, ValueError):
        return sorted(classes, key=str)[-1]


def _screen_candidate_features(
    frame: pd.DataFrame,
    numeric_features: list[str],
    outcome: pd.Series,
    config: CausalInferenceConfig,
) -> list[str]:
    """Select top-K numeric features by |Spearman corr| while preserving user-declared nodes."""
    protected: list[str] = []
    dag_nodes = {node for edge in config.dag_edges for node in edge}
    for col in (*config.confounders, *config.effect_modifiers, *dag_nodes):
        if col in numeric_features and col not in protected:
            protected.append(col)

    scored: list[tuple[str, float]] = []
    for col in numeric_features:
        x = _numeric_series(frame[col])
        valid = x.notna() & outcome.notna()
        if valid.sum() < MIN_ESTIMATION_ROWS:
            continue
        xv = x.loc[valid]
        yv = outcome.loc[valid]
        if xv.nunique() < 2 or yv.nunique() < 2:
            continue
        corr, _ = stats.spearmanr(xv, yv)
        score = abs(float(corr)) if np.isfinite(corr) else 0.0
        scored.append((col, score))

    scored.sort(key=lambda item: item[1], reverse=True)
    valid_set = {col for col, _ in scored}
    selected: list[str] = [col for col in protected if col in valid_set]
    for col, _ in scored:
        if col not in selected:
            selected.append(col)
        if len(selected) >= max(config.max_candidates, len(protected)):
            break
    return selected


def _standardize_frame(frame: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Return a clean copy with feature columns standardized to mean 0, std 1."""
    out = frame.copy()
    for col in feature_cols:
        series = _numeric_series(out[col])
        mean = float(series.mean())
        std = float(series.std(ddof=0))
        if not np.isfinite(std) or std <= 1e-12:
            out[col] = 0.0
        else:
            out[col] = (series - mean) / std
    return out


def _enforce_dag(graph: nx.DiGraph, edge_weights: dict[tuple[str, str], float]) -> nx.DiGraph:
    """Break any cycles by iteratively removing the weakest edge by |weight|."""
    dag = graph.copy()
    while not nx.is_directed_acyclic_graph(dag):
        cycle = nx.find_cycle(dag, orientation="original")
        weakest_edge = min(
            ((u, v) for u, v, _ in cycle),
            key=lambda e: abs(edge_weights.get(e, 0.0)),
        )
        dag.remove_edge(*weakest_edge)
    return dag


def _build_user_dag(
    nodes: list[str],
    target_node: str,
    config: CausalInferenceConfig,
) -> tuple[nx.DiGraph, list[dict[str, object]]]:
    """Construct a DAG from user-configured dag_edges and/or confounders."""
    dag = nx.DiGraph()
    dag.add_nodes_from(nodes)
    edge_weights: dict[tuple[str, str], float] = {}
    edge_rows: list[dict[str, object]] = []
    node_set = set(nodes)

    for src, dst in config.dag_edges:
        if src in node_set and dst in node_set and src != dst:
            dag.add_edge(src, dst)
            edge_weights[(src, dst)] = 1.0
            edge_rows.append(
                {
                    "target": target_node,
                    "source": src,
                    "destination": dst,
                    "lag": 0,
                    "partial_corr": None,
                    "p_value": None,
                    "edge_origin": "user_config",
                }
            )

    # If user supplied explicit confounders without full dag_edges, connect Z -> X and Z -> Y
    if not config.dag_edges and config.confounders:
        for conf in config.confounders:
            if conf not in node_set or conf == target_node:
                continue
            dag.add_edge(conf, target_node)
            edge_weights[(conf, target_node)] = 1.0
            edge_rows.append(
                {
                    "target": target_node,
                    "source": conf,
                    "destination": target_node,
                    "lag": 0,
                    "partial_corr": None,
                    "p_value": None,
                    "edge_origin": "user_confounder",
                }
            )
            for feat in nodes:
                if feat != conf and feat != target_node and feat not in config.confounders:
                    dag.add_edge(conf, feat)
                    edge_weights[(conf, feat)] = 1.0
                    edge_rows.append(
                        {
                            "target": target_node,
                            "source": conf,
                            "destination": feat,
                            "lag": 0,
                            "partial_corr": None,
                            "p_value": None,
                            "edge_origin": "user_confounder",
                        }
                    )

    dag = _enforce_dag(dag, edge_weights)
    kept = set(dag.edges())
    edge_rows = [r for r in edge_rows if (r["source"], r["destination"]) in kept]
    return dag, edge_rows


def _discover_dag_pcmci(
    data: pd.DataFrame,
    feature_cols: list[str],
    target_node: str,
    config: CausalInferenceConfig,
) -> tuple[nx.DiGraph, list[dict[str, object]]]:
    """Run Tigramite PCMCI+ with ParCorr to discover time-series causal DAG."""
    from tigramite import data_processing as pp
    from tigramite.independence_tests.parcorr import ParCorr
    from tigramite.pcmci import PCMCI

    ordered_vars = [*feature_cols, target_node]
    matrix = data[ordered_vars].to_numpy(dtype=float)
    n_obs = matrix.shape[0]
    effective_tau = min(config.tau_max, max(0, (n_obs // 20) - 1))

    dag = nx.DiGraph()
    dag.add_nodes_from(ordered_vars)
    edge_rows: list[dict[str, object]] = []
    edge_weights: dict[tuple[str, str], float] = {}

    if n_obs < MIN_ESTIMATION_ROWS or len(ordered_vars) < 2:
        return dag, edge_rows

    tdf = pp.DataFrame(matrix, var_names=ordered_vars)
    pcmci = PCMCI(
        dataframe=tdf,
        cond_ind_test=ParCorr(significance="analytic"),
        verbosity=0,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        results = pcmci.run_pcmciplus(
            tau_min=0,
            tau_max=effective_tau,
            pc_alpha=config.pc_alpha,
        )

    graph_arr = results["graph"]
    val_matrix = results["val_matrix"]
    p_matrix = results["p_matrix"]
    n_vars = len(ordered_vars)

    for i in range(n_vars):
        for j in range(n_vars):
            if i == j:
                continue
            src_name = ordered_vars[i]
            dst_name = ordered_vars[j]
            for lag in range(effective_tau + 1):
                link = str(graph_arr[i, j, lag]).strip()
                if not link:
                    continue
                val = float(val_matrix[i, j, lag])
                pval = float(p_matrix[i, j, lag])
                if not np.isfinite(val):
                    continue

                directed_src: str | None = None
                directed_dst: str | None = None
                if lag >= 1 and link == "-->":
                    directed_src, directed_dst = src_name, dst_name
                elif lag == 0:
                    if link == "-->":
                        directed_src, directed_dst = src_name, dst_name
                    elif link in ("o-o", "x-x") and i < j:
                        # Orient contemporaneous ambiguous links into the target when target is an endpoint
                        if dst_name == target_node:
                            directed_src, directed_dst = src_name, dst_name
                        elif src_name == target_node:
                            directed_src, directed_dst = dst_name, src_name
                        else:
                            directed_src, directed_dst = src_name, dst_name

                if directed_src is None or directed_dst is None or directed_src == directed_dst:
                    continue

                edge_rows.append(
                    {
                        "target": target_node,
                        "source": directed_src,
                        "destination": directed_dst,
                        "lag": lag,
                        "partial_corr": _round(val),
                        "p_value": _round(pval) if np.isfinite(pval) else None,
                        "edge_origin": "pcmci_plus",
                    }
                )
                prev_w = edge_weights.get((directed_src, directed_dst), 0.0)
                if abs(val) >= abs(prev_w):
                    dag.add_edge(directed_src, directed_dst, weight=abs(val), lag=lag)
                    edge_weights[(directed_src, directed_dst)] = abs(val)

    dag = _enforce_dag(dag, edge_weights)
    return dag, edge_rows


def _audit_structural_roles(
    dag: nx.DiGraph,
    treatment: str,
    outcome: str,
) -> dict[str, Any]:
    """Identify confounders, colliders, mediators, and reverse causality on the DAG."""
    in_discovered_dag = dag.has_edge(treatment, outcome)
    ancestors_t = nx.ancestors(dag, treatment) if treatment in dag else set()
    ancestors_y = nx.ancestors(dag, outcome) if outcome in dag else set()
    descendants_t = nx.descendants(dag, treatment) if treatment in dag else set()
    descendants_y = nx.descendants(dag, outcome) if outcome in dag else set()

    reverse_causality = treatment in descendants_y

    # Common causes (confounders): ancestors of both treatment and outcome
    confounders = sorted((ancestors_t & ancestors_y) - {treatment, outcome})

    # Colliders: common descendants via independent paths (not passing through Y or X)
    dag_no_y = dag.copy()
    if outcome in dag_no_y:
        dag_no_y.remove_node(outcome)
    dag_no_t = dag.copy()
    if treatment in dag_no_t:
        dag_no_t.remove_node(treatment)
    desc_t_no_y = nx.descendants(dag_no_y, treatment) if treatment in dag_no_y else set()
    desc_y_no_t = nx.descendants(dag_no_t, outcome) if outcome in dag_no_t else set()
    colliders = sorted((desc_t_no_y & desc_y_no_t) - {treatment, outcome})

    # Post-outcome descendants (e.g. X -> Y -> D): must also never be conditioned on
    outcome_descendants = sorted((descendants_y - set(colliders)) - {treatment, outcome})

    # Mediators: nodes strictly on directed paths from treatment to outcome
    mediators = sorted((descendants_t & ancestors_y) - {treatment, outcome})

    return {
        "in_discovered_dag": in_discovered_dag,
        "reverse_causality": reverse_causality,
        "confounders": confounders,
        "colliders": colliders,
        "outcome_descendants": outcome_descendants,
        "mediators": mediators,
    }


def _naive_ols_effect(x: pd.Series, y: pd.Series) -> tuple[float, float]:
    """Bivariate OLS slope and two-sided p-value for standardized treatment x -> outcome y."""
    res = stats.linregress(x.to_numpy(dtype=float), y.to_numpy(dtype=float))
    slope = float(res.slope) if np.isfinite(res.slope) else 0.0
    pval = float(res.pvalue) if np.isfinite(res.pvalue) else 1.0
    return slope, pval


def _select_effect_modifiers(
    feature_cols: list[str],
    treatment: str,
    outcome: str,
    excluded_nodes: set[str],
    config: CausalInferenceConfig,
    data: pd.DataFrame,
) -> list[str]:
    """Pick clean regime/effect-modifier variables without leaking colliders or mediators."""
    forbidden = {treatment, outcome, *excluded_nodes}
    if config.effect_modifiers:
        chosen = [c for c in config.effect_modifiers if c in data.columns and c not in forbidden]
        if chosen:
            return chosen[:3]

    # Auto-pick up to 2 most informative safe context features as regime modifiers
    candidates: list[tuple[str, float]] = []
    y = data[outcome].to_numpy(dtype=float)
    for col in feature_cols:
        if col in forbidden or col not in data.columns:
            continue
        x = data[col].to_numpy(dtype=float)
        if np.std(x) <= 1e-12:
            continue
        corr = abs(float(np.corrcoef(x, y)[0, 1]))
        candidates.append((col, corr if np.isfinite(corr) else 0.0))
    candidates.sort(key=lambda item: item[1], reverse=True)
    return [col for col, _ in candidates[:2]]


def _build_estimation_dag(
    global_dag: nx.DiGraph,
    treatment: str,
    outcome: str,
    safe_controls: list[str],
    excluded_colliders: list[str],
    excluded_mediators: list[str],
    use_fallback_controls: bool,
) -> nx.DiGraph:
    """Build a valid DAG tailored for DoWhy identification of treatment -> outcome."""
    est_dag = global_dag.copy()
    if treatment not in est_dag:
        est_dag.add_node(treatment)
    if outcome not in est_dag:
        est_dag.add_node(outcome)

    # Remove direct reverse edge Y -> X only when testing causal hypothesis X -> Y
    if est_dag.has_edge(outcome, treatment):
        est_dag.remove_edge(outcome, treatment)

    # If a path Y -> ... -> X still exists, remove the last incoming edge into X on that path
    while nx.has_path(est_dag, outcome, treatment):
        path = nx.shortest_path(est_dag, outcome, treatment)
        est_dag.remove_edge(path[-2], path[-1])

    est_dag.add_edge(treatment, outcome)

    if use_fallback_controls:
        forbidden = {treatment, outcome, *excluded_colliders, *excluded_mediators}
        for ctrl in safe_controls:
            if ctrl in forbidden or ctrl not in est_dag:
                continue
            if not nx.has_path(est_dag, treatment, ctrl) and not nx.has_path(
                est_dag, outcome, ctrl
            ):
                est_dag.add_edge(ctrl, treatment)
                est_dag.add_edge(ctrl, outcome)

    return _enforce_dag(est_dag, {edge: 1.0 for edge in est_dag.edges()})


def _compute_cate_regimes(
    data: pd.DataFrame,
    cate_values: np.ndarray,
    feature: str,
    target_name: str,
    target_class: str,
    modifier_col: str,
) -> list[dict[str, object]]:
    """Summarize CATE across quartile regimes of the primary effect modifier."""
    if modifier_col not in data.columns or len(cate_values) != len(data):
        return []
    mod_series = _numeric_series(data[modifier_col])
    if mod_series.nunique() < 4:
        return []
    try:
        bins = pd.qcut(
            mod_series.rank(method="first"), q=4, labels=["Q1 (Low)", "Q2", "Q3", "Q4 (High)"]
        )
    except ValueError:
        return []

    rows: list[dict[str, object]] = []
    cate_series = pd.Series(cate_values, index=data.index, dtype="float64")
    for label in ["Q1 (Low)", "Q2", "Q3", "Q4 (High)"]:
        mask = bins == label
        if mask.sum() == 0:
            continue
        vals = cate_series.loc[mask]
        mvals = mod_series.loc[mask]
        rows.append(
            {
                "feature": feature,
                "target": target_name,
                "target_class": target_class,
                "modifier_feature": modifier_col,
                "regime_bin": label,
                "modifier_min": _round(float(mvals.min())),
                "modifier_max": _round(float(mvals.max())),
                "samples": int(mask.sum()),
                "mean_cate": _round(float(vals.mean())),
                "std_cate": _round(float(vals.std(ddof=0))),
            }
        )
    return rows


def _extract_refutation_metrics(refute_obj: Any) -> tuple[float | None, float | None]:
    new_effect = getattr(refute_obj, "new_effect", None)
    try:
        new_effect_val = _round(float(new_effect)) if new_effect is not None else None
    except (TypeError, ValueError):
        new_effect_val = None

    p_val: float | None = None
    result_dict = getattr(refute_obj, "refutation_result", None)
    if isinstance(result_dict, dict) and "p_value" in result_dict:
        try:
            raw_p = float(result_dict["p_value"])
            if np.isfinite(raw_p):
                p_val = _round(raw_p)
        except (TypeError, ValueError):
            p_val = None
    return new_effect_val, p_val


def _run_refuters(
    model: Any,
    estimand: Any,
    estimate: Any,
    ate: float,
    config: CausalInferenceConfig,
) -> dict[str, Any]:
    """Run DoWhy placebo, random common cause, and data subset refutation checks."""
    out: dict[str, Any] = {
        "placebo_effect": None,
        "placebo_p_value": None,
        "placebo_pass": None,
        "rcc_effect": None,
        "rcc_p_value": None,
        "rcc_pass": None,
        "subset_effect": None,
        "subset_p_value": None,
        "subset_pass": None,
    }
    sims = config.refute_simulations
    alpha = config.significance_level

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # 1. Placebo Treatment Refuter: effect should collapse close to 0
        try:
            ref_p = model.refute_estimate(
                estimand,
                estimate,
                method_name="placebo_treatment_refuter",
                placebo_type="permute",
                num_simulations=sims,
                n_jobs=1,
            )
            p_eff, p_pval = _extract_refutation_metrics(ref_p)
            out["placebo_effect"] = p_eff
            out["placebo_p_value"] = p_pval
            if p_eff is not None:
                near_zero = abs(p_eff) <= max(0.05, 0.30 * abs(ate))
                stat_ok = p_pval is None or p_pval >= alpha
                out["placebo_pass"] = bool(near_zero or stat_ok)
        except Exception:
            pass

        # 2. Random Common Cause Refuter: effect should remain stable
        try:
            ref_r = model.refute_estimate(
                estimand,
                estimate,
                method_name="random_common_cause",
                num_simulations=sims,
                n_jobs=1,
            )
            r_eff, r_pval = _extract_refutation_metrics(ref_r)
            out["rcc_effect"] = r_eff
            out["rcc_p_value"] = r_pval
            if r_eff is not None:
                rel_drift = abs(r_eff - ate) / max(abs(ate), 1e-6)
                out["rcc_pass"] = bool(
                    (r_pval is not None and r_pval >= alpha) or rel_drift <= 0.25
                )
        except Exception:
            pass

        # 3. Data Subset Refuter: effect should keep sign and remain stable on 80% subset
        try:
            ref_s = model.refute_estimate(
                estimand,
                estimate,
                method_name="data_subset_refuter",
                subset_fraction=0.8,
                num_simulations=sims,
                n_jobs=1,
            )
            s_eff, s_pval = _extract_refutation_metrics(ref_s)
            out["subset_effect"] = s_eff
            out["subset_p_value"] = s_pval
            if s_eff is not None:
                same_sign = (s_eff * ate) >= 0.0
                rel_drift = abs(s_eff - ate) / max(abs(ate), 1e-6)
                out["subset_pass"] = bool(
                    same_sign and ((s_pval is not None and s_pval >= alpha) or rel_drift <= 0.30)
                )
        except Exception:
            pass

    return out


def _assign_causal_grade(
    naive_effect: float,
    naive_p_value: float,
    ate: float,
    ate_p_value: float,
    ate_ci_low: float | None,
    ate_ci_high: float | None,
    reverse_causality: bool,
    placebo_pass: bool | None,
    rcc_pass: bool | None,
    subset_pass: bool | None,
    alpha: float,
) -> str:
    """Assign López de Prado inspired causal validity grade."""
    if reverse_causality:
        return "COLLIDER_RISK"

    ci_excludes_zero = (
        ate_ci_low is not None
        and ate_ci_high is not None
        and (ate_ci_low > 0.0 or ate_ci_high < 0.0)
    )
    ate_sig = ate_p_value < alpha and ci_excludes_zero
    naive_sig = naive_p_value < alpha

    if ate_sig:
        if placebo_pass is False:
            return "SPURIOUS"
        if placebo_pass is True and rcc_pass is True and subset_pass is True:
            return "STRONG_CAUSAL"
        if placebo_pass is True or placebo_pass is None:
            return "MODERATE_CAUSAL"
        return "MODERATE_CAUSAL"

    # Not causally significant: distinguish confounded vs pure noise
    if naive_sig and abs(naive_effect) > max(0.05, 1.5 * abs(ate)):
        return "CONFOUNDED"
    return "SPURIOUS"


def _estimate_single_treatment(
    data: pd.DataFrame,
    raw_feature_data: pd.DataFrame,
    global_dag: nx.DiGraph,
    feature_cols: list[str],
    treatment: str,
    outcome: str,
    target_name: str,
    target_class: str,
    task: str,
    config: CausalInferenceConfig,
) -> tuple[dict[str, object], Any, Any, Any, list[dict[str, object]]]:
    """Identify and estimate causal ATE & CATE for one (treatment, outcome) pair."""
    from dowhy import CausalModel

    roles = _audit_structural_roles(global_dag, treatment, outcome)
    naive_effect, naive_p_value = _naive_ols_effect(data[treatment], data[outcome])

    excluded_colliders: list[str] = roles["colliders"]
    excluded_mediators: list[str] = roles["mediators"]
    outcome_descendants: list[str] = roles["outcome_descendants"]
    excluded_set = set(excluded_colliders) | set(excluded_mediators) | set(outcome_descendants)

    # First try DoWhy identification on the discovered/user DAG
    est_dag = _build_estimation_dag(
        global_dag=global_dag,
        treatment=treatment,
        outcome=outcome,
        safe_controls=[],
        excluded_colliders=excluded_colliders,
        excluded_mediators=excluded_mediators,
        use_fallback_controls=False,
    )

    modifiers = _select_effect_modifiers(
        feature_cols=feature_cols,
        treatment=treatment,
        outcome=outcome,
        excluded_nodes=excluded_set,
        config=config,
        data=data,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = CausalModel(
            data=data,
            treatment=treatment,
            outcome=outcome,
            graph=est_dag,
            effect_modifiers=modifiers if modifiers else None,
        )
        estimand = model.identify_effect(proceed_when_unidentifiable=True)
        backdoor_vars = [
            v
            for v in (estimand.get_backdoor_variables() or [])
            if v not in excluded_set and v not in (treatment, outcome)
        ]

        identification_status = "identified_backdoor" if backdoor_vars else "no_confounders_direct"

        # If graph was auto-discovered and yielded 0 backdoor controls while safe controls exist,
        # build a safe DML fallback controlling non-collider, non-mediator features.
        if not backdoor_vars and not config.dag_edges:
            safe_controls = [
                c for c in feature_cols if c not in {treatment, outcome, *excluded_set}
            ][:6]
            if safe_controls:
                est_dag = _build_estimation_dag(
                    global_dag=global_dag,
                    treatment=treatment,
                    outcome=outcome,
                    safe_controls=safe_controls,
                    excluded_colliders=excluded_colliders,
                    excluded_mediators=excluded_mediators,
                    use_fallback_controls=True,
                )
                model = CausalModel(
                    data=data,
                    treatment=treatment,
                    outcome=outcome,
                    graph=est_dag,
                    effect_modifiers=modifiers if modifiers else None,
                )
                estimand = model.identify_effect(proceed_when_unidentifiable=True)
                backdoor_vars = [
                    v
                    for v in (estimand.get_backdoor_variables() or [])
                    if v not in excluded_set and v not in (treatment, outcome)
                ]
                identification_status = "fallback_safe_controls"

        use_forest = (
            config.estimator == "causal_forest_dml" and len(modifiers) > 0 and len(data) >= 80
        )
        cv_splits = min(config.cv_folds, max(2, len(data) // 25))
        cv = KFold(n_splits=cv_splits, shuffle=False)

        if use_forest:
            method_name = "backdoor.econml.dml.CausalForestDML"
            init_params: dict[str, Any] = {
                "model_y": RidgeCV(),
                "model_t": RidgeCV(),
                "n_estimators": config.n_estimators,
                "cv": cv,
                "random_state": config.random_state,
                "n_jobs": 1,
            }
            estimator_label = "CausalForestDML"
        else:
            method_name = "backdoor.econml.dml.LinearDML"
            init_params = {
                "model_y": RidgeCV(),
                "model_t": RidgeCV(),
                "cv": cv,
                "random_state": config.random_state,
            }
            estimator_label = "LinearDML"

        estimate = model.estimate_effect(
            estimand,
            method_name=method_name,
            method_params={"init_params": init_params, "fit_params": {}},
            confidence_intervals=False,
            test_significance=False,
        )

        ate = float(estimate.value)
        econ_est = estimate.estimator.estimator
        x_mod = getattr(estimate.estimator, "_effect_modifiers", None)
        if x_mod is None and modifiers:
            x_mod = data[modifiers]

        ate_std_err = 0.0
        ate_p_value = 1.0
        ate_ci_low: float | None = None
        ate_ci_high: float | None = None
        try:
            has_x = x_mod is not None and (
                not hasattr(x_mod, "shape") or (len(x_mod.shape) > 1 and x_mod.shape[1] > 0)
            )
            inf = econ_est.ate_inference(X=x_mod) if has_x else econ_est.ate_inference()
            ate_std_err = float(inf.stderr_mean)
            ate_p_value = float(inf.pvalue())
            ci_low, ci_high = inf.conf_int_mean(alpha=config.significance_level)
            ate_ci_low = float(ci_low)
            ate_ci_high = float(ci_high)
        except Exception:
            ate_std_err = float("nan")
            ate_p_value = 1.0

        cate_raw = getattr(estimate, "cate_estimates", None)
        if cate_raw is not None:
            cate_arr = np.asarray(cate_raw, dtype=float).reshape(-1)
        else:
            cate_arr = np.full(len(data), ate, dtype=float)

    confounding_bias = naive_effect - ate
    bias_pct = (
        (abs(confounding_bias) / max(abs(naive_effect), 1e-6)) * 100.0
        if abs(naive_effect) > 1e-6
        else 0.0
    )

    cate_mean = float(np.mean(cate_arr)) if len(cate_arr) else ate
    cate_std = float(np.std(cate_arr, ddof=0)) if len(cate_arr) else 0.0
    cate_min = float(np.min(cate_arr)) if len(cate_arr) else ate
    cate_max = float(np.max(cate_arr)) if len(cate_arr) else ate
    cate_iqr = (
        float(np.percentile(cate_arr, 75) - np.percentile(cate_arr, 25)) if len(cate_arr) else 0.0
    )

    cate_regime_rows: list[dict[str, object]] = []
    if modifiers and cate_std > 1e-9:
        cate_regime_rows = _compute_cate_regimes(
            data=raw_feature_data,
            cate_values=cate_arr,
            feature=treatment,
            target_name=target_name,
            target_class=target_class,
            modifier_col=modifiers[0],
        )

    row: dict[str, object] = {
        "feature": treatment,
        "target": target_name,
        "target_class": target_class,
        "task": task,
        "samples": int(len(data)),
        "in_discovered_dag": bool(roles["in_discovered_dag"]),
        "reverse_causality": bool(roles["reverse_causality"]),
        "identification_status": identification_status,
        "estimator": estimator_label,
        "naive_effect": _round(naive_effect),
        "naive_p_value": _round(naive_p_value),
        "ate": _round(ate),
        "ate_std_err": _round(ate_std_err) if np.isfinite(ate_std_err) else None,
        "ate_ci_low": _round(ate_ci_low) if ate_ci_low is not None else None,
        "ate_ci_high": _round(ate_ci_high) if ate_ci_high is not None else None,
        "ate_p_value": _round(ate_p_value) if np.isfinite(ate_p_value) else None,
        "confounding_bias": _round(confounding_bias),
        "bias_pct": _round(bias_pct),
        "cate_mean": _round(cate_mean),
        "cate_std": _round(cate_std),
        "cate_min": _round(cate_min),
        "cate_max": _round(cate_max),
        "cate_iqr": _round(cate_iqr),
        "adjustment_set": ", ".join(backdoor_vars),
        "excluded_colliders": ", ".join(excluded_colliders),
        "excluded_mediators": ", ".join(excluded_mediators),
        "effect_modifiers": ", ".join(modifiers),
        "placebo_effect": None,
        "placebo_p_value": None,
        "placebo_pass": None,
        "rcc_effect": None,
        "rcc_p_value": None,
        "rcc_pass": None,
        "subset_effect": None,
        "subset_p_value": None,
        "subset_pass": None,
        "causal_grade": "SPURIOUS",
    }
    return row, model, estimand, estimate, cate_regime_rows


def _render_effects_comparison_chart(scores: pd.DataFrame, output_path: Path) -> Path:
    """Render Naive Effect vs Causal ATE (with 95% CI) dumbbell/forest chart."""
    fig, ax = plt.subplots(figsize=(11, max(4.5, min(10.0, 0.55 * max(len(scores), 1) + 2.0))))
    if scores.empty:
        ax.text(0.5, 0.5, "No causal effects estimated.", ha="center", va="center", fontsize=12)
        ax.axis("off")
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return output_path

    top = scores.head(15).iloc[::-1].reset_index(drop=True)
    y_pos = np.arange(len(top))
    labels = [
        f"{r['feature']} -> {r['target']}"
        + (f" [{r['target_class']}]" if r["target_class"] != "continuous" else "")
        for _, r in top.iterrows()
    ]

    grade_colors = {
        "STRONG_CAUSAL": "#059669",
        "MODERATE_CAUSAL": "#2563eb",
        "CONFOUNDED": "#d97706",
        "COLLIDER_RISK": "#7c3aed",
        "SPURIOUS": "#64748b",
    }

    ax.axvline(0.0, color="#334155", linestyle="--", linewidth=1.1, alpha=0.7)

    for idx, row in top.iterrows():
        naive = float(row["naive_effect"]) if pd.notna(row["naive_effect"]) else 0.0
        ate = float(row["ate"]) if pd.notna(row["ate"]) else 0.0
        ci_low = float(row["ate_ci_low"]) if pd.notna(row["ate_ci_low"]) else ate
        ci_high = float(row["ate_ci_high"]) if pd.notna(row["ate_ci_high"]) else ate
        grade = str(row["causal_grade"])
        color = grade_colors.get(grade, "#475569")

        # Connecting bias segment
        ax.plot([naive, ate], [idx, idx], color="#cbd5e1", linewidth=2.0, zorder=1)
        # Naive marker
        ax.scatter(
            naive,
            idx,
            color="#94a3b8",
            marker="D",
            s=45,
            zorder=2,
            label="Naive Correlation Slope" if idx == 0 else None,
        )
        # Causal ATE + 95% CI
        xerr = [[max(0.0, ate - ci_low)], [max(0.0, ci_high - ate)]]
        ax.errorbar(
            ate,
            idx,
            xerr=xerr,
            fmt="o",
            color=color,
            ecolor=color,
            elinewidth=2.0,
            capsize=4,
            markersize=7,
            zorder=3,
        )
        ax.text(
            max(naive, ate, ci_high) + 0.02,
            idx,
            f" {grade}",
            va="center",
            fontsize=8,
            color=color,
            fontweight="bold",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel(
        "Effect per +1 SD Treatment Shift (Naive Slope vs. Causal ATE +/- 95% CI)", fontsize=10
    )
    ax.set_title(
        "Naive Association vs. Causal Effect (DoWhy + EconML DML)", fontsize=12, fontweight="bold"
    )
    ax.grid(axis="x", linestyle=":", alpha=0.5)

    # Custom legend
    legend_handles = [
        plt.Line2D(
            [0],
            [0],
            marker="D",
            color="w",
            markerfacecolor="#94a3b8",
            markersize=7,
            label="Naive OLS Slope",
        ),
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor="#059669",
            markersize=7,
            label="STRONG_CAUSAL",
        ),
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor="#2563eb",
            markersize=7,
            label="MODERATE_CAUSAL",
        ),
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor="#d97706",
            markersize=7,
            label="CONFOUNDED",
        ),
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor="#7c3aed",
            markersize=7,
            label="COLLIDER_RISK",
        ),
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor="#64748b",
            markersize=7,
            label="SPURIOUS",
        ),
    ]
    ax.legend(handles=legend_handles, loc="lower right", fontsize=8, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _render_causal_dag_chart(
    dag: nx.DiGraph | None,
    scores: pd.DataFrame,
    target_node: str | None,
    output_path: Path,
) -> Path:
    """Render Directed Acyclic Graph with role-based node coloring."""
    fig, ax = plt.subplots(figsize=(10.5, 6.5))
    if dag is None or len(dag.nodes) == 0:
        ax.text(0.5, 0.5, "No causal DAG available.", ha="center", va="center", fontsize=12)
        ax.axis("off")
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return output_path

    strong_nodes = set(
        scores.loc[scores["causal_grade"].isin(["STRONG_CAUSAL", "MODERATE_CAUSAL"]), "feature"]
    )
    collider_nodes: set[str] = set()
    for raw in scores["excluded_colliders"].dropna():
        for item in str(raw).split(","):
            name = item.strip()
            if name:
                collider_nodes.add(name)
    confounder_nodes: set[str] = set()
    for raw in scores["adjustment_set"].dropna():
        for item in str(raw).split(","):
            name = item.strip()
            if name:
                confounder_nodes.add(name)

    pos = nx.spring_layout(dag, seed=RANDOM_STATE, k=1.4 / max(np.sqrt(len(dag.nodes)), 1.0))

    node_colors: list[str] = []
    for node in dag.nodes:
        if node == target_node:
            node_colors.append("#ef4444")
        elif node in collider_nodes:
            node_colors.append("#8b5cf6")
        elif node in strong_nodes:
            node_colors.append("#10b981")
        elif node in confounder_nodes:
            node_colors.append("#3b82f6")
        else:
            node_colors.append("#94a3b8")

    nx.draw_networkx_nodes(
        dag,
        pos,
        ax=ax,
        node_color=node_colors,
        node_size=1450,
        alpha=0.92,
        edgecolors="#0f172a",
        linewidths=1.2,
    )
    nx.draw_networkx_labels(dag, pos, ax=ax, font_size=8, font_weight="bold", font_color="#ffffff")
    nx.draw_networkx_edges(
        dag,
        pos,
        ax=ax,
        arrows=True,
        arrowstyle="-|>",
        arrowsize=16,
        edge_color="#475569",
        width=1.5,
        connectionstyle="arc3,rad=0.08",
    )

    edge_labels = {}
    for u, v, data in dag.edges(data=True):
        lag = data.get("lag")
        if lag is not None:
            edge_labels[(u, v)] = f"t-{lag}" if lag > 0 else "t"
    if edge_labels:
        nx.draw_networkx_edge_labels(
            dag, pos, edge_labels=edge_labels, ax=ax, font_size=7, font_color="#1e293b"
        )

    legend_handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor="#ef4444",
            markersize=9,
            label="Target Outcome (Y)",
        ),
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor="#10b981",
            markersize=9,
            label="Causal Feature",
        ),
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor="#3b82f6",
            markersize=9,
            label="Confounder (Adjusted)",
        ),
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor="#8b5cf6",
            markersize=9,
            label="Collider (Excluded)",
        ),
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor="#94a3b8",
            markersize=9,
            label="Other Feature",
        ),
    ]
    ax.legend(handles=legend_handles, loc="upper left", fontsize=8, framealpha=0.9)
    ax.set_title("Discovered / Configured Causal Graph (DAG)", fontsize=12, fontweight="bold")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _build_markdown_report(
    metadata: CausalInferenceRunMetadata,
    scores: pd.DataFrame,
    dag_edges: pd.DataFrame,
    cate_regimes: pd.DataFrame,
) -> str:
    lines = [
        "# Causal Inference Profiling Report (DoWhy + EconML + Tigramite PCMCI+)",
        "",
        "## Executive Summary",
        "",
        f"- **Module**: `{metadata.module}`",
        f"- **Created At**: `{metadata.created_at}`",
        f"- **Execution Time**: `{metadata.execution_time}`",
        f"- **Evaluated Rows**: `{metadata.model_rows:,}` (Merged: `{metadata.merged_shape.rows:,}` x `{metadata.merged_shape.columns}`)",
        f"- **Graph Mode**: `{metadata.graph_mode}` (`tau_max={metadata.tau_max}`, `pc_alpha={metadata.pc_alpha}`)",
        f"- **Estimator**: `{metadata.estimator}`",
        f"- **Causal Grade Breakdown**: Strong=`{metadata.strong_causal_count}`, Moderate=`{metadata.moderate_causal_count}`, Confounded=`{metadata.confounded_count}`, Collider Risk=`{metadata.collider_warnings}`, Spurious=`{metadata.spurious_count}`",
        "",
        "## Top Causal Feature Rankings",
        "",
    ]

    if scores.empty:
        lines.append("_No valid feature-target pairs met minimum estimation requirements._")
    else:
        display_cols = [
            "feature",
            "target",
            "target_class",
            "naive_effect",
            "ate",
            "ate_ci_low",
            "ate_ci_high",
            "ate_p_value",
            "confounding_bias",
            "cate_std",
            "placebo_pass",
            "rcc_pass",
            "subset_pass",
            "causal_grade",
        ]
        lines.append(_markdown_table(scores[display_cols].head(20)))

    lines.extend(
        [
            "",
            "## Structural Audit: Confounders & Collider Protection",
            "",
        ]
    )
    if scores.empty:
        lines.append("_No structural audit rows generated._")
    else:
        audit_cols = [
            "feature",
            "target",
            "in_discovered_dag",
            "identification_status",
            "adjustment_set",
            "excluded_colliders",
            "excluded_mediators",
        ]
        lines.append(_markdown_table(scores[audit_cols].head(20)))

    lines.extend(
        [
            "",
            "## Regime-Dependent Heterogeneous Effects (CATE)",
            "",
        ]
    )
    if cate_regimes.empty:
        lines.append("_No heterogeneous CATE regime breakdown available._")
    else:
        lines.append(_markdown_table(cate_regimes.head(24)))

    lines.extend(
        [
            "",
            "## Causal DAG Edges",
            "",
        ]
    )
    if dag_edges.empty:
        lines.append("_No directed edges discovered or configured._")
    else:
        lines.append(_markdown_table(dag_edges.head(30)))

    lines.extend(
        [
            "",
            "## Visualizations",
            "",
            "### Naive Association vs. Causal ATE",
            "![Naive vs Causal Effects](causal_effects_comparison.png)",
            "",
            "### Causal Graph (DAG)",
            "![Causal DAG](causal_dag.png)",
            "",
        ]
    )
    return "\n".join(lines)


def _df_to_html_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "<p><em>No rows available.</em></p>"
    headers = "".join(f"<th>{html.escape(str(c))}</th>" for c in frame.columns)
    body_rows: list[str] = []
    for _, row in frame.iterrows():
        cells = "".join(
            f"<td>{html.escape('' if pd.isna(v) else str(v))}</td>" for v in row.tolist()
        )
        body_rows.append(f"<tr>{cells}</tr>")
    return (
        "<table class='data-table'>"
        f"<thead><tr>{headers}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table>"
    )


def _build_html_report(
    metadata: CausalInferenceRunMetadata,
    scores: pd.DataFrame,
    cate_regimes: pd.DataFrame,
    markdown_report: str,
) -> str:
    score_cols = [
        "feature",
        "target",
        "target_class",
        "naive_effect",
        "ate",
        "ate_ci_low",
        "ate_ci_high",
        "ate_p_value",
        "confounding_bias",
        "cate_std",
        "excluded_colliders",
        "placebo_pass",
        "rcc_pass",
        "subset_pass",
        "causal_grade",
    ]
    scores_html = _df_to_html_table(scores[score_cols].head(25) if not scores.empty else scores)
    cate_html = _df_to_html_table(cate_regimes.head(24) if not cate_regimes.empty else cate_regimes)
    details = _html_markdown_details(markdown_report)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="utf-8"/>
    <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
    <title>Causal Inference Profiling Report</title>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
            line-height: 1.6;
            margin: 2rem auto;
            max-width: 1240px;
            padding: 0 1.5rem;
            color: #1e293b;
            background-color: #f8fafc;
        }}
        h1, h2, h3 {{ color: #0f172a; margin-top: 1.5rem; }}
        .card {{
            background: #ffffff;
            border-radius: 8px;
            padding: 1.5rem;
            margin: 1.5rem 0;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.08);
            border: 1px solid #e2e8f0;
        }}
        .meta-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
            gap: 1rem;
            margin-top: 1rem;
        }}
        .meta-item {{
            background: #f1f5f9;
            padding: 0.75rem 1rem;
            border-radius: 6px;
        }}
        .meta-label {{ font-size: 0.8rem; color: #64748b; text-transform: uppercase; font-weight: 600; }}
        .meta-val {{ font-size: 1.05rem; color: #0f172a; font-weight: 600; margin-top: 0.25rem; }}
        .table-container {{ overflow-x: auto; margin: 1rem 0; }}
        table.data-table {{ border-collapse: collapse; width: 100%; font-size: 0.85rem; }}
        table.data-table th, table.data-table td {{ border: 1px solid #e2e8f0; padding: 7px 10px; text-align: left; }}
        table.data-table th {{ background-color: #f8fafc; font-weight: 600; color: #334155; }}
        table.data-table tr:nth-child(even) {{ background-color: #f8fafc; }}
        .chart-img {{ max-width: 100%; height: auto; border-radius: 6px; border: 1px solid #e2e8f0; margin-top: 0.75rem; }}
    </style>
</head>
<body>
    <h1>Causal Inference Profiling Report (DoWhy + EconML + Tigramite)</h1>

    <div class="card">
        <h2>Run Overview &amp; Causal Audit KPIs</h2>
        <div class="meta-grid">
            <div class="meta-item"><div class="meta-label">Evaluated Rows</div><div class="meta-val">{metadata.model_rows:,}</div></div>
            <div class="meta-item"><div class="meta-label">Estimator</div><div class="meta-val">{html.escape(metadata.estimator)}</div></div>
            <div class="meta-item"><div class="meta-label">Strong Causal</div><div class="meta-val">{metadata.strong_causal_count}</div></div>
            <div class="meta-item"><div class="meta-label">Moderate Causal</div><div class="meta-val">{metadata.moderate_causal_count}</div></div>
            <div class="meta-item"><div class="meta-label">Confounded</div><div class="meta-val">{metadata.confounded_count}</div></div>
            <div class="meta-item"><div class="meta-label">Collider Warnings</div><div class="meta-val">{metadata.collider_warnings}</div></div>
            <div class="meta-item"><div class="meta-label">Execution Time</div><div class="meta-val">{html.escape(metadata.execution_time)}</div></div>
        </div>
    </div>

    <div class="card">
        <h2>Causal Feature Rankings &amp; Refutation Audit</h2>
        <div class="table-container">{scores_html}</div>
    </div>

    <div class="card">
        <h2>Naive Association vs. Causal ATE</h2>
        <img class="chart-img" src="causal_effects_comparison.png" alt="Naive vs Causal ATE"/>
    </div>

    <div class="card">
        <h2>Causal Directed Acyclic Graph (DAG)</h2>
        <img class="chart-img" src="causal_dag.png" alt="Causal DAG"/>
    </div>

    <div class="card">
        <h2>Regime-Dependent Heterogeneous Treatment Effects (CATE)</h2>
        <div class="table-container">{cate_html}</div>
    </div>

    {details}
</body>
</html>
"""


class CausalInferenceModule:
    name = "causal_inference"

    def __init__(
        self,
        config: CausalInferenceConfig | None = None,
        progress: bool | None = None,
    ) -> None:
        self._explicit_config = config
        self.progress = progress

    def run(
        self,
        feature_csv: Path,
        label_csv: Path,
        output_dir: Path,
        join_key: str | None = None,
        targets: list[str] | None = None,
    ) -> ModuleResult:
        # Silence verbose DoWhy internal INFO logs during batch profiling
        logging.getLogger("dowhy").setLevel(logging.WARNING)

        start_time = time.perf_counter()
        config = _resolve_config(self._explicit_config)
        run_dir = output_dir / self.name
        run_dir.mkdir(parents=True, exist_ok=True)

        score_rows: list[dict[str, object]] = []
        dag_edge_rows: list[dict[str, object]] = []
        cate_regime_rows: list[dict[str, object]] = []
        primary_dag: nx.DiGraph | None = None
        primary_target_node: str | None = None

        with ModuleProgress(self.name, total=5, enabled=self.progress) as progress_bar:
            # Stage 1: Load & prepare
            features = _read_table_with_date_index(feature_csv)
            labels = _read_table_with_date_index(label_csv)
            merged, feature_columns, label_columns, join_strategy = _merge_inputs(
                features, labels, join_key
            )
            ignored = set(_date_columns([*feature_columns, *label_columns]))
            feature_columns = [c for c in feature_columns if c not in ignored]
            label_columns = [c for c in label_columns if c not in ignored]

            selected_targets = _select_targets(label_columns, targets)
            numeric_features = _numeric_feature_columns(
                merged, feature_columns, min_non_null=config.min_non_null
            )
            sampled = (
                _sample_rows(
                    merged[[*numeric_features, *selected_targets]],
                    max_rows=config.max_rows,
                    random_state=config.random_state,
                )
                if numeric_features and selected_targets
                else merged
            )
            progress_bar.step("load")

            # Stage 2 & 3: Per-target DAG discovery + DoWhy/EconML estimation
            pending_refutations: list[tuple[int, Any, Any, Any, float]] = []
            target_dags: list[tuple[str, nx.DiGraph]] = []

            for target_col in selected_targets:
                outcomes = _prepare_target_outcomes(sampled, target_col, config)
                for target_class, task, outcome_series in outcomes:
                    candidates = _screen_candidate_features(
                        sampled, numeric_features, outcome_series, config
                    )
                    if not candidates:
                        continue

                    target_node = (
                        target_col
                        if target_class == "continuous"
                        else f"{target_col}__{target_class}"
                    )
                    raw_sub = sampled[candidates].copy()
                    raw_sub[target_node] = outcome_series
                    raw_sub = raw_sub.dropna()
                    if len(raw_sub) < MIN_ESTIMATION_ROWS or raw_sub[target_node].nunique() < 2:
                        continue

                    std_sub = _standardize_frame(raw_sub, candidates)
                    if config.dag_edges or (config.graph_mode == "config" and config.confounders):
                        # Map target_col edges to target_node when class-expanded
                        mapped_edges = tuple(
                            (
                                target_node if s == target_col else s,
                                target_node if d == target_col else d,
                            )
                            for s, d in config.dag_edges
                        )
                        mapped_cfg = CausalInferenceConfig(
                            **{**asdict(config), "dag_edges": mapped_edges}
                        )
                        dag, edges = _build_user_dag(
                            [*candidates, target_node], target_node, mapped_cfg
                        )
                    else:
                        dag, edges = _discover_dag_pcmci(std_sub, candidates, target_node, config)

                    dag_edge_rows.extend(edges)
                    target_dags.append((target_node, dag))
                    if primary_dag is None:
                        primary_dag = dag
                        primary_target_node = target_node

                    for feat in candidates:
                        try:
                            row, model, estimand, estimate, regimes = _estimate_single_treatment(
                                data=std_sub,
                                raw_feature_data=raw_sub,
                                global_dag=dag,
                                feature_cols=candidates,
                                treatment=feat,
                                outcome=target_node,
                                target_name=target_col,
                                target_class=target_class,
                                task=task,
                                config=config,
                            )
                            row_idx = len(score_rows)
                            score_rows.append(row)
                            cate_regime_rows.extend(regimes)
                            ate_val = float(row["ate"]) if row["ate"] is not None else 0.0
                            pending_refutations.append(
                                (row_idx, model, estimand, estimate, ate_val)
                            )
                        except Exception:
                            continue

            progress_bar.step("discover")
            progress_bar.step("estimate")

            # Stage 4: DoWhy Refutation tests on top-R ranked pairs by |ATE|
            ranked_for_refute = sorted(
                pending_refutations, key=lambda item: abs(item[4]), reverse=True
            )[: config.max_refute_candidates]

            for row_idx, model, estimand, estimate, ate_val in ranked_for_refute:
                ref_res = _run_refuters(model, estimand, estimate, ate_val, config)
                score_rows[row_idx].update(ref_res)

            for row in score_rows:
                row["causal_grade"] = _assign_causal_grade(
                    naive_effect=float(row["naive_effect"] or 0.0),
                    naive_p_value=float(
                        row["naive_p_value"] if row["naive_p_value"] is not None else 1.0
                    ),
                    ate=float(row["ate"] or 0.0),
                    ate_p_value=float(
                        row["ate_p_value"] if row["ate_p_value"] is not None else 1.0
                    ),
                    ate_ci_low=(
                        float(row["ate_ci_low"]) if row["ate_ci_low"] is not None else None
                    ),
                    ate_ci_high=(
                        float(row["ate_ci_high"]) if row["ate_ci_high"] is not None else None
                    ),
                    reverse_causality=bool(row["reverse_causality"]),
                    placebo_pass=row["placebo_pass"]
                    if isinstance(row["placebo_pass"], bool)
                    else None,
                    rcc_pass=row["rcc_pass"] if isinstance(row["rcc_pass"], bool) else None,
                    subset_pass=row["subset_pass"]
                    if isinstance(row["subset_pass"], bool)
                    else None,
                    alpha=config.significance_level,
                )

            progress_bar.step("refute")

            # Stage 5: Sort & persist artifacts
            grade_order = {
                "STRONG_CAUSAL": 0,
                "MODERATE_CAUSAL": 1,
                "CONFOUNDED": 2,
                "COLLIDER_RISK": 3,
                "SPURIOUS": 4,
            }
            scores_df = pd.DataFrame(score_rows, columns=CAUSAL_SCORE_COLUMNS)
            if not scores_df.empty:
                scores_df["_grade_rank"] = scores_df["causal_grade"].map(grade_order).fillna(9)
                scores_df["_abs_ate"] = scores_df["ate"].fillna(0.0).abs()
                scores_df = (
                    scores_df.sort_values(by=["_grade_rank", "_abs_ate"], ascending=[True, False])
                    .drop(columns=["_grade_rank", "_abs_ate"])
                    .reset_index(drop=True)
                )

            dag_edges_df = pd.DataFrame(dag_edge_rows, columns=DAG_EDGE_COLUMNS)
            cate_regimes_df = pd.DataFrame(cate_regime_rows, columns=CATE_REGIME_COLUMNS)

            elapsed = _format_duration(time.perf_counter() - start_time)
            collider_warnings = (
                int(
                    scores_df["excluded_colliders"].fillna("").str.strip().ne("").sum()
                    + scores_df["reverse_causality"].fillna(False).astype(bool).sum()
                )
                if not scores_df.empty
                else 0
            )

            metadata = CausalInferenceRunMetadata(
                module=self.name,
                created_at=datetime.now(UTC).isoformat(),
                execution_time=elapsed,
                feature_csv=str(feature_csv),
                label_csv=str(label_csv),
                join_strategy=join_strategy,
                feature_shape=DatasetShape(rows=len(features), columns=features.shape[1]),
                label_shape=DatasetShape(rows=len(labels), columns=labels.shape[1]),
                merged_shape=DatasetShape(rows=len(merged), columns=merged.shape[1]),
                model_rows=len(sampled),
                graph_mode="user_config" if config.dag_edges else config.graph_mode,
                estimator=config.estimator,
                tau_max=config.tau_max,
                pc_alpha=config.pc_alpha,
                features=numeric_features,
                targets=selected_targets,
                evaluated_pairs=len(scores_df),
                strong_causal_count=int((scores_df["causal_grade"] == "STRONG_CAUSAL").sum())
                if not scores_df.empty
                else 0,
                moderate_causal_count=int((scores_df["causal_grade"] == "MODERATE_CAUSAL").sum())
                if not scores_df.empty
                else 0,
                confounded_count=int((scores_df["causal_grade"] == "CONFOUNDED").sum())
                if not scores_df.empty
                else 0,
                collider_warnings=collider_warnings,
                spurious_count=int((scores_df["causal_grade"] == "SPURIOUS").sum())
                if not scores_df.empty
                else 0,
            )

            scores_csv = _write_csv(run_dir / "causal_scores.csv", scores_df)
            edges_csv = _write_csv(run_dir / "causal_dag_edges.csv", dag_edges_df)
            cate_csv = _write_csv(run_dir / "causal_cate_regimes.csv", cate_regimes_df)
            effects_png = _render_effects_comparison_chart(
                scores_df, run_dir / "causal_effects_comparison.png"
            )
            dag_png = _render_causal_dag_chart(
                primary_dag, scores_df, primary_target_node, run_dir / "causal_dag.png"
            )

            markdown_report = _build_markdown_report(
                metadata, scores_df, dag_edges_df, cate_regimes_df
            )
            report_md = run_dir / "report.md"
            report_md.write_text(markdown_report, encoding="utf-8")

            html_report = _build_html_report(metadata, scores_df, cate_regimes_df, markdown_report)
            report_html = run_dir / "report.html"
            report_html.write_text(html_report, encoding="utf-8")

            summary_payload = {
                "metadata": asdict(metadata),
                "top_causal_features": scores_df.head(10).to_dict(orient="records"),
            }
            summary_json = _write_json(run_dir / "summary.json", summary_payload)
            progress_bar.step("report")

        artifacts = [
            report_md,
            report_html,
            summary_json,
            scores_csv,
            edges_csv,
            cate_csv,
            effects_png,
            dag_png,
        ]
        return ModuleResult(report_dir=run_dir, artifacts=artifacts)
