# Agent Guide

This file is generated from project documentation. Do not edit it directly.


## Repository Guidelines

#### Project Structure & Module Organization

`fl-data-profiling` is a Python 3.12 package for profiling relationships and predictive power between feature datasets (`feature.parquet` / `feature.csv`) and label datasets (`label.csv` / `label.parquet`). 

Source code lives in `src/fldataprofiler/`:
- `cli.py`: provides the CLI entry point (`fldataprofiler`).
- `registry.py`: manages registration, lookup, and aliasing of all profiling modules.
- `utils.py`: common data loading (`.csv`, `.parquet`), datetime indexing, merging, type casting, markdown/HTML rendering, and row limit/full mode context managers.
- `modules/`: contains 25 profiling modules implementing `ProfilingModule` interface (`run(feature_csv, label_csv, output_dir, join_key, targets) -> ModuleResult`).
- `modules/base.py`: defines `ProfilingModule` protocol and `ModuleResult` dataclass.
- `modules/progress.py`: provides progress reporting utilities across module stages.
- `modules/time_series_scoring.py`: common walk-forward splitting and scoring engine.

Tests are in `tests/`, human-facing documentation in `docs/`, datasets in `datasets/`, utility scripts in `scripts/`, and generated outputs in `reports/`.

#### Build, Test, and Development Commands

- `uv sync --dev`: install runtime and development dependencies from `pyproject.toml` and `uv.lock`.
- `uv run pytest`: run the full test suite.
- `uv run pytest tests/test_input_formats.py -q`: run only input format and CLI tests.
- `uv run fldataprofiler fit datasets/feature.parquet datasets/label.csv --module statistics`: run profiling via CLI.
- `uv run fldataprofiler fit datasets/feature.parquet datasets/label.csv --module xgboost --full`: run ML profiling without subsampling.

#### Coding Style & Naming Conventions

Use standard Python style with 4-space indentation, explicit imports, and typed function signatures (`from __future__ import annotations`). Public modules, functions, and variables use `snake_case`; classes use `PascalCase`; tests use `test_*` names. 

Modules must implement `run(...) -> ModuleResult` and declare `name: str`. Generated artifacts must include `report.md`, `report.html`, `summary.json`, and module-specific `*.csv` / `*.png` files.

#### Testing Guidelines

The project uses `pytest`. Add or update tests in `tests/` corresponding to module behaviors:
- `tests/test_input_formats.py`: tests file parsing, parquet support, join keys, `--limit`, and `--full`.
- `tests/test_alphalens_analysis.py`: tests factor tearsheet analysis end-to-end.
- `tests/test_feature_scoring_modules.py`: tests feature selection and scoring modules.
- `tests/test_kmean.py`, `tests/test_visual_regions.py`, `tests/test_xgboost.py`, `tests/test_signal_analysis.py`, etc.: test specific module calculations.

Tests should use small synthetic DataFrames with `Date`, features, and targets to ensure fast execution.

#### Test Performance Guidelines

- Put fast, narrow unit tests around individual calculation functions before running end-to-end pipeline tests.
- For TDD and debugging, first run the smallest relevant test selection, such as `uv run pytest tests/test_input_formats.py::InputFormatTests::test_cli_limit_applies_to_feature_and_label_reads -q`.
- Do NOT run heavy end-to-end tests repeatedly during intermediate code editing.

#### Commit & Pull Request Guidelines

- Keep commit messages short, clear, and imperative (e.g. `add --full CLI flag`, `rename alphalens documentation`, `update module registry`).

#### Agent-Specific Instructions

- Check `git status --short` before editing to avoid overwriting unrelated user changes.
- Ensure all file links use markdown clickable format (`[file.py](file:///path/to/file.py)`).\n
# Project Rules & Development Conventions

## 1. Keep Structure & Registry In Sync
Any change that adds, removes, or renames profiling modules in `src/fldataprofiler/modules/` must update:
- `src/fldataprofiler/registry.py` (Registry dictionary and module loader).
- `docs/.ai/STRUCTURE.md` and `docs/README.md`.
- Matching documentation file in `docs/<module>.md`.

## 2. Standardized Module Interface
All profiling modules must implement the `ProfilingModule` interface:
```python
def run(
    self,
    feature_csv: Path,
    label_csv: Path,
    output_dir: Path,
    join_key: str | None = None,
    targets: list[str] | None = None,
) -> ModuleResult:
    ...
```
And return `ModuleResult(report_dir=run_dir, artifacts=artifacts)`.

## 3. Standard Artifact Output Contract
Every module must generate the following standard artifacts in `reports/<module>/`:
- `report.md`: Markdown summary report.
- `report.html`: Interactive web report.
- `summary.json`: JSON metadata and top metrics.
- `*.csv`: Tabular scoring data (e.g. `feature_scores.csv`, `top_features.csv`, `kmean_results.csv`).

## 4. Full vs Subsampled Data Respect
Modules that utilize internal row limits (`MAX_ROWS`) must check `_FULL_ROW_MODE.get()` from `fldataprofiler.utils` so that `--full` correctly disables downsampling across all stages.

## 5. Run Targeted Tests First
When developing or debugging, run targeted tests (e.g. `uv run pytest tests/test_input_formats.py -q`). Do not run heavy end-to-end extraction tests repeatedly unless verifying full release readiness.

## 6. Do Not Run `fldataprofiler fit`
AI agents must **NEVER** execute `fldataprofiler fit` (or `uv run fldataprofiler fit ...`) commands, as running profiling on full datasets can consume excessive RAM (gigabytes) and long computation time. Use fast, targeted unit tests in `tests/` with small synthetic test fixtures instead.\n
# Project Structure

```text
.
├── README.md                         # Main user guide and quick start.
├── AGENTS.md                         # Consolidated instructions for AI agents.
├── GEMINI.md                         # Consolidated instructions for Gemini CLI.
├── CLAUDE.md                         # Consolidated instructions for Claude Code.
├── pyproject.toml                    # Package metadata, dependencies, scripts.
├── uv.lock                           # Pinned dependencies for uv.
│
├── docs/                             # Comprehensive project & module documentation.
│   ├── README.md                     # Master index and module taxonomy.
│   │
│   ├── .ai/                          # Agent documentation and development guides.
│   │   ├── AI_AGENT_GUIDELINE.md     # Guidelines for AI agent development.
│   │   ├── CONFIGURATION.md          # CLI options and join/subsampling configuration.
│   │   ├── FEATURES_OVERVIEW.md      # High-level capabilities overview.
│   │   ├── GIT_CONVENTIONS.md        # Git workflow and commit conventions.
│   │   ├── INSTALLATION.md           # Setup instructions for uv and pip.
│   │   ├── MODULES.md                # Catalog of all 25 profiling modules.
│   │   ├── REF.md                    # Reference links and paper citations.
│   │   ├── RESOURCES.md              # Pointers to internal documentation and scripts.
│   │   ├── RULE.md                   # Project rules and conventions.
│   │   ├── STRUCTURE.md              # This repository architecture guide.
│   │   └── USAGE.md                  # CLI and Python API usage examples.
│   │
│   ├── alphalens.md                  # Factor tearsheet analysis documentation.
│   ├── autogluon.md                  # AutoGluon AutoML documentation.
│   ├── boruta.md                     # Boruta feature selection documentation.
│   ├── causal_inference.md           # Causal inference (DoWhy + EconML + Tigramite) documentation.
│   ├── eda.md                        # Exploratory data analysis documentation.
│   ├── feature_interactions.md       # Pairwise feature interaction documentation.
│   ├── flaml.md                      # FLAML AutoML documentation.
│   ├── information_coefficient.md    # Walk-forward IC scoring documentation.
│   ├── kmean.md                      # 2D KMeans clustering documentation.
│   ├── lightgbm.md                   # LightGBM feature importance documentation.
│   ├── mrmr.md                       # mRMR feature selection documentation.
│   ├── mutual_information.md         # Mutual information documentation.
│   ├── permutation_importance_ts.md  # Time-series permutation importance docs.
│   ├── probability.md                # 20-bin Quantile Conditional Probability & WoE/IV docs.
│   ├── probability_2d.md             # 2D Joint Probability Heatmap & Sweet Spots docs.
│   ├── probability_coverage.md       # 2D High-Probability Region & Matrix Coverage docs.
│   ├── probability_3d.md             # 3D Joint Probability & Hyper Sweet Spots docs.
│   ├── probability_bayes.md          # Bayesian Probability & Credible Intervals docs.
│   ├── probability_drift.md          # Probability drift, PSI & Alpha stability docs.
│   ├── probability_kellycriterion.md # Kelly Criterion & Position Sizing docs.
│   ├── probability_markov.md         # Sequential State-Transition & Markov Probability docs.
│   ├── probability_prim.md           # PRIM Bump Hunting & High-Probability Rule extraction docs.
│   ├── probability_scorecard.md      # Multivariate WoE & Bayesian Log-Odds Scorecard docs.
│   ├── pycaret.md                    # PyCaret AutoML documentation.
│   ├── regime_scoring.md             # Regime-based feature scoring documentation.
│   ├── regularized_linear.md         # Regularized linear regression docs.
│   ├── scipy.md                      # SciPy statistical testing documentation.
│   ├── shap.md                       # SHAP values interpretability docs.
│   ├── signal_analysis.md            # Trading signal analysis documentation.
│   ├── sklearn.md                    # Scikit-Learn baseline documentation.
│   ├── stability_selection.md        # Stability selection documentation.
│   ├── statistics.md                 # Descriptive statistics documentation.
│   ├── statsmodels.md                # OLS/Logit econometric documentation.
│   ├── timeseries_importance.md      # Unified time-series importance docs.
│   ├── visual_regions.md             # 2D visual decision region rule docs.
│   └── xgboost.md                    # XGBoost gradient boosting documentation.
│
├── datasets/                         # Sample datasets and generated data.
│   ├── VN30F1M_5m.csv                # Sample raw OHLCV price bars.
│   ├── feature.parquet               # Extracted features dataset.
│   └── label.csv                     # Extracted classification/regression labels.
│
├── src/                             # Python package source root.
│   └── fldataprofiler/               # Main package module.
│       ├── __init__.py               # Package exports.
│       ├── cli.py                    # CLI argument parser and entry point (fit & prune).
│       ├── feature_pruner.py         # Feature pruning & multicollinearity engine.
│       ├── registry.py               # Module registry and factory.
│       ├── utils.py                  # Data ingestion, indexing, and rendering helpers.
│   │
│   └── modules/                      # 30 Profiling Module Implementations.
│       ├── __init__.py               # Module package marker.
│       ├── base.py                   # ProfilingModule protocol & ModuleResult.
│       ├── progress.py               # Shared progress reporting bar.
│       ├── time_series_scoring.py    # Walk-forward scoring engine.
│       ├── alphalens_analysis.py     # Alphalens factor analysis module.
│       ├── automl_autogluon.py       # AutoGluon tabular predictor module.
│       ├── automl_flaml.py           # FLAML lightweight AutoML module.
│       ├── automl_pycaret.py         # PyCaret low-code AutoML module.
│       ├── boruta.py                 # Boruta all-relevant selection module.
│       ├── causal_inference.py       # Causal inference (DoWhy + EconML + Tigramite) module.
│       ├── eda.py                    # Exploratory data analysis module.
│       ├── feature_interactions.py   # Pairwise feature interaction module.
│       ├── information_coefficient.py# Walk-forward IC module.
│       ├── kmean.py                  # 2D KMeans clustering module.
│       ├── lightgbm.py               # LightGBM feature importance module.
│       ├── mrmr.py                   # mRMR selection module.
│       ├── mutual_information.py     # Mutual Information scoring module.
│       ├── permutation_importance_ts.py # Time-series permutation module.
│       ├── probability.py            # 20-bin Quantile Conditional Probability & WoE/IV module.
│       ├── probability_2d.py         # 2D Joint Probability Heatmap & Sweet Spots module.
│       ├── probability_coverage.py   # 2D High-Probability Region & Matrix Coverage module.
│       ├── probability_3d.py         # 3D Joint Probability & Hyper Sweet Spots module.
│       ├── probability_bayes.py      # Bayesian Probability & Credible Intervals module.
│       ├── probability_drift.py      # Probability drift, PSI & Alpha stability module.
│       ├── probability_kellycriterion.py # Kelly Criterion & Position Sizing module.
│       ├── probability_markov.py     # Sequential State-Transition & Markov Probability module.
│       ├── probability_prim.py       # PRIM Bump Hunting & High-Probability Rule extraction module.
│       ├── probability_scorecard.py  # Multivariate WoE & Bayesian Log-Odds Scorecard module.
│       ├── regime_scoring.py         # Market regime scoring module.
│       ├── regularized_linear.py     # Lasso/Ridge regularized linear module.
│       ├── scipy.py                  # SciPy hypothesis testing module.
│       ├── shap.py                   # TreeSHAP value attribution module.
│       ├── signal_analysis.py        # Trading signal analysis module.
│       ├── sklearn.py                # Scikit-Learn baseline module.
│       ├── stability_selection.py    # Stability selection module.
│       ├── statistics.py             # Descriptive statistics module.
│       ├── statsmodels.py            # Econometric OLS/Logit module.
│       ├── timeseries_importance.py  # Unified time-series importance module.
│       ├── visual_regions.py         # 2D decision region rule module.
│       └── xgboost.py                # XGBoost gradient boosting module.
│
├── reports/                          # Default directory for generated run artifacts.
├── scripts/                          # Utility and data preparation shell scripts.
│   ├── generate_agents_markdown.sh   # Rebuilds AGENTS.md, GEMINI.md, CLAUDE.md from docs/.ai/
│   ├── prepare_datasets.sh           # Downloads OHLCV data, generates features & labels.
│   └── run_modules.sh                # Sequentially executes profiling modules.
│
└── tests/                            # Automated test suite.
    ├── test_alphalens_analysis.py    # Tests for alphalens module.
    ├── test_automl.py                # Tests for AutoML modules.
    ├── test_causal_inference.py      # Tests for causal_inference module.
    ├── test_cli_prune.py             # Tests for prune CLI command.
    ├── test_eda.py                   # Tests for EDA module.
    ├── test_feature_pruner.py        # Tests for feature pruning engine.
    ├── test_feature_scoring_modules.py # Tests for feature selection modules.
    ├── test_html_reports.py          # Tests for HTML report rendering.
    ├── test_input_formats.py         # Tests for CLI, parquet, limit, full flag.
    ├── test_kmean.py                 # Tests for KMeans module.
    ├── test_probability.py           # Tests for probability module.
    ├── test_probability_2d.py        # Tests for probability_2d module.
    ├── test_probability_coverage.py  # Tests for probability_coverage module.
    ├── test_probability_3d.py        # Tests for probability_3d module.
    ├── test_probability_bayes.py     # Tests for probability_bayes module.
    ├── test_probability_drift.py     # Tests for probability_drift module.
    ├── test_probability_kellycriterion.py # Tests for probability_kellycriterion module.
    ├── test_probability_markov.py    # Tests for probability_markov module.
    ├── test_probability_prim.py      # Tests for probability_prim module.
    ├── test_probability_scorecard.py # Tests for probability_scorecard module.
    ├── test_signal_analysis.py       # Tests for signal analysis module.
    ├── test_time_series_scoring.py   # Tests for walk-forward scoring.
    ├── test_visual_regions.py        # Tests for visual regions module.
    └── test_xgboost.py               # Tests for XGBoost module.
```\n
# FL Data Profiling Git & Commit Conventions

This document establishes the Git workflow, commit message standards, branch naming rules, and pull request conventions for the `fl-data-profiling` repository.

---

## 1. Commit Message Format

FL Data Profiling enforces the following structured commit message format:

```
<branch>(v<version>): <short summary in lowercase>

[optional body providing detailed context, rationale, or breaking changes]

[optional footer(s) such as Closes #123, Refs #456]
```

### Components
1. **`<branch>`**: The current working branch name (e.g. `develop`, `feature/probability-coverage`, `main`).
2. **`v<version>`**: The exact project version defined in `pyproject.toml` (under `[project].version`, prefixed with `v`, e.g. `version = "0.1.0"` $\rightarrow$ `v0.1.0`).
   - **Source of Truth**: Always extract directly from `pyproject.toml`.
   - **No Version Guessing**: Do not calculate or predict future release versions (no `next_tag` or `next_version`). Always use the active version currently declared in `pyproject.toml`.
3. **`<short summary in lowercase>`**: Concise imperative description of the change starting with a lowercase letter (no trailing period).

### Examples
- `develop(v0.1.0): initial release with core pipeline and base modules`
- `develop(v0.1.0): add probability_coverage module and reports`
- `feature/probability-drift(v0.1.0): implement psi and alpha stability metrics`
- `main(v0.1.0): release fl-data-profiling suite`

### Rules & Formatting
- **Subject line length**: Maximum 72 characters.
- **Tense & Mood**: Use imperative present tense ("add", "fix", "update", NOT "added", "fixing").
- **Case**: Summary starts with a lowercase letter.
- **No trailing period**: Do not end the subject line with a period `.`.

---

## 2. Branch Naming Conventions

All branch names must be lowercase, hyphen-separated, and prefixed with the category:

```
<prefix>/<short-description>
```

### Branch Prefixes:
- `feature/<name>`: New profiling modules or features (e.g. `feature/probability-coverage`, `feature/feature-pruner`)
- `fix/<issue>`: Bug fixes (e.g. `fix/cli-limit-handling`, `fix/nan-handling-statsmodels`)
- `perf/<target>`: Performance optimizations (e.g. `perf/vectorize-time-series-split`)
- `docs/<topic>`: Documentation enhancements (e.g. `docs/update-modules-catalog`)
- `refactor/<scope>`: Code refactoring (e.g. `refactor/modularize-progress-bar`)

---

## 3. Workflow & Invariants

1. **Atomic Commits**: Each commit should represent a single logical change that passes all tests and linter checks.
2. **Pre-Commit Verification**:
   Before committing, always run targeted tests and linters:
   ```bash
   uv run pytest tests/test_input_formats.py -q
   uv run ruff check .
   uv run ruff format --check .
   ```
   *(Note: AI agents must **NEVER** run `fldataprofiler fit` on full datasets. Run targeted unit tests with synthetic fixtures).*
3. **AI Documentation Sync**:
   When any file in `docs/.ai/` is created or modified, always compile the master documentation:
   ```bash
   bash scripts/generate_agents_markdown.sh
   ```
   and keep the auto-generated `AGENTS.md`, `GEMINI.md`, and `CLAUDE.md` in sync with the source docs.
4. **Gitignore Verification Before Commits**:
   Always check all `.gitignore` files (root `.gitignore` and any subfolder `.gitignore`) before staging or committing any file. Never force-add (`git add -f`) or commit files and directories that match `.gitignore` rules (such as `.venv`, cached files, `reports/`, datasets, `insights/`, `notebooks/`, or `.superpowers`).
