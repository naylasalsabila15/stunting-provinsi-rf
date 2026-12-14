"""Training-fold preprocessing, nested evaluation, and Random Forest interpretation."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Mapping, Union

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


RANDOM_SEED = 42
REFERENCE_YEAR = 2024
CHRONIC_THRESHOLD = 20.0
CHRONIC_CLASS = 1
RANDOM_FOREST = "Random Forest"
LOGISTIC_REGRESSION = "Logistic Regression"
DECISION_TREE = "Decision Tree"
DUMMY_CLASSIFIER = "Dummy Classifier"

PROVINCE_COLUMN = "38 Provinsi"
OUTCOME_COLUMN = "Prevalensi Stunting (%)"
PREDICTOR_COLUMNS = {
    "ANC K4 (%)": "anc_k4",
    "Persentase Ibu Hamil <21 Tahun (%)": "ibu_usia_muda",
    "TTD Diminum ?90 Tablet (%)": "tablet_tambah_darah",
    "Akses Air Minum Layak Dasar (%)": "akses_air_minum",
    "Akses Sanitasi Layak Sendiri (%)": "akses_sanitasi",
    "Penerima Program Bantuan Beras (%)": "bantuan_beras",
    "Persentase Penduduk Miskin (P0) Menurut Provinsi dan Daerah (Persen)": "persen_miskin",
    "Pengeluaran": "pengeluaran_per_kapita",
    "Rata-Rata Lama Sekolah Penduduk Umur 15 Tahun ke Atas Menurut Provinsi": "rata_lama_sekolah",
    "Ketidak Cukupan Pangan (2024)": "prevalensi_pou",
}

ParameterValue = Union[int, float, None]
Configuration = dict[str, ParameterValue]


@dataclass(frozen=True)
class DatasetBundle:
    X: pd.DataFrame
    y: np.ndarray
    provinces: tuple[str, ...]
    prevalence: tuple[float, ...]
    reference_year: int = REFERENCE_YEAR
    threshold: float = CHRONIC_THRESHOLD

    @property
    def feature_names(self) -> tuple[str, ...]:
        return tuple(self.X.columns)

    @property
    def source_missing_count(self) -> int:
        return int(self.X.isna().to_numpy().sum())


@dataclass(frozen=True)
class ModelSpec:
    estimator: BaseEstimator
    configurations: tuple[Configuration, ...]
    scale: bool = False
    tune: bool = True

    def build_pipeline(self, parameters: Mapping[str, ParameterValue]) -> Pipeline:
        steps = [("imputer", SimpleImputer(strategy="median", keep_empty_features=True))]
        if self.scale:
            steps.append(("scaler", StandardScaler()))
        steps.append(("model", clone(self.estimator).set_params(**parameters)))
        return Pipeline(steps)


def load_dataset(path: str | Path) -> DatasetBundle:
    """Read the province rows and preserve predictor missingness for fold-wise imputation."""
    source = pd.read_csv(path, sep=";", dtype=str, encoding="utf-8-sig")
    province_names = source[PROVINCE_COLUMN].fillna("").str.strip()
    province_rows = province_names.ne("") & province_names.str.upper().ne("INDONESIA")
    provinces = tuple(province_names.loc[province_rows])
    if not provinces or len(provinces) != len(set(provinces)):
        raise ValueError("Expected unique, non-empty province names.")

    numeric = source.loc[province_rows, [*PREDICTOR_COLUMNS, OUTCOME_COLUMN]].apply(
        lambda values: pd.to_numeric(
            values.str.strip().replace({"": np.nan, "-": np.nan}).str.replace(",", ".", regex=False)
        )
    )
    numeric = numeric.astype(float).reset_index(drop=True)
    prevalence = numeric.pop(OUTCOME_COLUMN).to_numpy()
    if not np.isfinite(prevalence).all():
        raise ValueError("Every province must have a finite stunting prevalence.")
    if np.isinf(numeric.to_numpy()).any():
        raise ValueError("Predictors must be finite or missing.")
    return DatasetBundle(
        X=numeric.rename(columns=PREDICTOR_COLUMNS),
        y=(prevalence >= CHRONIC_THRESHOLD).astype(int),
        provinces=provinces,
        prevalence=tuple(prevalence.tolist()),
    )


def build_model_specs() -> dict[str, ModelSpec]:
    """Return the model grids in the order used to break selection ties."""
    return {
        RANDOM_FOREST: ModelSpec(
            estimator=RandomForestClassifier(class_weight="balanced", random_state=RANDOM_SEED),
            configurations=tuple(
                {"n_estimators": trees, "max_depth": depth, "min_samples_leaf": leaf}
                for trees, depth, leaf in product([50, 100, 200], [3, 5, None], [1, 2, 3])
            ),
        ),
        LOGISTIC_REGRESSION: ModelSpec(
            estimator=LogisticRegression(
                class_weight="balanced", penalty="l2", solver="liblinear", random_state=RANDOM_SEED
            ),
            configurations=tuple({"C": value} for value in [0.01, 0.1, 1, 10, 100]),
            scale=True,
        ),
        DECISION_TREE: ModelSpec(
            estimator=DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_SEED),
            configurations=tuple(
                {"max_depth": depth, "min_samples_leaf": leaf}
                for depth, leaf in product([2, 3, 5, None], [1, 2, 3, 4])
            ),
        ),
        DUMMY_CLASSIFIER: ModelSpec(
            estimator=DummyClassifier(strategy="most_frequent"),
            configurations=({},),
            tune=False,
        ),
    }


from math import sqrt
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import LeaveOneOut, StratifiedKFold


@dataclass(frozen=True)
class CandidateScore:
    parameters: Configuration
    chronic_recall: float
    balanced_accuracy: float
    accuracy: float


@dataclass(frozen=True)
class SelectionResult:
    parameters: Configuration
    selected_index: int
    candidates: tuple[CandidateScore, ...]


@dataclass(frozen=True)
class Prediction:
    model: str
    sample_index: int
    province: str
    actual: int
    predicted: int
    chronic_probability: float
    selected_parameters: Configuration


@dataclass(frozen=True)
class ModelMetrics:
    model: str
    accuracy: float
    balanced_accuracy: float
    chronic_precision: float
    chronic_recall: float
    chronic_f1: float
    auc_roc: float
    accuracy_wilson_95: tuple[float, float] | None = None
    chronic_recall_wilson_95: tuple[float, float] | None = None


@dataclass(frozen=True)
class ComparisonResult:
    first_only_correct: int
    second_only_correct: int
    p_value: float


@dataclass(frozen=True)
class EvaluationBundle:
    predictions: tuple[Prediction, ...]
    metrics: tuple[ModelMetrics, ...]
    comparisons: dict[str, ComparisonResult]


@dataclass(frozen=True)
class InterpretationBundle:
    pipeline: Pipeline
    selection: SelectionResult
    feature_names: tuple[str, ...]
    feature_importances: np.ndarray
    shap_values: np.ndarray
    shap_base_values: np.ndarray


def select_configuration(X: pd.DataFrame, y: np.ndarray, spec: ModelSpec) -> SelectionResult:
    """Rank configurations by pooled out-of-fold predictions on training data only."""
    y = np.asarray(y, dtype=int)
    if not spec.tune:
        return SelectionResult(dict(spec.configurations[0]), 0, ())
    if min(np.bincount(y, minlength=2)) < 5:
        raise ValueError('Five-fold stratification requires at least five observations per class.')
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED).split(X, y))
    scores = []
    for parameters in spec.configurations:
        predicted = np.empty(len(y), dtype=int)
        for train, valid in folds:
            model = spec.build_pipeline(parameters)
            model.fit(X.iloc[train], y[train])
            predicted[valid] = model.predict(X.iloc[valid])
        scores.append(CandidateScore(dict(parameters), float(recall_score(y, predicted, zero_division=0)),
                                     float(balanced_accuracy_score(y, predicted)), float(accuracy_score(y, predicted))))
    best = max(range(len(scores)), key=lambda i: (scores[i].chronic_recall, scores[i].balanced_accuracy, scores[i].accuracy, -i))
    return SelectionResult(dict(spec.configurations[best]), best, tuple(scores))


def wilson_interval(successes: int, total: int) -> tuple[float, float]:
    if total <= 0 or not 0 <= successes <= total:
        raise ValueError('Require total > 0 and 0 <= successes <= total.')
    z = 1.959963984540054
    p = successes / total
    denom = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    radius = z * sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return max(0.0, center - radius), min(1.0, center + radius)


def paired_mcnemar(actual, first_predictions, second_predictions) -> ComparisonResult:
    actual, first, second = map(np.asarray, (actual, first_predictions, second_predictions))
    if actual.ndim != 1 or actual.shape != first.shape or actual.shape != second.shape:
        raise ValueError('Actual and prediction arrays must be aligned one-dimensional arrays.')
    correct_first, correct_second = first == actual, second == actual
    b = int(np.sum(correct_first & ~correct_second))
    c = int(np.sum(~correct_first & correct_second))
    p = float(binomtest(min(b, c), b + c, 0.5).pvalue) if b + c else 1.0
    return ComparisonResult(b, c, p)


def _evaluate_outer_fold(dataset, name, spec, train, test):
    X, y = dataset.X, np.asarray(dataset.y, dtype=int)
    selection = select_configuration(X.iloc[train], y[train], spec)
    model = spec.build_pipeline(selection.parameters)
    model.fit(X.iloc[train], y[train])
    probabilities = model.predict_proba(X.iloc[test])[0]
    classes = model.named_steps['model'].classes_
    positive = np.flatnonzero(classes == CHRONIC_CLASS)
    probability = float(probabilities[positive[0]]) if len(positive) else 0.0
    i = int(test[0])
    return Prediction(name, i, dataset.provinces[i], int(y[i]),
                      int(model.predict(X.iloc[test])[0]), probability, selection.parameters)


def nested_evaluate(dataset: DatasetBundle, specs: dict[str, ModelSpec] | None = None) -> EvaluationBundle:
    specs = build_model_specs() if specs is None else specs
    X, y = dataset.X, np.asarray(dataset.y, dtype=int)
    if len(X) != len(y) or len(y) != len(dataset.provinces) or set(y) != {0, 1}:
        raise ValueError('Dataset must contain aligned observations from both classes.')
    folds = list(LeaveOneOut().split(X))
    predictions, metrics, by_model = [], [], {}
    for name, spec in specs.items():
        from joblib import Parallel, delayed
        print(f"Evaluating {name}: {len(folds)} outer folds", flush=True)
        rows = Parallel(n_jobs=6, verbose=5)(
            delayed(_evaluate_outer_fold)(dataset, name, spec, train, test)
            for train, test in folds
        )
        predictions.extend(rows)
        by_model[name] = rows
        pred = np.array([r.predicted for r in rows])
        prob = np.array([r.chronic_probability for r in rows])
        accuracy_interval = recall_interval = None
        if name == RANDOM_FOREST:
            accuracy_interval = wilson_interval(int(np.sum(pred == y)), len(y))
            recall_interval = wilson_interval(int(np.sum((pred == 1) & (y == 1))), int(np.sum(y == 1)))
        metrics.append(ModelMetrics(name, float(accuracy_score(y, pred)), float(balanced_accuracy_score(y, pred)),
                                    float(precision_score(y, pred, zero_division=0)), float(recall_score(y, pred, zero_division=0)),
                                    float(f1_score(y, pred, zero_division=0)), float(roc_auc_score(y, prob)), accuracy_interval, recall_interval))
    comparisons = {}
    if RANDOM_FOREST in by_model:
        rf = [r.predicted for r in by_model[RANDOM_FOREST]]
        for name, rows in by_model.items():
            if name != RANDOM_FOREST:
                comparisons[name] = paired_mcnemar(y, rf, [r.predicted for r in rows])
    return EvaluationBundle(tuple(predictions), tuple(metrics), comparisons)


def fit_interpretation_model(dataset: DatasetBundle, spec: ModelSpec | None = None) -> InterpretationBundle:
    """Fit a full-data Random Forest exclusively for interpretation, oriented to class 1."""
    # Matplotlib bundled on some hosts uses deprecated pyparsing aliases during
    # SHAP's optional plotting import; do not mask model or numerical warnings.
    import warnings
    from pyparsing.warnings import PyparsingDeprecationWarning
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=PyparsingDeprecationWarning, module=r"matplotlib\..*")
        import shap
    spec = build_model_specs()[RANDOM_FOREST] if spec is None else spec
    selection = select_configuration(dataset.X, dataset.y, spec)
    pipeline = spec.build_pipeline(selection.parameters)
    pipeline.fit(dataset.X, dataset.y)
    transformed = pipeline[:-1].transform(dataset.X)
    forest = pipeline.named_steps['model']
    class_index = int(np.flatnonzero(forest.classes_ == CHRONIC_CLASS)[0])
    explanation = shap.TreeExplainer(forest)(transformed)
    values = np.asarray(explanation.values)[:, :, class_index]
    bases = np.asarray(explanation.base_values)[:, class_index]
    return InterpretationBundle(pipeline, selection, dataset.feature_names, forest.feature_importances_.copy(), values, bases)


def _json_value(value):
    """Convert numerical library scalars and containers to strict JSON values."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


def _parameters_json(parameters):
    import json
    return json.dumps(_json_value(parameters), sort_keys=True, separators=(',', ':'), allow_nan=False)



OUTPUT_FILENAMES = ('analysis_summary.json', 'nested_cv_predictions.csv', 'model_comparison.csv',
                    'selected_parameters_by_fold.csv', 'feature_importance.csv', 'shap_values.csv')


def _validate_output_directory(path: Path) -> None:
    """Reject destinations that could contain unrelated data or redirect elsewhere."""
    if path.is_symlink():
        raise ValueError(f'Unsafe output directory (symlink): {path}')
    if path.exists():
        if not path.is_dir():
            raise ValueError(f'Unsafe output directory (not a directory): {path}')
        if any(entry.name not in OUTPUT_FILENAMES or entry.is_symlink() or not entry.is_file()
               for entry in path.iterdir()):
            raise ValueError(f'Unsafe output directory (unrelated entries): {path}')


def main(data_path: Path, output_dir: Path) -> None:
    """Evaluate the complete default grids and publish one coherent output set."""
    import json
    import os
    import shutil
    import tempfile
    from collections import Counter
    from dataclasses import asdict

    data_path, output_dir = Path(data_path), Path(output_dir)
    _validate_output_directory(output_dir)
    dataset = load_dataset(data_path)
    specs = build_model_specs()
    result = nested_evaluate(dataset, specs)
    print('Fitting interpretation-only Random Forest', flush=True)
    interpretation = fit_interpretation_model(dataset, specs[RANDOM_FOREST])
    names = list(OUTPUT_FILENAMES)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=f'.{output_dir.name}-', dir=output_dir.parent))
    backup = None
    try:
        predictions = pd.DataFrame([{**asdict(row), 'selected_parameters': _parameters_json(row.selected_parameters)}
                                    for row in result.predictions])
        predictions.to_csv(temp / names[1], index=False)
        comparison_rows = []
        models = {}
        for metric in result.metrics:
            rows = [row for row in result.predictions if row.model == metric.model]
            tn = sum(row.actual == 0 and row.predicted == 0 for row in rows)
            fp = sum(row.actual == 0 and row.predicted == 1 for row in rows)
            fn = sum(row.actual == 1 and row.predicted == 0 for row in rows)
            tp = sum(row.actual == 1 and row.predicted == 1 for row in rows)
            record = asdict(metric)
            record.update(tn=tn, fp=fp, fn=fn, tp=tp)
            models[metric.model] = record
            row = {key: record[key] for key in ('model', 'accuracy', 'balanced_accuracy', 'chronic_precision', 'chronic_recall', 'chronic_f1', 'auc_roc', 'tn', 'fp', 'fn', 'tp')}
            for field in ('accuracy_wilson_95', 'chronic_recall_wilson_95'):
                bounds = record[field]
                row[field + '_lower'] = bounds[0] if bounds else None
                row[field + '_upper'] = bounds[1] if bounds else None
            comparison_rows.append(row)
        pd.DataFrame(comparison_rows).to_csv(temp / names[2], index=False)
        rf_rows = [row for row in result.predictions if row.model == RANDOM_FOREST]
        configs = specs[RANDOM_FOREST].configurations
        selections = [{'sample_index': row.sample_index, 'held_out_province': row.province,
                       'selected_index': configs.index(row.selected_parameters),
                       'selected_parameters': _parameters_json(row.selected_parameters)} for row in rf_rows]
        pd.DataFrame(selections).to_csv(temp / names[3], index=False)
        values = interpretation.feature_importances
        order = sorted(range(len(values)), key=lambda i: (-values[i], i))
        ranks = {index: rank + 1 for rank, index in enumerate(order)}
        labels = {identifier: label for label, identifier in PREDICTOR_COLUMNS.items()}
        features = [{'feature': name, 'display_label': labels.get(name, name), 'rank': ranks[i],
                     'importance': float(values[i])} for i, name in enumerate(interpretation.feature_names)]
        pd.DataFrame(features).to_csv(temp / names[4], index=False)
        shap = pd.DataFrame(interpretation.shap_values, columns=interpretation.feature_names)
        shap.insert(0, 'base_value', interpretation.shap_base_values)
        shap.insert(0, 'province', dataset.provinces)
        shap.insert(0, 'sample_index', range(len(dataset.y)))
        shap.to_csv(temp / names[5], index=False)
        counts = Counter(row['selected_index'] for row in selections)
        rf = models[RANDOM_FOREST]
        summary = {
            'metadata': {'reference_year': dataset.reference_year, 'threshold': dataset.threshold,
                         'random_seed': RANDOM_SEED, 'outer_validation': 'Leave-One-Out Cross-Validation',
                         'inner_validation': '5-fold stratified cross-validation', 'positive_class': CHRONIC_CLASS,
                         'dataset_filename': data_path.name},
            'dataset': {'observation_count': len(dataset.y), 'predictor_count': len(dataset.feature_names),
                        'predictors': dataset.feature_names, 'chronic_count': int(sum(dataset.y == 1)),
                        'non_chronic_count': int(sum(dataset.y == 0)), 'source_missing_count': dataset.source_missing_count},
            'models': models,
            'random_forest': {'accuracy_wilson_95': rf['accuracy_wilson_95'],
                              'chronic_recall_wilson_95': rf['chronic_recall_wilson_95'],
                              'confusion_matrix': {'tn': rf['tn'], 'fp': rf['fp'], 'fn': rf['fn'], 'tp': rf['tp']},
                              'outer_selected_parameter_frequencies': [
                                  {'selected_index': i, 'parameters': configs[i], 'count': counts[i]} for i in sorted(counts)]},
            'comparisons': {name: asdict(comparison) for name, comparison in result.comparisons.items()},
            'interpretation': {'scope': 'Full-data fit is interpretation-only; comparative performance uses outer predictions.',
                               'selected_parameters': interpretation.selection.parameters,
                               'selected_candidate_index': interpretation.selection.selected_index,
                               'candidate_scores': [asdict(score) for score in interpretation.selection.candidates],
                               'feature_importance_ordering': [features[i] for i in order]},
            'artifacts': names,
        }
        (temp / names[0]).write_text(json.dumps(_json_value(summary), ensure_ascii=False, sort_keys=True,
                                               indent=2, allow_nan=False) + '\n', encoding='utf-8')
        _validate_output_directory(output_dir)
        if output_dir.exists():
            backup = Path(tempfile.mkdtemp(prefix=f'.{output_dir.name}-backup-', dir=output_dir.parent))
            backup.rmdir()
            os.replace(output_dir, backup)
        try:
            os.replace(temp, output_dir)
        except BaseException:
            if backup is not None:
                os.replace(backup, output_dir)
                backup = None
            raise
        if backup is not None:
            shutil.rmtree(backup)
        print(f'Published {len(names)} files to {output_dir}', flush=True)
    finally:
        if temp.exists():
            shutil.rmtree(temp)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data_path', type=Path)
    parser.add_argument('output_dir', type=Path)
    args = parser.parse_args()
    main(args.data_path, args.output_dir)
