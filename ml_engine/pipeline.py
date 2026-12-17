from pathlib import Path
import json
import hashlib
import io
import os
import tempfile
from datetime import datetime, timezone
import urllib.request

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import SequentialFeatureSelector


# 1. PROJECT PATHS
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

for folder in (DATA, MODELS, REPORTS):
    folder.mkdir(parents=True, exist_ok=True)


# Existing model used by the Django training/comparison pipeline
MODEL_PATH = MODELS / "best_model.joblib"
META_PATH = MODELS / "model_metadata.json"

# Proposed model trained in Google Colab
PROPOSED_MODEL_PATH = MODELS / "heart_disease_rf_sfs.joblib"
PROPOSED_META_PATH = MODELS / "heart_disease_rf_sfs_metadata.json"

# Comparison report
REPORT_PATH = REPORTS / "model_comparison.csv"
PERSONAL_ROOT = Path(os.environ.get("CARDIOLENS_STORAGE_ROOT", DATA / "personal_users"))
SCHEMA_PATH = DATA / "original_dataset_schema.json"
MAX_PERSONAL_TRAINING_RECORDS = 1500

URL = "https://raw.githubusercontent.com/plotly/datasets/master/heart.csv"


# 2. FEATURES, LABELS AND VALIDATION RANGES
FEATURES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal",
]

LABELS = {
    "age": "Age (years)",
    "sex": "Sex (0=female, 1=male)",
    "cp": "Chest pain type",
    "trestbps": "Resting blood pressure (mm Hg)",
    "chol": "Cholesterol (mg/dL)",
    "fbs": "Fasting blood sugar >120 (0/1)",
    "restecg": "Resting ECG (0-2)",
    "thalach": "Maximum heart rate (beats/min)",
    "exang": "Exercise angina (0/1)",
    "oldpeak": "ST depression",
    "slope": "ST slope",
    "ca": "Major vessels (0-3)",
    "thal": "Thal category",
}

RANGES = {
    "age": (20, 90),
    "sex": (0, 1),
    "cp": (0, 4),
    "trestbps": (50, 300),
    "chol": (50, 800),
    "fbs": (0, 1),
    "restecg": (0, 2),
    "thalach": (40, 250),
    "exang": (0, 1),
    "oldpeak": (0, 10),
    "slope": (0, 3),
    "ca": (0, 4),
    "thal": (0, 7),
}
BINARY_FEATURES = ("sex", "fbs", "exang")
CATEGORICAL_CODES = {
    "sex": [0, 1],
    "cp": [0, 1, 2, 3, 4],
    "fbs": [0, 1],
    "restecg": [0, 1, 2],
    "exang": [0, 1],
    "slope": [0, 1, 2, 3],
    "ca": [0, 1, 2, 3, 4],
    "thal": [0, 1, 2, 3, 6, 7],
}


def _atomic_write_many(files):
    staged = []
    try:
        for path, payload in files.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
            staged.append((Path(temporary), path))
            with os.fdopen(fd, "wb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
        for temporary, path in staged:
            os.replace(temporary, path)
    finally:
        for temporary, _ in staged:
            if temporary.exists():
                temporary.unlink()


def _atomic_bytes(path, payload):
    _atomic_write_many({path: payload})


def schema():
    if not SCHEMA_PATH.exists():
        raise FileNotFoundError(f"Validation schema is missing: {SCHEMA_PATH}")
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def _training_feature_schema():
    """Broad input validation for supported UCI-style dataset encodings."""
    result = {}
    for feature, (low, high) in RANGES.items():
        spec = {"min": low, "max": high}
        if feature in CATEGORICAL_CODES:
            spec["categories"] = CATEGORICAL_CODES[feature]
        result[feature] = spec
    return result


def _observed_feature_schema(frame):
    """Store training-partition bounds and codes for prediction validation."""
    result = {}
    for feature in FEATURES:
        values = pd.to_numeric(frame[feature], errors="coerce").dropna()
        if values.empty:
            raise ValueError(f"Feature '{feature}' has no observed training values.")
        if feature == "age":
            # Accept the application-wide age range even when this training
            # sample contains a narrower range of ages.
            spec = {"min": 20, "max": 90}
        else:
            spec = {"min": float(values.min()), "max": float(values.max())}
        if feature in CATEGORICAL_CODES:
            spec["categories"] = sorted(values.astype(int).unique().tolist())
        result[feature] = spec
    return result


def _age_input_bounds(feature_schema):
    """Apply the app's accepted age range to stored model schemas, including older runs."""
    normalized = {name: dict(spec) for name, spec in feature_schema.items()}
    normalized.setdefault("age", {})
    normalized["age"].update({"min": 20, "max": 90})
    return normalized


def personal_paths(user_id):
    if user_id is None:
        raise ValueError("Sign in to access a personal model.")
    user_key = hashlib.sha256(str(user_id).encode("utf-8")).hexdigest()[:24]
    root = PERSONAL_ROOT / user_key
    return {"data":root/"training.csv", "raw_data":root/"upload_original.csv", "model":root/"personal_model.joblib", "metadata":root/"metadata.json", "report":root/"model_comparison.csv"}


def personal_model_matches_current_upload(user_id):
    """Return whether the saved personal model was trained on this upload."""
    paths = personal_paths(user_id)
    if not all(paths[key].is_file() for key in ("data", "model", "metadata")):
        return False
    try:
        metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
        current, _ = validate_training_csv(pd.read_csv(paths["data"]))
        fingerprint = hashlib.sha256(
            pd.util.hash_pandas_object(current, index=True).values.tobytes()
        ).hexdigest()
        return metadata.get("dataset_sha256") == fingerprint
    except Exception:
        return False


def model_options(user_id=None):
    options = []
    if PROPOSED_MODEL_PATH.is_file() and PROPOSED_META_PATH.is_file():
        options.append(("original", "Original · Random Forest + SFS"))
    paths = personal_paths(user_id) if user_id is not None else None
    if paths and paths["model"].is_file() and paths["metadata"].is_file():
        label = "Personal · best cross-validated model"
        if not personal_model_matches_current_upload(user_id):
            label = "Personal · previous upload (retrain recommended)"
        options.append(("personal", label))
    return options


def _model_files(source, user_id=None):
    if source == "original":
        return PROPOSED_MODEL_PATH, PROPOSED_META_PATH
    if source == "personal":
        paths = personal_paths(user_id)
        return paths["model"], paths["metadata"]
    raise ValueError("Choose an available model: original or personal.")


def load_selected_model(source, user_id=None):
    model_path, meta_path = _model_files(source, user_id)
    if not model_path.is_file() or not meta_path.is_file():
        raise FileNotFoundError(f"The selected {source} model or its metadata is unavailable.")
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    if metadata.get("input_features") != FEATURES:
        raise ValueError(f"The selected {source} model has invalid feature metadata.")
    return joblib.load(model_path), metadata


def model_feature_schema(source="original", user_id=None):
    if source == "original":
        return _age_input_bounds(schema()["features"])
    if source == "personal":
        _, metadata = load_selected_model("personal", user_id)
        return _age_input_bounds(metadata.get("schema", schema()["features"]))
    raise ValueError("Choose an available model: original or personal.")


def validate_features(frame, source="original", user_id=None):
    ranges = schema()["features"]
    if source == "personal":
        _, metadata = load_selected_model("personal", user_id)
        ranges = _age_input_bounds(metadata.get("schema", ranges))
    elif source == "training":
        ranges = _training_feature_schema()
    clean = frame[FEATURES].copy()
    for feature in FEATURES:
        clean[feature] = pd.to_numeric(clean[feature], errors="coerce")
        nonempty = frame[feature].notna()
        if clean.loc[nonempty, feature].isna().any():
            raise ValueError(f"{feature} contains non-numeric values.")
        values = clean[feature].dropna()
        if not np.isfinite(values).all():
            raise ValueError(f"{feature} contains infinite values.")
        spec = ranges[feature]
        low, high = spec["min"], spec["max"]
        if not values.between(low, high).all():
            raise ValueError(f"{feature} values must be between {low} and {high} (selected model schema).")
        allowed = spec.get("categories")
        if allowed is not None and not values.isin(allowed).all():
            raise ValueError(f"{feature} must use one of the selected model's schema categories: {allowed}.")
    return clean


def validate_training_csv(frame):
    df = frame.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    duplicated_columns = df.columns[df.columns.duplicated()].unique().tolist()
    if duplicated_columns:
        raise ValueError("Column names become ambiguous after normalization: " + ", ".join(duplicated_columns))
    aliases = [name for name in ("target", "heartdisease", "heart_disease") if name in df.columns]
    target_sources = [name for name in ("num", *aliases) if name in df.columns]
    normalized_targets = {}
    for name in target_sources:
        original = df[name].notna()
        numeric = pd.to_numeric(df[name], errors="coerce")
        if numeric.loc[original].isna().any():
            raise ValueError(f"Target column '{name}' contains non-numeric values.")
        observed = numeric.dropna().to_numpy(dtype=float)
        if not np.isfinite(observed).all() or (numeric.dropna() < 0).any():
            raise ValueError("Target values must be finite and non-negative; 0 maps to class 0 and positive values map to class 1.")
        normalized_targets[name] = numeric
    if len(target_sources) > 1:
        primary = normalized_targets[target_sources[0]]
        for name in target_sources[1:]:
            alternate = normalized_targets[name]
            both_present = primary.notna() & alternate.notna()
            if ((primary[both_present] > 0) != (alternate[both_present] > 0)).any():
                raise ValueError("The supplied target columns disagree after binary target conversion.")
    if "num" not in df.columns and aliases:
        df = df.rename(columns={aliases[0]: "num"})
    required = FEATURES + ["num"]
    missing = [name for name in required if name not in df.columns]
    if missing:
        raise ValueError("CSV is missing required columns: " + ", ".join(missing))
    df = df[required].copy()
    for column in required:
        original = df[column].notna()
        df[column] = pd.to_numeric(df[column], errors="coerce")
        if df.loc[original, column].isna().any():
            raise ValueError(f"{column} contains non-numeric values.")
    if not np.isfinite(df[FEATURES].to_numpy(dtype=float)[~df[FEATURES].isna().any(axis=1)]).all():
        raise ValueError("Feature values must be finite numbers.")
    missing_target_rows = int(df["num"].isna().sum())
    invalid_target = df["num"].notna() & (df["num"] < 0)
    if invalid_target.any():
        raise ValueError("Target values must be numeric and non-negative; 0 maps to class 0 and any positive value maps to class 1.")
    target_values = df["num"].dropna().to_numpy(dtype=float)
    if not np.isfinite(target_values).all():
        raise ValueError("Target values must be finite numbers.")
    df = df.dropna(subset=["num"])
    df["num"] = (df["num"] > 0).astype(int)
    validated = validate_features(df, "training")
    validated["num"] = df["num"]
    conflicting_labels = validated.groupby(FEATURES, dropna=False)["num"].nunique()
    if (conflicting_labels > 1).any():
        raise ValueError("Identical feature records have conflicting target labels. Resolve these rows before training.")
    before = len(validated)
    validated = validated.drop_duplicates().reset_index(drop=True)
    removed_duplicates = before - len(validated)
    counts = validated["num"].value_counts()
    if len(counts) != 2 or min(counts.get(0, 0), counts.get(1, 0)) < 7:
        raise ValueError("After removing duplicate rows, each target class needs at least 7 examples for the available stratified split choices and five-fold CV.")
    if validated[FEATURES].isna().all(axis=1).any():
        raise ValueError("Rows with all feature values missing cannot be imputed.")
    empty_features = validated[FEATURES].columns[validated[FEATURES].isna().all()].tolist()
    if empty_features:
        raise ValueError("These feature columns contain no values and cannot be imputed: " + ", ".join(empty_features))
    return validated, {"rows_received": int(len(frame)), "rows_retained": int(len(validated)), "missing_targets_removed": missing_target_rows, "duplicates_removed": removed_duplicates, "rows_removed_total": int(len(frame) - len(validated)), "missing_feature_values": int(validated[FEATURES].isna().sum().sum())}


def train_personal(frame, user_id, test_size=0.2):
    if not any(np.isclose(float(test_size), allowed) for allowed in (0.20, 0.25, 0.30)):
        raise ValueError("Choose a testing ratio of 20%, 25%, or 30%.")
    paths = personal_paths(user_id)
    df, cleaning = validate_training_csv(frame)
    if len(df) > MAX_PERSONAL_TRAINING_RECORDS:
        raise ValueError(f"The cleaned dataset has {len(df):,} rows. The current service supports up to {MAX_PERSONAL_TRAINING_RECORDS:,} training rows per run.")
    counts = df["num"].value_counts()
    if counts.min() < 7:
        raise ValueError("Each class needs at least 7 examples to support the held-out split and five-fold CV.")
    X_train, X_test, y_train, y_test = train_test_split(df[FEATURES], df["num"], test_size=test_size, random_state=42, stratify=df["num"])
    if y_train.value_counts().min() < 5:
        raise ValueError("This split leaves fewer than five training records in a target class, so five-fold CV cannot run. Choose a smaller test percentage or upload more records.")
    models = {
        "Logistic Regression": make_pipe(LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)),
        "Random Forest": make_pipe(RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=1)),
        "Gradient Boosting": make_pipe(HistGradientBoostingClassifier(max_iter=100, random_state=42)),
        "SVM RBF": make_pipe(SVC(probability=True, random_state=42)),
        # Three neighbors remains valid in the smallest allowed training CV fold.
        "KNN": make_pipe(KNeighborsClassifier(n_neighbors=3)),
        "Decision Tree": make_pipe(DecisionTreeClassifier(random_state=42)),
        "LDA": make_pipe(LinearDiscriminantAnalysis()),
        "Random Forest + SFS": make_pipe(RandomForestClassifier(n_estimators=30, random_state=42, n_jobs=1), select=True),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows = []
    fitted = {}
    for name, estimator in models.items():
        scores = cross_validate(estimator, X_train, y_train, cv=cv, scoring={"accuracy":"accuracy", "f1":"f1", "roc_auc":"roc_auc"}, n_jobs=1, error_score="raise")
        estimator.fit(X_train, y_train)
        pred = estimator.predict(X_test)
        prob = estimator.predict_proba(X_test)[:, list(estimator.classes_).index(1)] if hasattr(estimator, "predict_proba") else None
        tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0,1]).ravel()
        row = {"model":name, "cv_accuracy_mean":float(scores["test_accuracy"].mean()), "cv_f1_mean":float(scores["test_f1"].mean()), "cv_roc_auc_mean":float(scores["test_roc_auc"].mean()), "test_accuracy":float(accuracy_score(y_test,pred)), "balanced_accuracy":float(balanced_accuracy_score(y_test,pred)), "precision":float(precision_score(y_test,pred,zero_division=0)), "sensitivity":float(tp/(tp+fn)) if tp+fn else None, "specificity":float(tn/(tn+fp)) if tn+fp else None, "recall":float(recall_score(y_test,pred,zero_division=0)), "f1":float(f1_score(y_test,pred,zero_division=0)), "roc_auc":float(roc_auc_score(y_test,prob)) if prob is not None else None, "tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp)}
        rows.append(row)
        fitted[name] = estimator
    best = max(rows, key=lambda row: row["cv_accuracy_mean"])
    timestamp = datetime.now(timezone.utc).isoformat()
    fingerprint = hashlib.sha256(pd.util.hash_pandas_object(df, index=True).values.tobytes()).hexdigest()
    metadata = {"model_name": best["model"], "source":"personal", "input_features":FEATURES, "schema":_observed_feature_schema(X_train), "preprocessing":"Median imputation for continuous variables; most-frequent imputation for categorical variables; scaling for scaled estimators. Fitted on training folds only.", "dataset_sha256":fingerprint, "split":{"test_size":test_size,"random_state":42,"stratified":True,"train_records":len(X_train),"test_records":len(X_test),"cross_validation":"Stratified five-fold CV on training records only"}, "training_timestamp":timestamp, "cleaning":cleaning, "target_rule":"0 maps to class 0; positive values map to class 1"}
    report = pd.DataFrame(rows).sort_values("cv_accuracy_mean", ascending=False)
    model_payload = joblib.dumps(fitted[best["model"]]) if hasattr(joblib, "dumps") else None
    # Serialize artifacts before replacing the previous successful run.
    if model_payload is None:
        paths["model"].parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=paths["model"].parent, suffix=".joblib", delete=False) as temp_model:
            temp_model_path = Path(temp_model.name)
        try:
            joblib.dump(fitted[best["model"]], temp_model_path)
            model_payload = temp_model_path.read_bytes()
        finally:
            temp_model_path.unlink(missing_ok=True)
    _atomic_write_many({
        paths["data"]: df.to_csv(index=False).encode("utf-8"),
        paths["model"]: model_payload,
        paths["metadata"]: json.dumps(metadata, indent=2).encode("utf-8"),
        paths["report"]: report.to_csv(index=False).encode("utf-8"),
    })
    return report, metadata


def save_personal_upload(frame, user_id):
    df, summary = validate_training_csv(frame)
    if len(df) > MAX_PERSONAL_TRAINING_RECORDS:
        raise ValueError(f"After removing duplicate and unlabeled rows, the dataset has {len(df):,} rows. The current service supports up to {MAX_PERSONAL_TRAINING_RECORDS:,} training rows per run.")
    paths = personal_paths(user_id)
    _atomic_write_many({
        paths["raw_data"]: frame.to_csv(index=False).encode("utf-8"),
        paths["data"]: df.to_csv(index=False).encode("utf-8"),
    })
    return df, summary


def get_source_report(source="original", user_id=None):
    path = personal_paths(user_id)["report"] if source == "personal" else REPORT_PATH if source == "original" else None
    if path is None:
        raise ValueError("Choose original or personal results.")
    if not path.is_file():
        return []
    try:
        rows = pd.read_csv(path).replace({np.nan: None}).to_dict("records")
        return rows
    except Exception:
        return []


# 3. LOAD AND VALIDATE DATASET
def load_data(deduplicate=False):
    """Load the bundled heart CSV; optionally collapse repeated feature records."""
    path = DATA / "heart.csv"

    if not path.exists():
        try:
            with urllib.request.urlopen(URL, timeout=20) as response:
                path.write_bytes(response.read())
        except Exception as exc:
            raise RuntimeError(
                f"Dataset download failed. Save a compatible CSV as {path}. "
                f"Details: {exc}"
            ) from exc

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise ValueError(f"Could not read dataset CSV: {exc}") from exc

    df.columns = [str(column).strip().lower() for column in df.columns]
    df = df.rename(columns={
        "target": "num",
        "heartdisease": "num",
        "heart_disease": "num",
    })

    required = FEATURES + ["num"]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError("CSV is missing required columns: " + ", ".join(missing))

    df = df[required].copy()
    for column in required:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=["num"])

    if df.empty:
        raise ValueError("The dataset contains no valid target labels.")

    # Target 0 remains 0; positive target values become 1.
    df["num"] = (df["num"] > 0).astype(int)
    if df["num"].nunique() != 2:
        raise ValueError(
            "After target conversion, the dataset must contain both class 0 and class 1."
        )
    if deduplicate:
        conflicting = df.groupby(FEATURES, dropna=False)["num"].nunique()
        if (conflicting > 1).any():
            raise ValueError(
                "The original dataset has identical feature records with conflicting labels; "
                "resolve them before duplicate-aware evaluation."
            )
        df = df.drop_duplicates(subset=FEATURES).reset_index(drop=True)
    return df


# 4. BUILD MACHINE-LEARNING PIPELINES
def make_pipe(estimator, select=False):
    """Build preprocessing and classifier steps inside each training fold."""
    imputer = ColumnTransformer(
        [
            (
                f"impute_{feature}",
                SimpleImputer(
                    strategy="most_frequent" if feature in CATEGORICAL_CODES else "median",
                    keep_empty_features=True,
                ),
                [feature],
            )
            for feature in FEATURES
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    if select:
        return Pipeline([
            ("imputer", imputer),
            ("sfs", SequentialFeatureSelector(
                estimator=RandomForestClassifier(
                    n_estimators=10, random_state=42, n_jobs=1
                ),
                n_features_to_select=6,
                direction="forward",
                scoring="accuracy",
                cv=StratifiedKFold(n_splits=2, shuffle=True, random_state=42),
                n_jobs=1,
            )),
            ("rf", estimator),
        ])

    return Pipeline([
        ("imputer", imputer),
        ("scaler", StandardScaler()),
        ("model", estimator),
    ])


# 5. TRAIN AND EVALUATE ALL EIGHT MODELS
def train(test_size=0.20):
    """Evaluate all eight models on unique records and refresh the original RF+SFS artifacts."""
    try:
        test_size = float(test_size)
    except (TypeError, ValueError) as exc:
        raise ValueError("Test size must be 0.20, 0.25, or 0.30.") from exc

    if not any(np.isclose(test_size, allowed) for allowed in (0.20, 0.25, 0.30)):
        raise ValueError("Choose a testing ratio of 20%, 25%, or 30%.")

    raw_df = load_data()
    df = load_data(deduplicate=True)
    X, y = df[FEATURES], df["num"]

    if y.nunique() != 2 or y.value_counts().min() < 7:
        raise ValueError(
            "The deduplicated dataset must contain both target classes, with at least seven unique records in each."
        )

    print("=" * 65)
    print("HEART DISEASE MODEL TRAINING")
    print("=" * 65)
    print("Dataset shape:", df.shape)
    print("Original source rows:", len(raw_df))
    print("Unique feature records used:", len(df))
    print("Repeated source rows excluded:", len(raw_df) - len(df))
    print("\nClass distribution:")
    print(y.value_counts().sort_index())

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=42
    )
    if y_train.value_counts().min() < 5:
        raise ValueError(
            "The selected split leaves fewer than five training records in a class; "
            "use a smaller testing percentage or more unique data."
        )
    print("\nTraining records:", len(X_train))
    print("Testing records:", len(X_test))
    print("Testing ratio:", f"{test_size:.0%}")

    models = {
        "Logistic Regression": make_pipe(LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=42
        )),
        "Random Forest": make_pipe(RandomForestClassifier(
            n_estimators=200, random_state=42, n_jobs=1
        )),
        "Gradient Boosting": make_pipe(HistGradientBoostingClassifier(
            max_iter=100, random_state=42
        )),
        "SVM RBF": make_pipe(SVC(probability=True, random_state=42)),
        "KNN": make_pipe(KNeighborsClassifier(n_neighbors=7)),
        "Decision Tree": make_pipe(DecisionTreeClassifier(random_state=42)),
        "LDA": make_pipe(LinearDiscriminantAnalysis()),
        "Random Forest + SFS": make_pipe(
            RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=1),
            select=True,
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows = []
    fitted_models = {}

    for name, model in models.items():
        print("\n" + "-" * 60, flush=True)
        print("Training:", name, flush=True)

        try:
            scores = cross_validate(
                model,
                X_train,
                y_train,
                cv=cv,
                scoring={
                    "accuracy": "accuracy",
                    "f1": "f1",
                    "roc_auc": "roc_auc",
                },
                n_jobs=1,
                error_score="raise",
            )

            model.fit(X_train, y_train)
            predictions = model.predict(X_test)
            probabilities = (
                model.predict_proba(X_test)[:, 1]
                if hasattr(model, "predict_proba") else None
            )

            tn, fp, fn, tp = confusion_matrix(
                y_test, predictions, labels=[0, 1]
            ).ravel()
            sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
            specificity = tn / (tn + fp) if (tn + fp) else 0.0

            result = {
                "model": name,
                "dataset_records": len(df),
                "training_records": len(X_train),
                "test_records": len(X_test),
                "test_size": float(test_size),
                "cv_accuracy_mean": float(scores["test_accuracy"].mean()),
                "cv_f1_mean": float(scores["test_f1"].mean()),
                "cv_roc_auc_mean": float(scores["test_roc_auc"].mean()),
                "test_accuracy": float(accuracy_score(y_test, predictions)),
                "balanced_accuracy": float(balanced_accuracy_score(y_test, predictions)),
                "precision": float(precision_score(y_test, predictions, zero_division=0)),
                "sensitivity": float(sensitivity),
                "specificity": float(specificity),
                "recall": float(recall_score(y_test, predictions, zero_division=0)),
                "f1": float(f1_score(y_test, predictions, zero_division=0)),
                "roc_auc": float(roc_auc_score(y_test, probabilities))
                    if probabilities is not None else float("nan"),
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
            }
            rows.append(result)
            fitted_models[name] = model

            print("CV accuracy:", round(result["cv_accuracy_mean"], 4), flush=True)
            print("Test accuracy:", round(result["test_accuracy"], 4), flush=True)
            print("Sensitivity:", round(result["sensitivity"], 4), flush=True)
            print("Specificity:", round(result["specificity"], 4), flush=True)
            print("ROC-AUC:", round(result["roc_auc"], 4), flush=True)
            print(
                f"Completed: {len(rows)}/{len(models)} models",
                flush=True,
            )

        except Exception as exc:
            raise RuntimeError(f"Training failed for {name}: {exc}") from exc

    report = pd.DataFrame(rows).sort_values(
        ["cv_accuracy_mean", "cv_f1_mean"], ascending=False
    ).reset_index(drop=True)

    selected_name = "Random Forest + SFS"
    selected_model = fitted_models[selected_name]
    selected_features = np.asarray(FEATURES)[
        selected_model.named_steps["sfs"].get_support()
    ].tolist()
    fingerprint = hashlib.sha256(
        pd.util.hash_pandas_object(df, index=True).values.tobytes()
    ).hexdigest()
    metadata = {
        "model_name": selected_name,
        "source": "original",
        "selection_rationale": "Designated original RF+SFS prediction workflow; it is not selected by the highest mean CV accuracy.",
        "input_features": FEATURES,
        "selected_features": selected_features,
        "schema": schema()["features"],
        "dataset_sha256": fingerprint,
        "raw_dataset_records": int(len(raw_df)),
        "unique_dataset_records": int(len(df)),
        "duplicate_feature_records_removed": int(len(raw_df) - len(df)),
        "preprocessing": "Median imputation for continuous variables and most-frequent imputation for categorical variables; imputation/scaling are fitted within training folds; SFS is fitted within each outer CV training fold.",
        "split": {
            "test_size": float(test_size),
            "random_state": 42,
            "stratified": True,
            "duplicate_feature_groups_kept_together": True,
            "train_records": int(len(X_train)),
            "test_records": int(len(X_test)),
            "cross_validation": "Stratified five-fold CV on training records only",
        },
        "training_timestamp": datetime.now(timezone.utc).isoformat(),
    }
    model_buffer = io.BytesIO()
    joblib.dump(selected_model, model_buffer, compress=3)
    report_bytes = report.to_csv(index=False).encode("utf-8")
    _atomic_write_many({
        PROPOSED_MODEL_PATH: model_buffer.getvalue(),
        PROPOSED_META_PATH: json.dumps(metadata, indent=2).encode("utf-8"),
        REPORT_PATH: report_bytes,
    })

    print("\\n" + "=" * 65)
    print("MODEL COMPARISON (8 models; repeated feature records excluded)")
    print("=" * 65)
    print(report.to_string(index=False))
    print("\\nComparison report saved:", REPORT_PATH)
    print("Original RF+SFS model, metadata and reports saved.")
    return report


# 6. READ MODEL COMPARISON REPORT

def get_report():
    """Load model comparison metrics from the saved CSV report."""
    if not REPORT_PATH.exists():
        return []

    try:
        report = pd.read_csv(REPORT_PATH)
        report.columns = report.columns.str.strip().str.lower()

        # Support alternative column names used by older reports.
        column_aliases = {
            "accuracy": "test_accuracy",
            "test_f1": "f1",
            "f_score": "f1",
            "f-score": "f1",
            "recall": "sensitivity",
        }

        for old_name, new_name in column_aliases.items():
            if old_name in report.columns and new_name not in report.columns:
                report.rename(columns={old_name: new_name}, inplace=True)

        # Replace missing values without changing valid metric values.
        report = report.astype(object).where(pd.notna(report), "")

        return report.to_dict("records")

    except Exception as exc:
        print(f"Error loading model comparison report: {exc}")
        return []


# 7. PREDICT HEART DISEASE CLASS


def predict(values, source="original", user_id=None):
    """
    Predict using the proposed Colab-trained RF-SFS model.
    """
    model, metadata = load_selected_model(source, user_id)

    if not isinstance(values, dict):
        raise ValueError("Prediction input must be a dictionary.")

    validated = {}
    ranges = _age_input_bounds(metadata.get("schema", schema()["features"]))

    for feature in FEATURES:
        if feature not in values:
            raise ValueError("Missing feature: " + feature)

        try:
            value = float(values[feature])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{LABELS[feature]} must be numeric."
            ) from exc

        if not np.isfinite(value):
            raise ValueError(
                f"{LABELS[feature]} must be a finite number."
            )

        spec = ranges[feature]
        lower, upper = spec["min"], spec["max"]

        if not lower <= value <= upper:
            raise ValueError(
                f"{LABELS[feature]} must be between {lower} and {upper}."
            )

        categories = spec.get("categories")
        if categories is not None and value not in categories:
            raise ValueError(
                f"{LABELS[feature]} must use one of the selected model's codes: {categories}."
            )

        validated[feature] = value

    expected_features = metadata.get("input_features", [])

    if expected_features and expected_features != FEATURES:
        raise ValueError(
            "The Colab model feature order does not match Django FEATURES. "
            f"Expected: {expected_features}; Django: {FEATURES}"
        )

    row = pd.DataFrame(
        [[validated[feature] for feature in FEATURES]],
        columns=FEATURES
    )

    prediction = int(model.predict(row)[0])

    probability = None

    if hasattr(model, "predict_proba"):
        class_probabilities = model.predict_proba(row)[0]
        classes = list(model.classes_)

        if 1 in classes:
            probability = float(
                class_probabilities[classes.index(1)]
            )

    return {
        "label": (
            "Heart Disease Predicted"
            if prediction == 1
            else "Normal"
        ),
        "prediction": prediction,
        "probability": probability,
        "model": metadata.get("model_name", source),
    }


