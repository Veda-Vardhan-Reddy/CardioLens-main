
import json
import pandas as pd

from django.shortcuts import render, redirect
from django.views.decorators.http import require_http_methods
from django.contrib import messages
from django.contrib.auth import login, logout
from django.contrib.auth.decorators import login_required
from django.contrib.auth.forms import AuthenticationForm, UserCreationForm
from django.utils.http import url_has_allowed_host_and_scheme

from sklearn.model_selection import train_test_split

from ml_engine import pipeline
from ml_engine.pipeline import FEATURES, LABELS, predict


# =========================================================
# SIGNUP
# =========================================================

@require_http_methods(["GET", "POST"])
def signup_view(request):
    if request.user.is_authenticated:
        return redirect("dashboard")

    form = UserCreationForm(request.POST or None)

    if request.method == "POST" and form.is_valid():
        user = form.save()
        login(request, user)
        messages.success(request, "Account created successfully.")
        return redirect("dashboard")

    return render(request, "heart_app/signup.html", {
        "form": form,
    })


# =========================================================
# LOGIN
# =========================================================

@require_http_methods(["GET", "POST"])
def login_view(request):
    if request.user.is_authenticated:
        return redirect("dashboard")

    form = AuthenticationForm(request, data=request.POST or None)

    if request.method == "POST" and form.is_valid():
        login(request, form.get_user())

        next_url = request.POST.get("next") or request.GET.get("next")

        if next_url and url_has_allowed_host_and_scheme(
            next_url,
            allowed_hosts={request.get_host()},
        ):
            return redirect(next_url)

        return redirect("dashboard")

    return render(request, "heart_app/login.html", {
        "form": form,
        "next": request.GET.get("next", ""),
    })


# =========================================================
# LOGOUT
# =========================================================

@require_http_methods(["POST"])
@login_required
def logout_view(request):
    logout(request)
    messages.success(request, "You have been logged out.")
    return redirect("login")


# =========================================================
# DASHBOARD
# =========================================================

@login_required
def dashboard(request):
    summary = None
    rows = pipeline.get_source_report("personal", request.user.pk)
    error = None
    dataset_label = "No personal dataset uploaded"
    model_matches_upload = pipeline.personal_model_matches_current_upload(request.user.pk)

    try:
        data_path = pipeline.personal_paths(request.user.pk)["raw_data"]
        if data_path.is_file():
            df = pd.read_csv(data_path, na_values=["?", " ?"])
            df.columns = [str(column).strip().lower() for column in df.columns]
            for alias in ("target", "heartdisease", "heart_disease"):
                if "num" not in df.columns and alias in df.columns:
                    df = df.rename(columns={alias: "num"})
                    break
            cleaned, cleaning = pipeline.validate_training_csv(df)
            summary = {
                "total_records": len(df),
                "total_features": len(FEATURES),
                "missing_values": int(df[FEATURES].isna().sum().sum()),
                "duplicate_rows": cleaning["duplicates_removed"],
                "class_0": int((cleaned["num"] == 0).sum()),
                "class_1": int((cleaned["num"] == 1).sum()),
            }
            dataset_label = "Your personal upload (before row cleaning)"

    except Exception as exc:
        error = str(exc)

    chart_labels = [row.get("model", "") for row in rows]

    chart_accuracy = [
        round(float(row.get("test_accuracy", 0)) * 100, 2)
        for row in rows
    ]

    chart_auc = [
        round(float(row.get("roc_auc", 0)) * 100, 2)
        for row in rows
    ]

    return render(request, "heart_app/dashboard.html", {
        "summary": summary,
        "dataset_label": dataset_label,
        "model_matches_upload": model_matches_upload,
        "rows": rows,
        "error": error,
        "chart_labels": json.dumps(chart_labels),
        "chart_accuracy": json.dumps(chart_accuracy),
        "chart_auc": json.dumps(chart_auc),
    })


# =========================================================
# STEP 1: UPLOAD DATASET
# =========================================================


@require_http_methods(["GET", "POST"])
@login_required
def upload_dataset(request):
    if request.method == "GET":
        return render(
            request,
            "heart_app/upload.html",
            {"error": None},
        )

    uploaded_file = request.FILES.get("dataset")

    try:
        if not uploaded_file:
            raise ValueError("Please select a CSV dataset to upload.")

        if not uploaded_file.name.lower().endswith(".csv"):
            raise ValueError("Only CSV files are allowed.")

        if uploaded_file.size > 25 * 1024 * 1024:
            raise ValueError("File size must not exceed 25 MB.")

        df = pd.read_csv(uploaded_file, na_values=["?", " ?"])

        if df.empty:
            raise ValueError("The uploaded CSV contains no records.")
        if len(df) > 10000:
            raise ValueError("Please upload no more than 10,000 training records at a time.")

        df, cleaning = pipeline.save_personal_upload(df, request.user.pk)
        request.session.pop("personal_test_size", None)

        messages.success(
            request,
            f"Personal dataset saved: {cleaning['rows_retained']} valid rows; "
            f"{cleaning['missing_targets_removed']} missing-target rows and {cleaning['duplicates_removed']} duplicates removed; "
            f"{cleaning['missing_feature_values']} missing feature cells retained for training-fold imputation."
        )

        return render(
            request,
            "heart_app/upload.html",
            {
                "error": None,
                "success": (
                    f"Personal dataset saved: {cleaning['rows_retained']} valid rows; "
                    f"{cleaning['missing_targets_removed']} missing-target rows and {cleaning['duplicates_removed']} duplicates removed; "
                    f"{cleaning['missing_feature_values']} missing feature cells retained for training-fold imputation."
                ),
            },
        )

    except Exception as exc:
        return render(
            request,
            "heart_app/upload.html",
            {
                "error": str(exc),
                "success": None,
            },
        )




# =========================================================
# STEP 2: PREPROCESS AND INSPECT DATASET
# =========================================================


@require_http_methods(["GET"])
@login_required
def preprocess(request):
    try:
        paths = pipeline.personal_paths(request.user.pk)
        data_path = paths["raw_data"] if paths["raw_data"].is_file() else paths["data"]

        if not data_path.exists():
            raise ValueError("Upload a dataset first.")

        df = pd.read_csv(data_path, na_values=["?", " ?"])

        df.columns = [
            str(column).strip().lower()
            for column in df.columns
        ]
        for alias in ("target", "heartdisease", "heart_disease"):
            if "num" not in df.columns and alias in df.columns:
                df = df.rename(columns={alias: "num"})
                break

        required_columns = list(FEATURES) + ["num"]
        missing_columns = [
            col for col in required_columns
            if col not in df.columns
        ]

        if missing_columns:
            raise ValueError(
                "Missing required columns: "
                + ", ".join(missing_columns)
            )

        if df.empty:
            raise ValueError("The dataset contains no records.")

        raw_rows = len(df)
        raw_missing = int(df[FEATURES].isna().sum().sum())
        uploaded_preview = df[required_columns].head(8).astype(object).where(
            pd.notna(df[required_columns].head(8)), "MISSING"
        ).to_dict("records")
        cleaned, cleaning = pipeline.validate_training_csv(df)
        raw_duplicates = cleaning["duplicates_removed"]
        cleaned_preview = cleaned.head(8).astype(object).where(
            pd.notna(cleaned.head(8)), "MISSING · filled during training"
        ).to_dict("records")
        summary = {
            "total_records": raw_rows,
            "cleaned_records": len(cleaned),
            "rows_removed": cleaning["rows_removed_total"],
            "total_features": len(FEATURES),
            "missing_values": raw_missing,
            "imputation_count": int(cleaned[FEATURES].isna().sum().sum()),
            "duplicate_rows": raw_duplicates,
            "duplicates_removed": cleaning["duplicates_removed"],
            "missing_targets_removed": cleaning["missing_targets_removed"],
            "class_0": int((cleaned["num"] == 0).sum()),
            "class_1": int((cleaned["num"] == 1).sum()),
            "columns": list(cleaned.columns),
            "uploaded_columns": required_columns,
            "uploaded_preview": uploaded_preview,
            "preview": cleaned_preview,
        }

        return render(
            request,
            "heart_app/preprocess.html",
            {
                "summary": summary,
                "error": None,
            },
        )

    except Exception as exc:
        return render(
            request,
            "heart_app/preprocess.html",
            {
                "summary": None,
                "error": str(exc),
            },
        )




# =========================================================
# STEP 3: TRAIN / TEST SPLIT
# =========================================================


@login_required
def split_dataset(request):
    try:
        personal_data_path = pipeline.personal_paths(request.user.pk)["data"]
        if not personal_data_path.exists():
            raise ValueError("Upload a personal training CSV first.")
        df = pd.read_csv(personal_data_path)

        if df is None or df.empty:
            raise ValueError("Please upload a valid dataset first.")

        if "num" not in df.columns:
            raise ValueError("Target column 'num' was not found.")

        X = df[FEATURES]
        y = df["num"]

        if y.nunique() != 2:
            raise ValueError(
                "The dataset must contain both target classes: 0 and 1."
            )

        if y.value_counts().min() < 2:
            raise ValueError(
                "Each target class must contain at least two records."
            )

        # Read the selected test ratio from the form.
        test_size = float(request.session.get("personal_test_size", 0.20))

        if request.method == "POST":
            request.session.pop("personal_test_size", None)
            try:
                test_size = float(request.POST.get("test_size", "0.20"))
            except (TypeError, ValueError) as exc:
                raise ValueError("Please select a valid testing ratio.") from exc

        if test_size not in (0.20, 0.25, 0.30):
            raise ValueError("Please select a valid testing ratio.")

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=42,
            stratify=y
        )
        if y_train.value_counts().min() < 5:
            raise ValueError(
                "This split leaves fewer than five training records in a target class, "
                "so five-fold cross-validation cannot run. Choose a smaller testing ratio or upload more records."
            )
        if request.method == "POST":
            request.session["personal_test_size"] = test_size
        train_frame = pd.concat([X_train, y_train.rename("num")], axis=1).head(10)
        test_frame = pd.concat([X_test, y_test.rename("num")], axis=1).head(10)

        summary = {
            "total": len(df),
            "train": len(X_train),
            "test": len(X_test),
            "train_class_0": int((y_train == 0).sum()),
            "train_class_1": int((y_train == 1).sum()),
            "test_class_0": int((y_test == 0).sum()),
            "test_class_1": int((y_test == 1).sum()),
            "test_size": test_size,
            "train_percent": int((1 - test_size) * 100),
            "test_percent": int(test_size * 100),
            "train_preview": train_frame.astype(object).where(
                pd.notna(train_frame), "MISSING · filled during training"
            ).to_dict("records"),
            "test_preview": test_frame.astype(object).where(
                pd.notna(test_frame), "MISSING · filled from training data"
            ).to_dict("records"),
            "columns": list(FEATURES) + ["num"],
        }

        return render(request, "heart_app/split.html", {
            "summary": summary,
            "error": None,
            "split_confirmed": (
                request.method == "POST"
                or "personal_test_size" in request.session
            ),
        })

    except Exception as exc:
        return render(request, "heart_app/split.html", {
            "summary": None,
            "error": str(exc),
        })

# =========================================================
# STEP 4: TRAIN ALL EIGHT MODELS
# =========================================================





@require_http_methods(["GET", "POST"])
@login_required
def train_models(request):
    error = None
    paths = pipeline.personal_paths(request.user.pk)
    rows = pipeline.get_source_report("personal", request.user.pk)
    trained = False
    if request.method == "POST":
        try:
            if not paths["data"].is_file():
                raise ValueError("Upload a valid personal labeled CSV first.")
            if "personal_test_size" not in request.session:
                raise ValueError("Complete and confirm the Train/Test Split step before training.")
            frame = pd.read_csv(paths["data"])
            test_size = float(request.session.get("personal_test_size", 0.20))
            report, metadata = pipeline.train_personal(frame, request.user.pk, test_size=test_size)
            rows = report.to_dict("records")
            trained = True
            messages.success(request, f"Personal run completed with {metadata['model_name']}; results are saved separately from original results.")
        except Exception as exc:
            error = str(exc)
            rows = pipeline.get_source_report("personal", request.user.pk)
    model_exists = paths["model"].is_file() and paths["metadata"].is_file()
    model_matches_upload = pipeline.personal_model_matches_current_upload(request.user.pk)

    return render(request, "heart_app/train.html", {
        "error": error,
        "rows": rows,
        "trained": trained,
        "model_available": model_exists,
        "model_matches_upload": model_matches_upload,
        "dataset_available": paths["data"].is_file(),
        "split_configured": "personal_test_size" in request.session,
        "test_percent": int(float(request.session.get("personal_test_size", 0.20)) * 100),
    })



# =========================================================
# STEP 5: MODEL COMPARISON AND EVALUATION GRAPHS
# =========================================================

@login_required
def comparison(request):
    try:
        source = request.GET.get("source", "original")
        if source not in ("original", "personal"):
            raise ValueError("Choose original or personal results.")
        rows = pipeline.get_source_report(source, request.user.pk)
        error = None

    except Exception as exc:
        rows = []
        error = str(exc)

    labels = [row.get("model", "") for row in rows]
    selected_model_name = None
    selection_row = None
    selected_meta = None
    user_paths = pipeline.personal_paths(request.user.pk)
    if source == "personal" and user_paths["metadata"].is_file():
        selected_meta = json.loads(user_paths["metadata"].read_text(encoding="utf-8"))
        selected_model_name = selected_meta.get("model_name")
        selection_row = next((row for row in rows if row.get("model") == selected_model_name), None)
    elif source == "original" and pipeline.PROPOSED_META_PATH.is_file():
        selected_meta = json.loads(pipeline.PROPOSED_META_PATH.read_text(encoding="utf-8"))
        selected_model_name = selected_meta.get("model_name")
    ranked_rows = sorted(
        [row for row in rows if row.get("cv_accuracy_mean") not in (None, "")],
        key=lambda row: float(row["cv_accuracy_mean"]), reverse=True,
    )
    for position, row in enumerate(ranked_rows, start=1):
        row["cv_accuracy_rank"] = position
        row["is_prediction_model"] = (
            row.get("model") == selected_model_name
            or (source == "original" and row.get("model") == "Random Forest + SFS"
                and "Sequential Feature Selection" in str(selected_model_name))
        )
    selection_row = next((row for row in rows if row.get("model") == selected_model_name), None)
    labels = [("★ " if row.get("is_prediction_model") else "") + str(row.get("model", "")) for row in rows]

    def metric_values(key):
        return [
            round(float(row[key]) * 100, 2) if row.get(key) not in (None, "") else None
            for row in rows
        ]

    return render(request, "heart_app/comparison.html", {
        "rows": rows,
        "source": source if not error else request.GET.get("source", "original"),
        "source_label": "Personal dataset" if source == "personal" else "Original dataset",
        "source_metadata": selected_meta,
        "run_metadata": selected_meta if source == "personal" else None,
        "personal_dataset_available": user_paths["data"].is_file(),
        "model_matches_upload": pipeline.personal_model_matches_current_upload(request.user.pk) if source == "personal" and selected_model_name else None,
        "selected_model_name": selected_model_name,
        "selection_row": selection_row,
        "error": error,
        "chart_labels": json.dumps(labels),
        "chart_accuracy": json.dumps(
            metric_values("test_accuracy")
        ),
        "chart_sensitivity": json.dumps(
            metric_values("sensitivity")
        ),
        "chart_specificity": json.dumps(
            metric_values("specificity")
        ),
        "chart_auc": json.dumps(
            metric_values("roc_auc")
        ),
    })


# =========================================================
# STEP 6A: MANUAL PREDICTION
# =========================================================

@require_http_methods(["GET", "POST"])
@login_required
def predict_view(request):
    result = None
    error = None
    precautions = []

    if request.method == "POST":
        try:
            values = {}

            # 1. Read and validate all required features
            for feature in FEATURES:
                raw_value = request.POST.get(feature, "").strip()

                if not raw_value:
                    label = LABELS.get(feature, feature)
                    raise ValueError(
                        f"Please enter a value for {label}."
                    )

                try:
                    values[feature] = float(raw_value)
                except (TypeError, ValueError):
                    raise ValueError(
                        f"Please enter a valid numeric value for "
                        f"{LABELS.get(feature, feature)}."
                    )

            # 2. Generate a prediction using the existing ML pipeline
            selected_model = request.POST.get("model_source", "")
            prediction_result = predict(values, source=selected_model, user_id=request.user.pk)

            if not isinstance(prediction_result, dict):
                raise ValueError(
                    "The prediction pipeline did not return a valid result."
                )

            if "prediction" not in prediction_result:
                raise ValueError(
                    "The prediction pipeline result is missing "
                    "the 'prediction' field. Check ml_engine/pipeline.py."
                )

            predicted_class = int(prediction_result["prediction"])

            if predicted_class not in (0, 1):
                raise ValueError(
                    "The model returned an unexpected prediction class."
                )

            # 3. Normalize the result keys expected by predict.html
            result = dict(prediction_result)
            result["prediction"] = predicted_class

            result.setdefault(
                "label",
                (
                    "Heart Disease Predicted"
                    if predicted_class == 1
                    else "Normal"
                )
            )

            result.setdefault(
                "model",
                "Random Forest + SFS"
            )

            # Convert a returned probability to a numeric value if present.
            probability = result.get("probability")

            if probability is not None:
                result["probability"] = float(probability)

                if not 0 <= result["probability"] <= 1:
                    raise ValueError(
                        "The model returned a probability outside 0 to 1."
                    )

            # 4. Provide general educational guidance
            if predicted_class == 1:
                precautions = [
                    "Discuss this result with a qualified healthcare professional.",
                    "Ask your clinician about appropriate blood pressure, "
                    "cholesterol and blood-sugar checks.",
                    "Follow professional advice about diet, physical activity "
                    "and any prescribed treatment.",
                    "Seek emergency help for chest pain, severe breathlessness "
                    "or other possible emergency symptoms."
                ]
            else:
                precautions = [
                    "Maintain heart-healthy lifestyle habits.",
                    "Attend routine health check-ups as appropriate.",
                    "Seek medical advice if symptoms or concerns persist.",
                    "A Normal model prediction does not rule out heart disease."
                ]

        except (ValueError, TypeError, FileNotFoundError) as exc:
            error = str(exc)
            result = None

        except Exception as exc:
            # Keep the actual error visible during development.
            error = f"Prediction failed: {exc}"
            result = None

    model_options = pipeline.model_options(request.user.pk)
    model_schemas = {}
    for source, _title in model_options:
        try:
            model_schemas[source] = pipeline.model_feature_schema(source, request.user.pk)
        except (ValueError, FileNotFoundError):
            continue
    selected_model = request.POST.get("model_source", "original")
    feature_schema = model_schemas.get(selected_model, pipeline.schema()["features"])
    selected_model_title = next(
        (title for source, title in model_options if source == selected_model),
        "No available model selected",
    )
    if result is not None:
        result["model_source_label"] = selected_model_title
    context = {
        "features": FEATURES,
        "labels": LABELS,
        "feature_schema": feature_schema,
        "model_schemas": model_schemas,
        "result": result,
        "error": error,
        "precautions": precautions,
        "model_options": model_options,
        "selected_model": selected_model,
        "selected_model_title": selected_model_title,
    }

    return render(
        request,
        "heart_app/predict.html",
        context
    )


# =========================================================
# STEP 6B: CSV / TESTDATA PREDICTION
# =========================================================

@require_http_methods(["GET", "POST"])
@login_required
def csv_predict(request):
    if request.method == "POST":
        uploaded = request.FILES.get("prediction_file")

        try:
            if not uploaded:
                raise ValueError("Please select a prediction CSV.")

            if not uploaded.name.lower().endswith(".csv"):
                raise ValueError("Only CSV files are supported.")

            if uploaded.size > 25 * 1024 * 1024:
                raise ValueError("The CSV file must be smaller than 25 MB.")

            selected_model = request.POST.get("model_source", "")
            model, metadata = pipeline.load_selected_model(selected_model, request.user.pk)

            df = pd.read_csv(uploaded)

            if df.empty:
                raise ValueError("The prediction CSV is empty.")

            if len(df) > 10000:
                raise ValueError(
                    "Please upload no more than 10,000 records per request."
                )

            df.columns = [
                str(column).strip().lower()
                for column in df.columns
            ]
            duplicated_columns = df.columns[df.columns.duplicated()].unique().tolist()
            if duplicated_columns:
                raise ValueError("Column names become ambiguous after normalization: " + ", ".join(duplicated_columns))

            missing = [
                feature for feature in FEATURES
                if feature not in df.columns
            ]

            if missing:
                raise ValueError(
                    "Missing feature columns: " + ", ".join(missing)
                )

            X = pipeline.validate_features(df, selected_model, request.user.pk)
            if X.isna().any().any():
                raise ValueError("Prediction CSV contains missing feature values; inference requires complete records.")

            metadata_features = metadata.get("input_features")

            if metadata_features != FEATURES:
                raise ValueError(
                    "The model's input features do not match the "
                    "application's expected feature order."
                )

            predictions = model.predict(X).astype(int)
            model_source_label = next(
                (title for source, title in pipeline.model_options(request.user.pk) if source == selected_model),
                "Unavailable model",
            )

            output = df.copy()
            output["predicted_target"] = predictions
            output["predicted_label"] = [
                "Heart Disease Predicted" if value == 1 else "Normal"
                for value in predictions
            ]

            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(X)
                classes = list(model.classes_)

                if 1 in classes:
                    positive_index = classes.index(1)
                    output["model_probability"] = (
                        probabilities[:, positive_index]
                    )

            # Prepare results for displaying in the webpage.
            columns = output.columns.tolist()

            # Round probabilities for easier reading.
            if "model_probability" in output.columns:
                output["model_probability"] = (
                    output["model_probability"].round(4)
                )

            # Convert values to ordinary Python values for the template.
            results = output.astype(object).where(
                pd.notna(output), ""
            ).values.tolist()

            context = {
                "error": None,
                "message": (
                    f"Predictions generated successfully for "
                    f"{len(results)} records."
                ),
                "columns": columns,
                "results": results,
                "total_records": len(results),
                "selected_model": metadata.get("model_name", selected_model),
                "model_source": selected_model,
                "model_source_label": model_source_label,
                "model_options": pipeline.model_options(request.user.pk),
                "disease_count": int((predictions == 1).sum()),
                "normal_count": int((predictions == 0).sum()),
            }

            return render(
                request,
                "heart_app/csv_predict.html",
                context,
            )

        except Exception as exc:
            return render(
                request,
                "heart_app/csv_predict.html",
                {
                    "error": str(exc),
                    "message": None,
                    "columns": [],
                    "results": [],
                    "model_options": pipeline.model_options(request.user.pk),
                    "selected_model": request.POST.get("model_source", ""),
                },
            )

    return render(
        request,
        "heart_app/csv_predict.html",
        {
            "error": None,
            "message": None,
            "columns": [],
            "results": [],
            "model_options": pipeline.model_options(request.user.pk),
            "selected_model": "original",
        },
    )


# =========================================================
# ABOUT
# =========================================================

@login_required
def about(request):
    return render(request, "heart_app/about.html")
