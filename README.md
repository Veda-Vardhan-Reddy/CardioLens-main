# CardioLens — Heart Disease ML Comparative Study
Python target: **3.11.9**. Django web app + scikit-learn.

## Base paper / existing system
Ahmad et al., “Comparative Study of Optimum Medical Diagnosis of Human Heart Disease Using Machine Learning Technique With and Without Sequential Feature Selection,” IEEE Access, 2022, DOI: 10.1109/ACCESS.2022.3153047. It compares LDA, Random Forest, Gradient Boosting, Decision Tree, SVM and KNN, with/without SFS; uses five-fold CV and metrics including accuracy, sensitivity, specificity, F1 and ROC-AUC. Reported values are specific to that study's data and protocol.

## Proposed extension
Eight pipelines including Logistic Regression and Random Forest + forward SFS; configurable stratified 80/20, 75/25, or 70/30 test split; stratified five-fold CV on training data; balanced accuracy, specificity and confusion counts; preprocessing fitted within training folds; saved model and report. SFS is run inside each outer CV training fold. Exact repeated feature records in the bundled 1,025-row source are collapsed to 302 unique records before the original-model split, preventing identical rows from crossing the holdout boundary.

## Windows setup
```bat
py -3.11 --version
py -3.11 -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python train_models.py
python manage.py migrate
python manage.py check
python manage.py runserver
```
Visit http://127.0.0.1:8000/

First training needs internet to download `https://raw.githubusercontent.com/plotly/datasets/master/heart.csv`, or put a compatible CSV in `data/heart.csv`. Required feature columns: age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal; target column `target` or `num`. Official UCI dataset info: https://archive.ics.uci.edu/dataset/45/heart+disease

## Structure
`heart_project/` settings; `heart_app/` pages/CSS; `ml_engine/pipeline.py` training/inference; `data/` CSV; `models/` saved artifact; `reports/` comparison CSV.

## Example CSVs
`personal_training_sample.csv` is the 302-row deduplicated version of the bundled heart dataset, so it is a workflow example, not independent validation data. `demo_user_training_dataset.csv` is a small upload example. `demo_user_dataset_with_missing_and_duplicates.csv` is for checking preprocessing: it has 72 rows, 3 missing feature cells, and 2 exact duplicates; after row cleaning it has 70 rows, with the missing features imputed only during model fitting.

## Personal dataset workflow
Sign in, choose **Upload Dataset**, and upload a labeled CSV containing `age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal` plus `num`. Target aliases `target`, `heartdisease`, and `heart_disease` are accepted. Columns are trimmed and lowercased; extra columns are ignored. Target value `0` maps to class 0 and any positive numeric value maps to class 1. Negative targets are rejected. Numeric missing cells and `?` tokens are treated as missing; missing target rows are removed. Continuous missing features use median imputation; categorical missing features use the most frequent code. Both imputers are fitted inside training folds. Exact duplicate rows are removed, and identical feature records with conflicting labels are rejected. Feature validation accepts supported Cleveland-style codes and broad input bounds; the prediction form shows accepted bounds and categorical codes for the selected model. Age input is accepted from 20 to 90 years; when an age is outside that model's training data, the prediction is an extrapolation and may be less reliable. This supports common encodings such as `cp` 1–4, `slope` 1–3, and `thal` 3/6/7 as well as the bundled zero-based version. Each target class must retain at least seven records, and the selected split must leave at least five examples per class in the training portion for five-fold CV. The current service supports up to 1,500 cleaned training rows per run.

After upload, review **Preprocess**, confirm your chosen ratio in **Train/Test Split**, then submit **Train Models**. Training is blocked until the split has been confirmed. The application evaluates eight classifiers, including Random Forest + forward Sequential Feature Selection (SFS), using five-fold CV on the training partition and a held-out stratified test set. The estimator with the highest mean CV accuracy is saved for personal prediction; test metrics are not used to select it. The original prediction workflow is fixed to RF+SFS and is identified as such, not described as the CV winner. The manual and CSV prediction pages require an explicit choice among available model and metadata pairs. Evaluation & Graphs has an original/personal selector; it displays one source at a time.

Personal files are stored separately by signed-in account under `data/personal_users/<user-key>/` (or `CARDIOLENS_STORAGE_ROOT/<user-key>/` when configured, such as Render). Each account has its own training CSV, model, metadata, and report; files are not served as public media. The metadata records feature order, validation schema, preprocessing, dataset fingerprint, split settings, cleaning counts, and timestamp. Model/report files are staged and atomically replaced after evaluation. The original report records the unique-record re-evaluation and its split metadata. Model outputs are educational research results, not medical diagnosis or validated clinical risk.

## Deploy on Render (free demo)
The included `render.yaml` creates a Free Django web service. Connect the GitHub repository to Render and create the service from the Blueprint. The original RF + SFS model, original dataset, and original report are included. Personal account data and models are isolated by user ID while the service is running.

**Free-tier limitation:** Render Free has an ephemeral filesystem and spins the service down after 15 minutes without traffic. SQLite accounts, uploaded datasets, and personal model files on the service filesystem can be lost on restarts, spin-downs, or redeploys. Users may need to register and train again. The service also has cold starts. Use this configuration only as a temporary demonstration; durable personal accounts and models require persistent storage or an external database/file store.

The web app uses environment-configured secret key, production `DEBUG=False`, HTTPS/CSRF settings, WhiteNoise static files, and Gunicorn. Do not run the development server on Render. This remains an educational research prototype, not clinically validated.

To deploy: commit and push the Render files and included original dataset/model/report artifacts to GitHub. In Render, choose **New → Blueprint**, connect this repository, and apply `render.yaml`. Wait for the build and deployment to finish, then open the generated `.onrender.com` URL. The start command runs database migrations. Users can register and train separate personal models while the service is running.

## Set up from the GitHub ZIP (Windows)
These steps are for someone who downloaded `CardioLens-main.zip` from GitHub's **Code → Download ZIP** button. They do not need Git.

1. Install **Python 3.11** and make sure the Python launcher (`py`) is available. In PowerShell, check:
   ```powershell
   py -3.11 --version
   ```
2. Extract `CardioLens-main.zip` using File Explorer (**Right-click → Extract All**). Open PowerShell in the extracted `CardioLens-main` folder. For example:
   ```powershell
   cd "$HOME\Downloads\CardioLens-main"
   ```
   If you extracted it elsewhere, change the path to that folder.
3. Create a virtual environment inside the project folder:
   ```powershell
   py -3.11 -m venv .venv
   ```
4. Activate it in PowerShell:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
   If PowerShell blocks activation scripts, run this for the current PowerShell window, then activate again:
   ```powershell
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
   .\.venv\Scripts\Activate.ps1
   ```
5. Install Python packages:
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
6. Set up the local database and verify the project:
   ```powershell
   python manage.py migrate
   python manage.py check
   ```
7. Start the web server:
   ```powershell
   python manage.py runserver
   ```
8. Open http://127.0.0.1:8000/ in a browser. Create an account, then upload a labeled CSV to train a personal model. To stop the server, return to PowerShell and press **Ctrl+C**.

To start the project again later, open PowerShell in the extracted project folder, activate the environment with `\.venv\Scripts\Activate.ps1`, then run `python manage.py runserver`. Keep the `.venv` folder on that computer; it is local to that setup and is not included in the GitHub ZIP. For Linux or macOS, use `python3 -m venv .venv`, `source .venv/bin/activate`, then follow the package install, migration, check, and runserver commands above.

## Medical safety
Educational prototype only, not a validated medical device. Do not use for diagnosis, treatment or emergency triage. The probability is not validated as calibrated individual risk.
