# CardioLens — Heart Disease ML Comparative Study
Python target: **3.11.9**. Django web app + scikit-learn.

## Base paper / existing system
Ahmad et al., “Comparative Study of Optimum Medical Diagnosis of Human Heart Disease Using Machine Learning Technique With and Without Sequential Feature Selection,” IEEE Access, 2022, DOI: 10.1109/ACCESS.2022.3153047. It compares LDA, Random Forest, Gradient Boosting, Decision Tree, SVM and KNN, with/without SFS; uses five-fold CV and metrics including accuracy, sensitivity, specificity, F1 and ROC-AUC. Reported values are specific to that study's data and protocol.

## Proposed extension
Eight pipelines including Logistic Regression and Random Forest + forward SFS; stratified 80/20 test split; stratified five-fold CV on training data; balanced accuracy, specificity and confusion counts; pipeline preprocessing; saved model and report. SFS is run within CV folds to reduce leakage.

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

## Personal dataset workflow
Sign in, choose **Upload Dataset**, and upload a labeled CSV containing `age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal` plus `num`. Target aliases `target`, `heartdisease`, and `heart_disease` are accepted. Columns are trimmed and lowercased; extra columns are ignored. Target value `0` maps to class 0 and any positive numeric value maps to class 1. Negative targets are rejected. Feature bounds and categories come from `data/original_dataset_schema.json`, generated from the bundled `data/heart.csv` observations; out-of-schema values are rejected. Missing feature cells are retained for median imputation inside training folds, missing target rows are removed, and exact duplicate required-column records are removed. Each class must retain at least seven records for stratified 80/20 splitting and five-fold CV.

After upload, review **Preprocess**, **Split**, then submit **Train Models**. The application evaluates eight classifiers, including Random Forest + forward Sequential Feature Selection (SFS), using five-fold CV on the training partition and a held-out stratified test set. SFS is fitted within each CV fold. The best CV-accuracy estimator is saved for personal prediction. The manual and CSV prediction pages require an explicit choice among available model and metadata pairs. Evaluation & Graphs has an original/personal selector; it displays one source at a time.

Personal files are stored separately by signed-in account under `data/personal_users/<user-key>/` (or `CARDIOLENS_STORAGE_ROOT/<user-key>/` when configured, such as Render). Each account has its own training CSV, model, metadata, and report; files are not served as public media. The metadata records feature order, validation schema, preprocessing, dataset fingerprint, split settings, cleaning counts, and timestamp. Model/report files are staged and atomically replaced after evaluation. The original report predates run metadata, so its source provenance is identified as legacy when viewed. Model outputs are educational research results, not medical diagnosis or validated clinical risk.

## Deploy on Render
The included `render.yaml` describes a Django web service with a persistent disk. Connect the GitHub repository to Render and create the service from the Blueprint. The disk is mounted at `/var/data`; SQLite accounts and each user's hashed, isolated personal dataset/model/results directory are stored there. A persistent disk requires a paid Render web service, and this single-instance SQLite configuration is intended for a small research/demo deployment. The original RF + SFS model artifact is included in the repository; personal user artifacts are not.

The web app uses environment-configured secret key, production `DEBUG=False`, HTTPS/CSRF settings, WhiteNoise static files, and Gunicorn. Do not run the development server on Render. A public deployment allows people to create accounts and train separate models, but it is an educational research prototype, not clinically validated.

To deploy: commit and push the Render files and included original dataset/model/report artifacts to GitHub. In Render, choose **New → Blueprint**, connect this repository, and apply `render.yaml`. Wait for the build and deployment to finish, then open the generated `.onrender.com` URL. The first request runs database migrations; users can then register and train their own isolated personal models. Persistent disk is required for accounts and trained files to survive service restarts.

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
