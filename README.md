# WheatSense AI
## End-to-end deep learning and MLOps final project

**Problem:** classify a wheat kernel as Kama, Rosa or Canadian from seven measured geometric features. This is a small educational proof of concept for grain sorting, not a validated commercial grading system.

## Dataset and methodology
Approved Kaggle dataset: https://www.kaggle.com/datasets/jmcaro/wheat-seedsuci. Original source: https://archive.ics.uci.edu/dataset/236/seeds (Charytanowicz et al., 2012; DOI: 10.24432/C5H30K). 210 samples, 70 per class, seven numerical measurements. Training automatically retrieves the original raw UCI dataset; alternatively save the raw text file in `data/seeds_dataset.txt`. The script checks its structure and records SHA-256 provenance. No invented data or results.

The stratified 70/15/15 train/validation/test split is fixed at seed 42 (147/31/32 observations). Normalization is learned only from training rows and embedded in the Keras model to avoid inference mismatch. Three dense architectures are compared using validation macro F1; ties retain the earlier, smaller candidate. Early stopping monitors validation loss. A logistic regression reference provides a non-neural benchmark. Only the chosen neural model receives final held-out test evaluation. The test set is not used to choose the architecture. Small test size means estimates are uncertain; external validation is needed.

## 1. Local setup (macOS or Linux)
Install Python 3.11 first (TensorFlow version is pinned; avoid Python 3.13 for this project). Open Terminal in the extracted project folder, then:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python train.py
python -m pytest -q
```

Run with internet access for first data download. If download fails, follow `data/README.md`. The notebook is an alternative entry point: `python -m jupyter lab`, open `WheatSense.ipynb`, select the environment kernel, and Run All. Do not run training repeatedly merely to obtain a better test score.

## 2. Examine real outputs
`artifacts/metrics.json` holds final test scores and class-level evaluation; `experiments.csv` lists actual validation metrics for each neural candidate. Inspect class balance, correlation heatmap, feature scatter, architecture comparison, learning curves and confusion matrix. `test_predictions.csv` records individual predictions; `splits.csv` records reproducible membership. `wheat.keras` includes preprocessing and trained weights. No results exist until successful training.

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Open http://localhost:5000. Select WheatSense, compare runs, open the selected run, and capture screenshots of the actual experiment comparison, parameter details and curves. The SQLite store stays local. If the UI is in use, pick another port.

## 3. Local app
Open another terminal in this folder, activate `.venv`, then:

```bash
python -m streamlit run app.py
```

Use the seven numerical inputs and click Predict variety. The default input is a real example from the source (class 1); it is not necessarily a held-out example. For the demo, use a row from `test_predictions.csv` and compare predicted versus actual. Input validation and out-of-training-range warnings are included. The probability is not a calibrated guarantee.

## 4. Publish on GitHub
Create an empty public repository named `wheatsense-mlops` at https://github.com/new. Add all source files and generated artifacts, including `artifacts/wheat.keras`, `artifacts/metrics.json` and charts. Do not commit `.venv` or credentials. From the project folder:

```bash
git init
git add .
git commit -m "Build WheatSense end-to-end MLOps pipeline"
git branch -M main
git remote add origin YOUR_ACTUAL_REPOSITORY_URL
git push -u origin main
```

Replace the placeholder with the actual GitHub repository URL. If working in a pair, invite the other member as collaborator and have both members make genuine contributions/commits. CI is configured to train and test the project on pushes; inspect the Actions tab rather than claiming it passed before execution.

## 5. Deploy on Streamlit Community Cloud
Visit https://share.streamlit.io/, sign in with GitHub, create an app, choose the repository, branch `main` and entry point `app.py`. In advanced settings choose Python 3.11 if offered. Deploy. The application loads the committed model rather than retraining on requests. Verify the actual public app URL in a private browser window, submit a new prediction, and save a screenshot. Official guide: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy .

## 6. Submission and demo
Demo: December 18, 2026, 8:10 AM. Upload deadline: December 18, 2026, 11:59 PM. Group maximum: two. Submit all necessary notebook/Python files, the actual GitHub link and the actual deployed model URL. See `SUBMISSION_CHECKLIST.md` and `DEMO_SCRIPT.md`. Screenshots and reports are recommended supporting evidence, not stated mandatory deliverables. Confirm any AI-use rules for this specific course and disclose assistance as required.

## Limitations and governance
Only 210 controlled observations; potential distribution shift from different instruments, grain batches and geography. Correlated measurements may contribute redundant signal. Softmax confidence is uncalibrated. Predictions should support human review rather than replace laboratory testing. Monitor input range warnings and obtain labeled fresh samples before retraining. Preserve split seed, source hash, dependency versions, model artifact and MLflow run ID. Roll back by redeploying the previously validated Git commit.
