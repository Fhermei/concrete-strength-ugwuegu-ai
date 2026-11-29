# STEP-BY-STEP GUIDE — run it on your machine, then publish it

**Project:** Artificial Intelligence Method for Predicting the Strength of Concrete Using Ugwuegu Sandstone
**Author:** MBEYI, PASCHAL AGHA · **Matric No:** 2021100000511

> Commands below are for **Windows (Anaconda Prompt)**. macOS/Linux differences are noted. Copy each command exactly.

---------------------------------------------------------------------

## PART A — Run it on your computer (Anaconda + Jupyter)

### Step 1 · Unzip
Unzip `concrete_ai_project.zip` to a short path, e.g. `C:\Projects\concrete_ai` (avoid OneDrive/Desktop paths with spaces).

### Step 2 · Open Anaconda Prompt in the folder
Start menu → **Anaconda Prompt**, then:
```
cd C:\Projects\concrete_ai
```

### Step 3 · Create a clean environment (Python 3.11 is the safest for CatBoost/SHAP)
```
conda create -n concrete python=3.11 -y
conda activate concrete
```

### Step 4 · Install every package
```
pip install -r requirements.txt
pip install jupyter ipykernel
python -m ipykernel install --user --name concrete --display-name "Python (concrete)"
```
This installs numpy, pandas, scipy, scikit-learn, matplotlib, streamlit **and XGBoost, LightGBM, CatBoost, SHAP**.
If one of the four boosting/SHAP packages fails, the project still runs without it (it is skipped and the log tells you).

### Step 5 · Check the data is in place
`data\MERGED_CONCRETE_DATASET_V2.csv` must exist (it is already included).

### Step 6 · Train the full pipeline (do this ONCE on your machine)
```
python -m src.train
```
What happens (≈10–25 minutes): load → scope filter → clean → mix-grouped 80/20 split → tune up to 11 models with 5-fold grouped CV → metrics → physical-consistency check → hypothesis tests → Ugwuegu leave-one-mix-out → permutation importance → **all figures** → saves models.
Outputs: `models/`, `results/` (CSV tables), `figures/` (PNG, 20+ charts).
For a 3-minute dry run use `python -m src.train --fast`.

> Why re-train on your machine? The models I shipped were trained **without** XGBoost, LightGBM, CatBoost and SHAP (they could not be installed in my workspace). Your run adds those models, SHAP plots and produces the final thesis numbers.

### Step 7 · (Optional) Walk through it in Jupyter
```
jupyter notebook
```
Open `notebooks/Concrete_AI_Pipeline.ipynb`, choose kernel **Python (concrete)**, then **Kernel → Restart & Run All**. Each cell is one pipeline stage (data → EDA → tuning → evaluation → hypotheses → Ugwuegu validation → explanation → prediction & recommendation).

### Step 8 · Launch the web app
```
streamlit run app.py
```
Your browser opens at `http://localhost:8501`.
Pages: Overview · Data & EDA · **Predict & Recommend** · Model Evaluation · Explainability · Sandstone Study & Hypotheses · How the Pipeline Works.
On **Predict & Recommend**: choose a preset (e.g. *Lab Mix 3 – 10 % sandstone*) or type your own mix → **Predict strength**. You will see the animated wave while the six pipeline steps run, then the strength, 90 % interval, strength class, the decision trace and the recommendations.

### Step 9 · Test it
```
python tests_smoke.py
```
Runs every page and a full prediction and prints `ALL SMOKE TESTS PASSED`.

---------------------------------------------------------------------

## PART B — Put it on GitHub

### Step 10 · Install Git and create a GitHub account
- Git: https://git-scm.com/download/win  (accept defaults)
- Account: https://github.com/signup

### Step 11 · Create an empty repository
GitHub → **New repository** → name: `concrete-strength-ugwuegu-ai` → **Public** → do **not** tick README/.gitignore → **Create repository**.

### Step 12 · Push the project
In Anaconda Prompt inside the project folder:
```
git init
git add .
git commit -m "AI prediction of concrete strength using Ugwuegu sandstone"
git branch -M main
git remote add origin https://github.com/<YOUR-USERNAME>/concrete-strength-ugwuegu-ai.git
git push -u origin main
```
When asked to sign in, use the browser prompt, or create a **Personal Access Token** (GitHub → Settings → Developer settings → Tokens → *repo* scope) and paste it as the password.

**Important:** commit the `models/`, `results/` and `figures/` folders produced in Step 6 (they are NOT in `.gitignore`). The app needs them. Check each file is < 100 MB (they are only a few MB).

### Step 13 · Pin package versions (prevents "model/scikit-learn version" warnings online)
```
pip freeze | findstr /i "scikit-learn xgboost lightgbm catboost shap streamlit numpy pandas matplotlib scipy joblib"
```
(macOS/Linux: `pip freeze | grep -iE "scikit-learn|xgboost|lightgbm|catboost|shap|streamlit|numpy|pandas|matplotlib|scipy|joblib"`)
Replace the `>=` lines in `requirements.txt` with the exact `==` versions printed, then:
```
git add requirements.txt
git commit -m "pin versions"
git push
```

---------------------------------------------------------------------

## PART C — Deploy on Streamlit Community Cloud (free link)

### Step 14 · Deploy
1. Go to https://share.streamlit.io and sign in **with GitHub**; authorise access to your repo.
2. Click **Create app → Deploy a public app from GitHub**.
3. Repository: `<YOUR-USERNAME>/concrete-strength-ugwuegu-ai` · Branch: `main` · Main file path: `app.py`
4. **Advanced settings → Python version: 3.11** (same as your environment).
5. Choose a custom sub-domain, e.g. `ugwuegu-concrete-ai`, and click **Deploy**.
6. Wait 3–6 minutes while packages install. Your link will be: `https://ugwuegu-concrete-ai.streamlit.app`

### Step 15 · Check the link works
Open the link → go to **Predict & Recommend** → press **Predict strength**. If you ever see *"Saved models were built with a different scikit-learn version – retraining"*, the app retrains itself once (~3 min) and then works; to avoid it, do Step 13 exactly.

### Step 16 · Update later
Change anything locally, then `git add . && git commit -m "update" && git push` — Streamlit Cloud redeploys automatically.

---------------------------------------------------------------------

## Troubleshooting
| Problem | Fix |
|---|---|
| `ModuleNotFoundError: src` | Run commands from the project root folder (where `app.py` is). In the notebook the first cell adds `..` to the path. |
| `streamlit` not recognised | `conda activate concrete` first. |
| CatBoost / SHAP won't install | Use Python 3.11; or skip them — the project runs without. |
| Training is slow | Close other programs, or use `--fast`; boosting libraries use 1 core each inside the search (set in `src/models.py`). |
| App shows "Figure … not found" | Run `python -m src.train` (Step 6) and commit `figures/`. |
| Streamlit Cloud build fails on catboost/shap | Set Python 3.11 in *Advanced settings*; or delete those two lines from `requirements.txt` (the app still works). |
