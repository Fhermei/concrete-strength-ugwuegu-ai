# Artificial Intelligence Method for Predicting the Strength of Concrete Using Ugwuegu Sandstone
**MBEYI, PASCHAL AGHA · Matric No 2021100000511 · PhD Seminar Paper (Civil Engineering)**

A complete machine-learning pipeline and Streamlit web app that predicts concrete compressive strength from
cement, sand, granite, **Ugwuegu sandstone**, water, water-cement ratio and curing age (optional: fly ash, GGBS, superplasticizer),
and turns the prediction into an engineering recommendation.

## Pipeline
data → **scope to topic** (conventional + Ugwuegu data only, 2,615 specimens / 1,161 mixes) → clean → 80/20 split **by mix** →
tune up to 11 models (MLR, Decision Tree, Random Forest, Extra Trees, Gradient Boosting, HistGradientBoosting, SVR, tuned MLP,
XGBoost, LightGBM, CatBoost) with grouped 5-fold CV → R², RMSE, MAE, MAPE → physics check → hypothesis tests →
Ugwuegu leave-one-mix-out validation → permutation importance / SHAP / PDP → Streamlit decision & recommendation.

## Run
```
pip install -r requirements.txt
python -m src.train          # train + figures (add --fast for a quick run)
streamlit run app.py
```


