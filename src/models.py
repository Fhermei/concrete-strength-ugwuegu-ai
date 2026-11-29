"""Model zoo: baseline + classical ML + neural network + gradient-boosting family.

XGBoost / LightGBM / CatBoost are optional imports: if a library is not installed the
model is skipped (and the log says so) so the pipeline still runs.
"""
import numpy as np
from scipy.stats import loguniform, randint, uniform
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import (ExtraTreesRegressor, GradientBoostingRegressor,
                              HistGradientBoostingRegressor, RandomForestRegressor)
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from .config import SEED, monotone_list


def _scaled(model):
    return Pipeline([("scale", StandardScaler()),
                     ("model", TransformedTargetRegressor(regressor=model, transformer=StandardScaler()))])


def get_model_specs(log=print):
    """returns OrderedDict name -> (estimator, param_distributions)"""
    specs = {}
    from .config import FEATURES, MONOTONE
    mono_dict = {f: MONOTONE.get(f, 0) for f in FEATURES}
    mono = monotone_list()
    specs["Multiple Linear Regression"] = (Pipeline([("scale", StandardScaler()), ("model", LinearRegression())]), {})
    specs["Decision Tree"] = (DecisionTreeRegressor(random_state=SEED), {
        "max_depth": [4, 6, 8, 10, 12, 16, 20], "min_samples_leaf": [1, 2, 3, 5, 8, 12],
        "min_samples_split": [2, 4, 8, 16]})
    specs["Random Forest"] = (RandomForestRegressor(random_state=SEED, n_jobs=1), {
        "n_estimators": [150, 250, 350], "max_depth": [None, 12, 18, 25],
        "min_samples_leaf": [1, 2, 3], "max_features": [0.5, 0.7, 1.0]})
    specs["Extra Trees"] = (ExtraTreesRegressor(random_state=SEED, n_jobs=1), {
        "n_estimators": [150, 250, 350], "max_depth": [None, 12, 18, 25],
        "min_samples_leaf": [1, 2, 3], "max_features": [0.6, 0.8, 1.0]})
    specs["Gradient Boosting"] = (GradientBoostingRegressor(random_state=SEED), {
        "n_estimators": randint(200, 600), "learning_rate": loguniform(0.02, 0.2),
        "max_depth": randint(2, 6), "subsample": uniform(0.7, 0.3), "min_samples_leaf": randint(1, 8)})
    specs["HistGradientBoosting"] = (HistGradientBoostingRegressor(random_state=SEED, monotonic_cst=mono_dict), {
        "learning_rate": loguniform(0.02, 0.2), "max_iter": randint(200, 700),
        "max_leaf_nodes": randint(8, 48), "l2_regularization": loguniform(1e-3, 10),
        "min_samples_leaf": randint(5, 30)})
    specs["SVR"] = (_scaled(SVR(kernel="rbf")), {
        "model__regressor__C": loguniform(1, 300), "model__regressor__gamma": loguniform(1e-3, 0.5),
        "model__regressor__epsilon": [0.01, 0.03, 0.05, 0.1, 0.2]})
    specs["MLP Neural Network"] = (_scaled(MLPRegressor(max_iter=2000, early_stopping=True, n_iter_no_change=25,
                                                        random_state=SEED)), {
        "model__regressor__hidden_layer_sizes": [(64, 32), (128, 64), (128, 64, 32), (96, 96), (64, 64, 32)],
        "model__regressor__activation": ["relu", "tanh"],
        "model__regressor__alpha": loguniform(1e-5, 1e-1),
        "model__regressor__learning_rate_init": loguniform(1e-3, 1e-2)})

    try:
        from xgboost import XGBRegressor
        specs["XGBoost"] = (XGBRegressor(random_state=SEED, n_jobs=1, tree_method="hist", verbosity=0, monotone_constraints=tuple(mono)), {
            "n_estimators": randint(200, 700), "learning_rate": loguniform(0.02, 0.2),
            "max_depth": randint(3, 9), "subsample": uniform(0.7, 0.3),
            "colsample_bytree": uniform(0.6, 0.4), "reg_lambda": loguniform(0.1, 10)})
    except Exception:
        log("[models] xgboost not installed -> XGBoost skipped (pip install xgboost)")
    try:
        from lightgbm import LGBMRegressor
        specs["LightGBM"] = (LGBMRegressor(random_state=SEED, n_jobs=1, verbose=-1, monotone_constraints=mono), {
            "n_estimators": randint(200, 700), "learning_rate": loguniform(0.02, 0.2),
            "num_leaves": randint(8, 64), "min_child_samples": randint(5, 30),
            "subsample": uniform(0.7, 0.3), "subsample_freq": [1], "colsample_bytree": uniform(0.6, 0.4)})
    except Exception:
        log("[models] lightgbm not installed -> LightGBM skipped (pip install lightgbm)")
    try:
        from catboost import CatBoostRegressor
        specs["CatBoost"] = (CatBoostRegressor(random_seed=SEED, verbose=0, thread_count=1,
                                               allow_writing_files=False, monotone_constraints=mono), {
            "iterations": [300, 500, 800], "depth": [4, 6, 8],
            "learning_rate": loguniform(0.02, 0.2), "l2_leaf_reg": loguniform(1, 10)})
    except Exception:
        log("[models] catboost not installed -> CatBoost skipped (pip install catboost)")
    return specs
