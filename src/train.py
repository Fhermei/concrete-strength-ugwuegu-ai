"""End-to-end training pipeline.

 1 load -> 2 scope filter -> 3 clean/engineer -> 4 mix-grouped train/test split
 -> 5 hyper-parameter tuning (grouped 5-fold CV = validation) of up to 11 models
 -> 6 metrics (train / CV / test) -> 7 best-model selection on CV -> 8 hypothesis tests
 -> 9 Ugwuegu leave-one-mix-out validation -> 10 explainability -> 11 save artifacts + figures
"""
import json, time, warnings, platform
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, RandomizedSearchCV, cross_validate

from .config import *
from .data_prep import prepare
from .evaluate import (hypothesis_1, hypothesis_2, hypothesis_3, physical_consistency, regression_metrics)
from .models import get_model_specs

warnings.filterwarnings("ignore")
SCORING = {"rmse": "neg_root_mean_squared_error", "r2": "r2"}


def _grouped_cv(n=5):
    try:
        return GroupKFold(n_splits=n, shuffle=True, random_state=SEED)
    except TypeError:                      # older scikit-learn
        return GroupKFold(n_splits=n)


def _space_size(params):
    if params and all(isinstance(v, list) for v in params.values()):
        s = 1
        for v in params.values():
            s *= len(v)
        return s
    return 10 ** 9


def run_pipeline(fast=False, n_iter=None, make_figs=True, log=print):
    t_start = time.time()
    for d in (MODEL_DIR, RESULT_DIR, FIG_DIR):
        d.mkdir(exist_ok=True, parents=True)
    n_iter = n_iter or (6 if fast else 24)

    raw, df = prepare(log)
    X, y, g = df[FEATURES], df[TARGET], df["mix_group"]

    # ---- 4. independent test set (20 % of MIXES) ----------------------------------
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    tr, te = next(gss.split(X, y, g))
    Xtr, ytr, gtr = X.iloc[tr], y.iloc[tr], g.iloc[tr]
    Xte, yte = X.iloc[te], y.iloc[te]
    log(f"[split] train {len(tr):,} specimens ({gtr.nunique()} mixes) | test {len(te):,} specimens "
        f"({g.iloc[te].nunique()} unseen mixes)")
    cv = _grouped_cv(5)

    # ---- 5. tune + fit every model ------------------------------------------------
    specs = get_model_specs(log)
    fitted, rows, cv_rmse, cv_r2, tuned_params, test_pred, train_pred = {}, [], {}, {}, {}, {}, {}
    for name, (est, params) in specs.items():
        t0 = time.time()
        if params:
            k = min(n_iter, _space_size(params))
            search = RandomizedSearchCV(est, params, n_iter=k, cv=cv, scoring=SCORING, refit="rmse",
                                        random_state=SEED, n_jobs=-1)
            search.fit(Xtr, ytr, groups=gtr)
            best = search.best_estimator_
            i = search.best_index_
            cv_rmse[name] = [-search.cv_results_[f"split{j}_test_rmse"][i] for j in range(5)]
            cv_r2[name] = [search.cv_results_[f"split{j}_test_r2"][i] for j in range(5)]
            tuned_params[name] = {k_: (v if isinstance(v, (int, float, str, tuple, type(None))) else str(v))
                                  for k_, v in search.best_params_.items()}
        else:
            res = cross_validate(est, Xtr, ytr, groups=gtr, cv=cv, scoring=SCORING, n_jobs=-1)
            best = est.fit(Xtr, ytr)
            cv_rmse[name] = list(-res["test_rmse"]); cv_r2[name] = list(res["test_r2"])
            tuned_params[name] = {}
        fitted[name] = best
        ptr, pte = best.predict(Xtr), best.predict(Xte)
        train_pred[name], test_pred[name] = ptr, pte
        mtr, mte = regression_metrics(ytr, ptr), regression_metrics(yte, pte)
        phys = physical_consistency(best, X)
        rows.append({"Model": name,
                     "CV_R2": np.mean(cv_r2[name]), "CV_RMSE": np.mean(cv_rmse[name]),
                     "Train_R2": mtr["R2"], "Train_RMSE": mtr["RMSE"],
                     "Test_R2": mte["R2"], "Test_RMSE": mte["RMSE"], "Test_MAE": mte["MAE"],
                     "Test_MAPE": mte["MAPE"], "Test_Within10pct": mte["Within10pct"],
                     "Overfit_gap_R2": mtr["R2"] - mte["R2"], "Physics_score": phys["score"],
                     "Fit_seconds": time.time() - t0})
        log(f"[train] {name:<28s} CV-RMSE {np.mean(cv_rmse[name]):6.2f} | Test R2 {mte['R2']:.3f} "
            f"RMSE {mte['RMSE']:.2f} MAE {mte['MAE']:.2f} MAPE {mte['MAPE']:.1f}% | physics {phys['score']:.2f} ({time.time() - t0:.0f}s)")

    metrics = pd.DataFrame(rows)

    # ---- Ugwuegu leave-one-mix-out (every model): remove one lab mix, refit, predict that mix ----
    lomo_rows = []
    own_idx = df.index[df.source_id == "S01"]
    for mg in sorted(df.loc[own_idx, "mix_group"].unique()):
        hold = df.index[df.mix_group == mg]; trn = df.index.difference(hold)
        for m in fitted:
            mdl = clone(fitted[m]).fit(X.loc[trn], y.loc[trn])
            for hi, pi_ in zip(hold, mdl.predict(X.loc[hold])):
                lomo_rows.append(dict(study="MBEYI lab (granite + Ugwuegu sandstone)", mix_group=mg, model=m,
                                      age_days=df.loc[hi, "age_days"], sandstone_pct=df.loc[hi, "sandstone_pct"],
                                      measured=y.loc[hi], predicted=pi_))
    lomo_own = pd.DataFrame(lomo_rows)
    ls = lomo_own.groupby("model").apply(lambda d: pd.Series(regression_metrics(d.measured, d.predicted)))
    metrics["Ugwuegu_LOMO_R2"] = metrics.Model.map(ls["R2"]); metrics["Ugwuegu_LOMO_RMSE"] = metrics.Model.map(ls["RMSE"])

    # ---- 7. selection rule (test set NOT used) ----
    # physics gate (>= 0.90) -> combined rank of validation RMSE (CV) and Ugwuegu leave-one-mix-out RMSE
    metrics["Select_score"] = 0.5 * metrics.CV_RMSE.rank() + 0.5 * metrics.Ugwuegu_LOMO_RMSE.rank()
    metrics = metrics.sort_values(["Select_score", "CV_RMSE"]).reset_index(drop=True)
    metrics.insert(0, "Rank", np.arange(1, len(metrics) + 1))
    eligible = metrics[metrics.Physics_score >= 0.90]
    if eligible.empty:
        eligible = metrics
    best_name = eligible.iloc[0]["Model"]
    pool = eligible[(eligible.Model != best_name) & (eligible.CV_RMSE <= 1.25 * eligible.iloc[0]["CV_RMSE"])]
    top3 = [best_name] + list(pool.Model.head(2))
    log(f"[select] deployed model: {best_name}   committee: {top3}")
    best_row = metrics[metrics.Model == best_name].iloc[0]

    # ---- 8. hypothesis tests --------------------------------------------------------
    corr, h1 = hypothesis_1(df, FEATURES, TARGET)
    test_abs = pd.DataFrame({m: np.abs(yte.values - test_pred[m]) for m in fitted})
    h2_fried, h2_pw = hypothesis_2(test_abs, pd.DataFrame(cv_rmse), best_name)
    own = df[df.source_id == "S01"]
    h3, h3_piv = hypothesis_3(own, TARGET)
    hyp = {"H1": h1, "H2": h2_fried, "H3": h3}

    # ---- 9. Ugwuegu validation tables (own lab for all models + literature 100 % sandstone for 3 models) ----
    lit_rows = []
    cmp_models = [best_name] + [m for m in ("Multiple Linear Regression", "Random Forest") if m != best_name]
    lit_idx = df.index[(df.source_id == "S17") & (df.sandstone > 0)]
    for mg in sorted(df.loc[lit_idx, "mix_group"].unique()):
        hold = df.index[df.mix_group == mg]; trn = df.index.difference(hold)
        for m in cmp_models:
            mdl = clone(fitted[m]).fit(X.loc[trn], y.loc[trn])
            for hi, pi_ in zip(hold, mdl.predict(X.loc[hold])):
                lit_rows.append(dict(study="Literature: 100% sandstone aggregate", mix_group=mg, model=m,
                                     age_days=df.loc[hi, "age_days"], sandstone_pct=df.loc[hi, "sandstone_pct"],
                                     measured=y.loc[hi], predicted=pi_))
    lomo = pd.concat([lomo_own, pd.DataFrame(lit_rows)], ignore_index=True)
    lomo_summary = pd.DataFrame([dict(study=s, model=m, n=len(d), **regression_metrics(d.measured, d.predicted))
                                 for (s, m), d in lomo.groupby(["study", "model"])])
    log("[sandstone] leave-one-mix-out:\n" + lomo_summary.round(3).to_string(index=False))

    # ---- 10. explainability ---------------------------------------------------------
    pi = permutation_importance(fitted[best_name], Xte, yte, scoring="neg_root_mean_squared_error",
                                n_repeats=20 if not fast else 8, random_state=SEED, n_jobs=1)
    perm = pd.DataFrame({"feature": FEATURES, "importance_rmse_increase": pi.importances_mean,
                         "std": pi.importances_std}).sort_values("importance_rmse_increase", ascending=False)

    # ---- 11. final refit on ALL data for deployment + save --------------------------
    final = {m: clone(fitted[m]).fit(X, y) for m in top3}
    rel_resid = (yte.values - test_pred[best_name]) / np.clip(test_pred[best_name], 1e-6, None)
    meta = {
        "student": STUDENT_NAME, "matric": MATRIC_NO, "topic": TOPIC,
        "best_model": best_name, "committee": top3, "features": FEATURES,
        "sklearn_version": sklearn.__version__, "python": platform.python_version(),
        "n_specimens": int(len(df)), "n_mixes": int(df.mix_group.nunique()),
        "n_train": int(len(tr)), "n_test": int(len(te)),
        "rel_resid_q05": float(np.quantile(rel_resid, 0.05)), "rel_resid_q95": float(np.quantile(rel_resid, 0.95)),
        "ranges": {f: [float(df[f].quantile(0.01)), float(df[f].quantile(0.99)), float(df[f].min()), float(df[f].max())]
                   for f in FEATURES},
        "best_test_metrics": {k: float(best_row[k]) for k in ["Test_R2", "Test_RMSE", "Test_MAE", "Test_MAPE"]},
        "n_iter": n_iter, "fast": fast, "tuned_params": tuned_params, "hypotheses": hyp,
        "trained_models_available": list(fitted.keys()),
    }
    joblib.dump(final[best_name], MODEL_DIR / "best_model.joblib", compress=3)
    joblib.dump(final, MODEL_DIR / "committee.joblib", compress=3)
    (MODEL_DIR / "meta.json").write_text(json.dumps(meta, indent=2, default=str))

    metrics.round(4).to_csv(RESULT_DIR / "model_metrics.csv", index=False)
    pd.DataFrame(cv_rmse).to_csv(RESULT_DIR / "cv_rmse_folds.csv", index=False)
    pd.DataFrame(cv_r2).to_csv(RESULT_DIR / "cv_r2_folds.csv", index=False)
    tp = pd.DataFrame({"measured": yte.values, **{m: test_pred[m] for m in fitted}}, index=Xte.index)
    tp = pd.concat([df.loc[Xte.index, ["source_id", "age_days", "sandstone_pct"]], tp], axis=1)
    tp.to_csv(RESULT_DIR / "test_predictions.csv")
    corr.round(4).to_csv(RESULT_DIR / "h1_correlations.csv", index=False)
    h2_pw.round(5).to_csv(RESULT_DIR / "h2_pairwise_wilcoxon.csv", index=False)
    h3_piv.to_csv(RESULT_DIR / "h3_own_lab_pivot.csv")
    lomo.to_csv(RESULT_DIR / "sandstone_lomo_predictions.csv", index=False)
    lomo_summary.round(4).to_csv(RESULT_DIR / "sandstone_lomo_summary.csv", index=False)
    perm.round(5).to_csv(RESULT_DIR / "permutation_importance.csv", index=False)
    pd.DataFrame({m: np.abs(yte.values - test_pred[m]) for m in fitted}).to_csv(RESULT_DIR / "test_abs_errors.csv", index=False)

    ctx = dict(raw=raw, df=df, X=X, y=y, g=g, tr=tr, te=te, Xtr=Xtr, ytr=ytr, gtr=gtr, Xte=Xte, yte=yte,
               fitted=fitted, final=final, metrics=metrics, test_pred=test_pred, train_pred=train_pred,
               cv_rmse=pd.DataFrame(cv_rmse), cv_r2=pd.DataFrame(cv_r2), best_name=best_name, top3=top3,
               perm=perm, corr=corr, hyp=hyp, h2_pw=h2_pw, h3_piv=h3_piv, lomo=lomo, lomo_summary=lomo_summary,
               meta=meta, cv=cv, fast=fast)
    if make_figs:
        from .viz import make_all_figures
        make_all_figures(ctx, log)
    log(f"[done] pipeline finished in {(time.time() - t_start) / 60:.1f} min")
    return ctx


if __name__ == "__main__":
    import sys
    run_pipeline(fast="--fast" in sys.argv)
