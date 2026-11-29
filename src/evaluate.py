"""Model-evaluation metrics and the statistical tests for the research hypotheses."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    m = y > 0
    return {
        "R2": r2_score(y, p),
        "RMSE": float(np.sqrt(mean_squared_error(y, p))),
        "MAE": float(mean_absolute_error(y, p)),
        "MAPE": float(np.mean(np.abs((y[m] - p[m]) / y[m])) * 100),
        "Within10pct": float(np.mean(np.abs(p[m] - y[m]) / y[m] <= 0.10) * 100),
    }


# ---------------------------------------------------------------- hypotheses
def ols_fit(X, y):
    """Plain OLS with t-tests (no statsmodels dependency). X without intercept."""
    X = np.asarray(X, float); y = np.asarray(y, float)
    n, k = X.shape
    A = np.column_stack([np.ones(n), X])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ beta
    dof = n - k - 1
    s2 = res @ res / dof
    cov = s2 * np.linalg.pinv(A.T @ A)
    se = np.sqrt(np.diag(cov))
    t = beta / se
    p = 2 * stats.t.sf(np.abs(t), dof)
    r2 = 1 - (res @ res) / ((y - y.mean()) @ (y - y.mean()))
    F = (r2 / k) / ((1 - r2) / dof)
    pF = stats.f.sf(F, k, dof)
    return dict(beta=beta, se=se, t=t, p=p, r2=r2, F=F, pF=pF, dof=dof, n=n, k=k)


def hypothesis_1(df, features, target):
    """H1: relationship between constituents/age and strength (correlations + overall F-test)."""
    rows = []
    for f in features:
        if df[f].nunique() < 3:
            continue
        rho, p_s = stats.spearmanr(df[f], df[target])
        r, p_p = stats.pearsonr(df[f], df[target])
        rows.append(dict(feature=f, spearman_rho=rho, spearman_p=p_s, pearson_r=r, pearson_p=p_p))
    corr = pd.DataFrame(rows).sort_values("spearman_rho", key=np.abs, ascending=False)
    base = [f for f in features if f != "sandstone_pct" and df[f].nunique() > 2]
    fit = ols_fit(df[base].values, df[target].values)
    return corr, dict(F=fit["F"], p=fit["pF"], R2=fit["r2"], n=fit["n"], k=fit["k"],
                      reject_H0=bool(fit["pF"] < 0.05))


def hypothesis_2(test_abs_err: pd.DataFrame, cv_rmse_folds: pd.DataFrame, best: str):
    """H2: is there a difference between model performances?
    Friedman test (repeated-measures, non-parametric) on (a) per-specimen absolute test errors
    and (b) per-fold CV RMSE; Wilcoxon signed-rank (Holm-adjusted) best-vs-each pairwise."""
    out = {}
    cols = list(test_abs_err.columns)
    chi, p = stats.friedmanchisquare(*[test_abs_err[c].values for c in cols])
    out["friedman_test_errors"] = dict(chi2=float(chi), p=float(p), k=len(cols), n=len(test_abs_err),
                                       reject_H0=bool(p < 0.05))
    if cv_rmse_folds is not None and cv_rmse_folds.shape[1] >= 3:
        chi2, p2 = stats.friedmanchisquare(*[cv_rmse_folds[c].values for c in cv_rmse_folds.columns])
        out["friedman_cv_rmse"] = dict(chi2=float(chi2), p=float(p2), k=cv_rmse_folds.shape[1],
                                       n=len(cv_rmse_folds), reject_H0=bool(p2 < 0.05))
    pw = []
    for c in cols:
        if c == best:
            continue
        try:
            w, pv = stats.wilcoxon(test_abs_err[best].values, test_abs_err[c].values)
        except ValueError:
            w, pv = np.nan, 1.0
        pw.append(dict(best_model=best, versus=c, wilcoxon_W=w, p_raw=pv,
                       best_mean_abs_err=test_abs_err[best].mean(), other_mean_abs_err=test_abs_err[c].mean()))
    pw = pd.DataFrame(pw).sort_values("p_raw").reset_index(drop=True)
    m = len(pw)
    adj = np.minimum(1.0, (pw.p_raw.values * (m - np.arange(m))))
    pw["p_holm"] = np.maximum.accumulate(adj)
    pw["significant_5pct"] = pw.p_holm < 0.05
    return out, pw


def hypothesis_3(own: pd.DataFrame, target):
    """H3: effect of replacing granite with Ugwuegu sandstone (researcher's own laboratory data).
    own: columns sandstone_pct, age_days, target. Blocks = curing ages, treatments = replacement levels."""
    out = {}
    piv = own.pivot_table(index="age_days", columns="sandstone_pct", values=target, aggfunc="mean")
    chi, p = stats.friedmanchisquare(*[piv[c].values for c in piv.columns])
    out["friedman"] = dict(chi2=float(chi), p=float(p), blocks=int(piv.shape[0]), levels=int(piv.shape[1]),
                           reject_H0=bool(p < 0.05))
    fit = ols_fit(own[["sandstone_pct", "age_days"]].values, own[target].values)
    out["ols"] = dict(slope_per_pct=float(fit["beta"][1]), p_slope=float(fit["p"][1]),
                      age_coef=float(fit["beta"][2]), p_age=float(fit["p"][2]), R2=float(fit["r2"]),
                      n=int(fit["n"]), reject_H0=bool(fit["p"][1] < 0.05))
    if own.sandstone_pct.nunique() > 1 and (own.age_days == 28).any():
        d28 = own[own.age_days == 28].groupby("sandstone_pct")[target].mean()
        ctrl = d28.loc[d28.index.min()]
        out["loss_vs_control_28d_pct"] = {f"{k:.0f}%": float((v - ctrl) / ctrl * 100) for k, v in d28.items()}
    return out, piv


def physical_consistency(model, X, n=400, seed=42):
    """Engineering sanity score in [0,1]: share of probes where the model respects basic concrete physics
    (all else equal): +25 % water -> strength not higher; +25 % cement -> not lower; age x2 -> not lower."""
    from .config import add_derived, FEATURES
    Xs = X.sample(min(n, len(X)), random_state=seed).copy()
    base = model.predict(Xs[FEATURES])
    out = {}
    t = Xs.copy(); t["water"] *= 1.25; t = add_derived(t)
    out["water"] = float(np.mean(model.predict(t[FEATURES]) <= base + 0.05))
    t = Xs.copy(); t["cement"] *= 1.25; t = add_derived(t)
    out["cement"] = float(np.mean(model.predict(t[FEATURES]) >= base - 0.05))
    t = Xs.copy(); t["age_days"] = np.minimum(t["age_days"] * 2.0, 365); t = add_derived(t)
    out["age"] = float(np.mean(model.predict(t[FEATURES]) >= base - 0.05))
    out["score"] = float(np.mean(list(out.values())))
    return out
