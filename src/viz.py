"""All report-quality matplotlib figures (incl. 3-D, dotted-line and radar charts)."""
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from scipy import stats
from .config import *

warnings.filterwarnings("ignore")
CONC = LinearSegmentedColormap.from_list("conc", ["#0B3C5D", "#1D70A2", "#2EC4B6", "#E9C46A", "#F4A261", "#E76F51"])
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 170, "axes.facecolor": "#F7FBFF", "figure.facecolor": "white",
    "axes.edgecolor": "#0B3C5D", "axes.labelcolor": "#0B3C5D", "axes.titleweight": "bold",
    "axes.titlecolor": "#0B3C5D", "axes.grid": True, "grid.color": "#D6E4EE", "grid.linestyle": ":",
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
})


def _save(fig, name, outdir=FIG_DIR):
    outdir.mkdir(exist_ok=True, parents=True)
    fig.savefig(outdir / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def mc(name):
    return MODEL_COLORS.get(name, "#333333")


# ------------------------------------------------------------------ 01 pipeline
def fig_pipeline(ctx=None):
    steps = [("1  DATA", "Merged dataset\n12,137 rows"), ("2  SCOPE", "Core conventional\n+ Ugwuegu sandstone"),
             ("3  CLEAN", "w/c, SCM=0,\nduplicates removed"), ("4  SPLIT", "80/20 by MIX\n(no leakage)"),
             ("5  TUNE", "11 models,\ngrouped 5-fold CV"), ("6  EVALUATE", "R², RMSE,\nMAE, MAPE"),
             ("7  EXPLAIN", "Permutation / SHAP\nPDP curves"), ("8  DEPLOY", "Streamlit app +\nrecommendation")]
    cols = [NAVY, BLUE, CYAN, GREEN, ORANGE, RED, PURPLE, ROCK]
    fig, ax = plt.subplots(figsize=(15, 3.6)); ax.axis("off"); ax.set_xlim(0, 16); ax.set_ylim(0, 3.2)
    for i, ((t, s), c) in enumerate(zip(steps, cols)):
        x = 0.2 + i * 1.97
        ax.add_patch(FancyBboxPatch((x, 0.7), 1.65, 1.9, boxstyle="round,pad=0.04,rounding_size=0.15", fc=c, ec="white", lw=2))
        ax.text(x + 0.82, 2.2, t, ha="center", va="center", color="white", fontweight="bold", fontsize=10.5)
        ax.text(x + 0.82, 1.4, s, ha="center", va="center", color="white", fontsize=8.6)
        if i < len(steps) - 1:
            ax.add_patch(FancyArrowPatch((x + 1.68, 1.65), (x + 1.95, 1.65), arrowstyle="-|>", mutation_scale=16, color=NAVY))
    ax.set_title("AI pipeline: Ugwuegu-sandstone concrete strength prediction", fontsize=14, pad=6)
    ax.grid(False)
    _save(fig, "01_pipeline_flow")


# ------------------------------------------------------------------ 02 data scope
def fig_data_scope(ctx):
    raw, df = ctx["raw"], ctx["df"]
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    fam = raw.groupby("concrete_family").size().sort_values()
    inscope = set(raw.loc[raw.model_use_hint == "core", "concrete_family"])
    ax[0].barh(fam.index, fam.values, color=[GREEN if f in inscope else "#B8C4CE" for f in fam.index])
    for i, v in enumerate(fam.values):
        ax[0].text(v + 20, i, f"{v:,}", va="center", fontsize=8)
    ax[0].set_title("Merged dataset by concrete family\n(green = used for this topic)")
    ax[0].set_xlabel("Rows")
    src = df.groupby("source_id").size()
    cols = [ORANGE if s in ("S01", "S17") else BLUE for s in src.index]
    ax[1].bar(src.index, src.values, color=cols)
    for i, v in enumerate(src.values):
        ax[1].text(i, v + 15, str(v), ha="center", fontsize=9)
    ax[1].set_title("Final modelling dataset by source\n(orange = Ugwuegu / sandstone-aggregate studies)")
    ax[1].set_ylabel("Specimens")
    _save(fig, "02_data_scope")


# ------------------------------------------------------------------ 03 distributions
def fig_distributions(ctx):
    df = ctx["df"]
    cols = BASE_FEATURES + [TARGET]
    fig, axes = plt.subplots(3, 4, figsize=(16, 9)); axes = axes.ravel()
    pal = [NAVY, BLUE, CYAN, ORANGE, GREEN, PURPLE, RED, SAND, ROCK, "#B5838D", "#00A6A6"]
    for ax, c, col in zip(axes, cols, pal):
        v = df[c]
        ax.hist(v, bins=35, color=col, alpha=.75, edgecolor="white", density=True)
        if v.nunique() > 5 and v.std() > 0:
            xs = np.linspace(v.min(), v.max(), 200)
            ax.plot(xs, stats.gaussian_kde(v)(xs), color=NAVY, lw=1.6, ls="--")
        ax.set_title(SHORT[c] if c != TARGET else "Compressive strength", fontsize=10)
        ax.set_xlabel(LABELS[c], fontsize=8)
    axes[-1].axis("off")
    fig.suptitle("Distribution of input variables and target (dashed = KDE)", fontsize=14, fontweight="bold", color=NAVY)
    fig.tight_layout()
    _save(fig, "03_distributions")


# ------------------------------------------------------------------ 04 correlation
def fig_correlation(ctx):
    df = ctx["df"]
    cols = FEATURES + [TARGET]
    c = df[cols].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(c.values, cmap="RdYlBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols))); ax.set_yticks(range(len(cols)))
    ax.set_xticklabels([SHORT[x] for x in cols], rotation=45, ha="right"); ax.set_yticklabels([SHORT[x] for x in cols])
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{c.values[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(c.values[i, j]) > .6 else "#222")
    ax.grid(False); fig.colorbar(im, ax=ax, shrink=.8, label="Spearman ρ")
    ax.set_title("Spearman correlation matrix")
    _save(fig, "04_correlation_heatmap")


# ------------------------------------------------------------------ 05 abrams + age scatter
def fig_wc_age(ctx):
    df = ctx["df"]
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.2))
    sc = ax[0].scatter(df.water_cement_ratio, df[TARGET], c=np.log10(df.age_days), cmap=CONC, s=14, alpha=.7)
    m = df.water_cement_ratio.between(.25, 1.0)
    z = np.polyfit(np.log(df.water_cement_ratio[m]), df[TARGET][m], 1)
    xs = np.linspace(.26, 1.0, 100)
    ax[0].plot(xs, z[0] * np.log(xs) + z[1], color=RED, ls=":", lw=2.5, label="log-trend (Abrams-type)")
    ax[0].scatter(df[df.source_id == "S01"].water_cement_ratio, df[df.source_id == "S01"][TARGET], marker="*", s=160,
                  color="gold", edgecolor=NAVY, zorder=5, label="MBEYI lab (Ugwuegu)")
    cb = fig.colorbar(sc, ax=ax[0]); cb.set_label("log10(age, days)")
    ax[0].set_xlabel("Water-cement ratio"); ax[0].set_ylabel("Compressive strength (MPa)")
    ax[0].set_title("Strength falls as w/c rises"); ax[0].legend()
    bins = pd.cut(df.age_days, [0, 3, 7, 14, 21, 28, 56, 91, 400])
    bp = df.groupby(bins, observed=True)[TARGET].apply(list)
    b = ax[1].boxplot(list(bp.values), patch_artist=True, showfliers=False)
    ax[1].set_xticklabels([str(i) for i in bp.index])
    for patch, col in zip(b["boxes"], CONC(np.linspace(0, 1, len(bp)))):
        patch.set_facecolor(col)
    meds = [np.median(v) for v in bp.values]
    ax[1].plot(range(1, len(meds) + 1), meds, color=NAVY, ls="--", marker="o", label="median")
    ax[1].set_xlabel("Curing age band (days)"); ax[1].set_ylabel("Compressive strength (MPa)")
    ax[1].set_title("Strength gain with curing age"); ax[1].legend()
    plt.setp(ax[1].get_xticklabels(), rotation=30)
    _save(fig, "05_wc_and_age_effects")


# ------------------------------------------------------------------ 06 3D scatter
def fig_3d_scatter(ctx):
    df = ctx["df"]
    fig = plt.figure(figsize=(13, 6))
    a = fig.add_subplot(121, projection="3d")
    s = a.scatter(df.cement, df.water, df[TARGET], c=df.age_days.clip(upper=100), cmap=CONC, s=9, alpha=.65)
    o = df[df.source_id == "S01"]
    a.scatter(o.cement, o.water, o[TARGET], marker="*", s=130, color="gold", edgecolor=NAVY, label="Ugwuegu lab")
    a.set_xlabel("Cement"); a.set_ylabel("Water"); a.set_zlabel("f'c (MPa)"); a.view_init(24, -58)
    a.set_title("Cement × water × strength"); a.legend(loc="upper left")
    fig.colorbar(s, ax=a, shrink=.55, pad=.08, label="Age (days, capped 100)")
    b = fig.add_subplot(122, projection="3d")
    s2 = b.scatter(df.water_cement_ratio.clip(upper=1.2), np.log10(df.age_days), df[TARGET], c=df[TARGET], cmap="viridis", s=9, alpha=.6)
    b.set_xlabel("W/C"); b.set_ylabel("log10 age"); b.set_zlabel("f'c (MPa)"); b.view_init(26, 125)
    b.set_title("W/C × age × strength")
    fig.suptitle("3-D exploration of the modelling dataset", fontsize=14, fontweight="bold", color=NAVY)
    _save(fig, "06_3d_scatter")


# ------------------------------------------------------------------ 07 3D surfaces from the model
def base_mix_df(ctx, **over):
    own = ctx["df"][ctx["df"].source_id == "S01"]
    base = dict(cement=300.0, fine_aggregate=600.0, coarse_aggregate=1200.0, sandstone=0.0, water=150.0,
                water_cement_ratio=0.5, age_days=28.0, fly_ash=0.0, ggbs_slag=0.0, superplasticizer=0.0)
    base.update(over)
    return base


def _row(base):
    b = dict(base)
    tot = b["coarse_aggregate"] + b["sandstone"]
    b["sandstone_pct"] = 100 * b["sandstone"] / tot if tot > 0 else 0
    b["water_binder_ratio"] = b["water"] / (b["cement"] + b["fly_ash"] + b["ggbs_slag"])
    return b


def fig_3d_surfaces(ctx):
    model = ctx["final"][ctx["best_name"]]
    fig = plt.figure(figsize=(15, 6.2))
    # (a) w/c x age
    wc = np.linspace(.35, .8, 30); age = np.linspace(3, 90, 30)
    W, A = np.meshgrid(wc, age)
    rows = [_row(base_mix_df(ctx, water_cement_ratio=w, water=300 * w, age_days=a)) for w, a in zip(W.ravel(), A.ravel())]
    Z = model.predict(pd.DataFrame(rows)[FEATURES]).reshape(W.shape)
    a1 = fig.add_subplot(121, projection="3d")
    surf = a1.plot_surface(W, A, Z, cmap=CONC, edgecolor="none", alpha=.95)
    a1.contour(W, A, Z, zdir="z", offset=Z.min() - 4, cmap=CONC, levels=10)
    a1.set_xlabel("Water-cement ratio"); a1.set_ylabel("Curing age (days)"); a1.set_zlabel("Predicted f'c (MPa)")
    a1.set_title("Predicted strength surface:\nw/c × curing age (cement 300 kg/m³)"); a1.view_init(27, -128)
    fig.colorbar(surf, ax=a1, shrink=.55, pad=.1)
    # (b) sandstone % x age
    sp = np.linspace(0, 40, 30); age = np.linspace(3, 90, 30)
    S, A = np.meshgrid(sp, age)
    rows = []
    for s, a in zip(S.ravel(), A.ravel()):
        sand = 1200 * s / 100
        rows.append(_row(base_mix_df(ctx, sandstone=sand, coarse_aggregate=1200 - sand, age_days=a)))
    Z2 = model.predict(pd.DataFrame(rows)[FEATURES]).reshape(S.shape)
    a2 = fig.add_subplot(122, projection="3d")
    surf2 = a2.plot_surface(S, A, Z2, cmap="viridis", edgecolor="none", alpha=.95)
    a2.set_xlabel("Ugwuegu sandstone (% of coarse)"); a2.set_ylabel("Curing age (days)"); a2.set_zlabel("Predicted f'c (MPa)")
    a2.set_title("Predicted strength surface:\nsandstone replacement × age (w/c 0.50)"); a2.view_init(27, -50)
    fig.colorbar(surf2, ax=a2, shrink=.55, pad=.1)
    fig.suptitle(f"3-D prediction surfaces from the best model ({ctx['best_name']})", fontsize=14, fontweight="bold", color=NAVY)
    _save(fig, "07_3d_prediction_surfaces")


# ------------------------------------------------------------------ 08 own-lab lines (solid vs dotted)
def fig_sandstone_lines(ctx):
    df, lomo, best = ctx["df"], ctx["lomo"], ctx["best_name"]
    own = df[df.source_id == "S01"]
    pal = [NAVY, BLUE, CYAN, ORANGE, RED]
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.4))
    for (pct, d), c in zip(own.groupby("sandstone_pct"), pal):
        d = d.sort_values("age_days")
        ax[0].plot(d.age_days, d[TARGET], "-o", color=c, lw=2.2, label=f"{pct:.0f}% sandstone (measured)")
        p = lomo[(lomo.model == best) & (lomo.study.str.startswith("MBEYI")) & (np.isclose(lomo.sandstone_pct, pct))].sort_values("age_days")
        ax[0].plot(p.age_days, p.predicted, ":s", color=c, lw=2.2, alpha=.9)
    ax[0].plot([], [], "k:s", label=f"{best}: unseen-mix prediction")
    ax[0].set_xlabel("Curing age (days)"); ax[0].set_ylabel("Compressive strength (MPa)")
    ax[0].set_title("Ugwuegu-sandstone concrete: measured (solid) vs\nleave-one-mix-out AI prediction (dotted)")
    ax[0].legend(fontsize=8)
    d28 = own[own.age_days == 28].sort_values("sandstone_pct")
    ax[1].plot(d28.sandstone_pct, d28[TARGET], "-o", color=NAVY, lw=2.5, label="28-day measured")
    z = np.polyfit(d28.sandstone_pct, d28[TARGET], 1)
    xs = np.linspace(0, 20, 50)
    ax[1].plot(xs, np.polyval(z, xs), ls="--", color=RED, label=f"linear fit: {z[0]:.2f} MPa per 1 %")
    for x, yv in zip(d28.sandstone_pct, d28[TARGET]):
        ax[1].annotate(f"{yv:.1f}", (x, yv), textcoords="offset points", xytext=(0, 8), ha="center")
    ax[1].set_xlabel("Granite replaced by Ugwuegu sandstone (%)"); ax[1].set_ylabel("28-day strength (MPa)")
    ax[1].set_title("Effect of sandstone replacement at 28 days"); ax[1].legend()
    _save(fig, "08_sandstone_strength_lines")


# ------------------------------------------------------------------ 09 model comparison bars
def fig_model_comparison(ctx):
    m = ctx["metrics"].copy()
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.5))
    spec = [("Test_R2", "R² (higher is better)", False), ("Test_RMSE", "RMSE, MPa (lower is better)", True),
            ("Test_MAE", "MAE, MPa (lower is better)", True), ("Test_MAPE", "MAPE, % (lower is better)", True)]
    for ax, (col, ttl, asc) in zip(axes.ravel(), spec):
        d = m.sort_values(col, ascending=not asc if col == "Test_R2" else asc)
        d = d.sort_values(col, ascending=(col == "Test_R2"))
        bars = ax.barh(d.Model, d[col], color=[mc(x) for x in d.Model], edgecolor="white")
        for b, v in zip(bars, d[col]):
            ax.text(v, b.get_y() + b.get_height() / 2, f" {v:.3f}" if col == "Test_R2" else f" {v:.2f}", va="center", fontsize=8.5)
        ax.set_title(ttl); ax.margins(x=.15)
    fig.suptitle("Independent test-set performance of all models (unseen mixes)", fontsize=14, fontweight="bold", color=NAVY)
    fig.tight_layout()
    _save(fig, "09_model_comparison")


def fig_radar(ctx):
    m = ctx["metrics"].copy()
    cats = ["Test R²", "Low RMSE", "Low MAE", "Low MAPE", "Within ±10 %", "CV R²"]
    def nz(s, inv=False):
        s = (s - s.min()) / (s.max() - s.min() + 1e-9)
        return 1 - s if inv else s
    vals = pd.DataFrame({"Test R²": nz(m.Test_R2), "Low RMSE": nz(m.Test_RMSE, True), "Low MAE": nz(m.Test_MAE, True),
                         "Low MAPE": nz(m.Test_MAPE, True), "Within ±10 %": nz(m.Test_Within10pct), "CV R²": nz(m.CV_R2)})
    ang = np.linspace(0, 2 * np.pi, len(cats), endpoint=False).tolist(); ang += ang[:1]
    fig = plt.figure(figsize=(8.5, 8)); ax = fig.add_subplot(111, polar=True)
    for i, r in m.iterrows():
        v = vals.loc[i].tolist(); v += v[:1]
        ax.plot(ang, v, color=mc(r.Model), lw=2.4 if i == 0 else 1.4, ls="-" if i < 3 else ":", label=r.Model)
        if i < 3:
            ax.fill(ang, v, color=mc(r.Model), alpha=.08)
    ax.set_xticks(ang[:-1]); ax.set_xticklabels(cats); ax.set_yticklabels([])
    ax.set_title("Multi-metric radar (outer = better; solid = top 3)", pad=22)
    ax.legend(loc="upper right", bbox_to_anchor=(1.42, 1.1), fontsize=8)
    _save(fig, "10_model_radar")


def fig_3d_bars(ctx):
    m = ctx["metrics"].sort_values("Test_R2", ascending=False).reset_index(drop=True)
    fig = plt.figure(figsize=(12, 7)); ax = fig.add_subplot(111, projection="3d")
    splits = [("CV_R2", "CV"), ("Train_R2", "Train"), ("Test_R2", "Test")]
    cols = [CYAN, SAND, RED]
    for j, ((c, lab), col) in enumerate(zip(splits, cols)):
        ax.bar3d(np.arange(len(m)), np.full(len(m), j), np.zeros(len(m)), .55, .55, m[c].clip(lower=0), color=col, alpha=.9, shade=True)
    ax.set_xticks(np.arange(len(m)) + .27); ax.set_xticklabels([x.replace(" ", "\n", 1) for x in m.Model], fontsize=7, rotation=-18)
    ax.set_yticks([.27, 1.27, 2.27]); ax.set_yticklabels(["CV", "Train", "Test"]); ax.set_zlabel("R²"); ax.view_init(28, -62)
    ax.set_title("3-D bar chart: R² of every model on cross-validation, training and test data")
    _save(fig, "11_3d_bar_r2")


# ------------------------------------------------------------------ 12 predicted vs actual grid
def fig_pred_actual_grid(ctx):
    names = list(ctx["metrics"].Model)
    n = len(names); cols = 4; rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(16, 3.9 * rows)); axes = np.atleast_1d(axes).ravel()
    y = ctx["yte"].values; lim = [0, max(y.max(), 1) * 1.05]
    for ax, nme in zip(axes, names):
        p = ctx["test_pred"][nme]
        ax.scatter(y, p, s=14, alpha=.6, color=mc(nme), edgecolor="none")
        ax.plot(lim, lim, color=NAVY, lw=1.5); ax.plot(lim, [l * 1.1 for l in lim], ls=":", color=ROCK); ax.plot(lim, [l * .9 for l in lim], ls=":", color=ROCK)
        r = ctx["metrics"].set_index("Model").loc[nme]
        ax.set_title(f"{nme}\nR²={r.Test_R2:.3f}  RMSE={r.Test_RMSE:.2f}", fontsize=9.5)
        ax.set_xlim(lim); ax.set_ylim(lim); ax.set_xlabel("Measured (MPa)", fontsize=8); ax.set_ylabel("Predicted (MPa)", fontsize=8)
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle("Predicted vs measured strength on unseen mixes (dotted = ±10 % band)", fontsize=14, fontweight="bold", color=NAVY)
    fig.tight_layout()
    _save(fig, "12_predicted_vs_measured_all_models")


def fig_best_diagnostics(ctx):
    b = ctx["best_name"]; y = ctx["yte"].values; p = ctx["test_pred"][b]; r = y - p
    fig, ax = plt.subplots(2, 2, figsize=(13, 10))
    lim = [0, max(y.max(), p.max()) * 1.05]
    s = ax[0, 0].scatter(y, p, c=np.abs(r), cmap=CONC, s=18, alpha=.8)
    ax[0, 0].plot(lim, lim, color=NAVY, lw=1.8, label="1:1"); ax[0, 0].plot(lim, [l * 1.1 for l in lim], ls=":", color=RED, label="±10 %")
    ax[0, 0].plot(lim, [l * .9 for l in lim], ls=":", color=RED)
    ax[0, 0].set_xlabel("Measured (MPa)"); ax[0, 0].set_ylabel("Predicted (MPa)"); ax[0, 0].set_title(f"{b}: predicted vs measured (colour = |error|)")
    ax[0, 0].legend(); fig.colorbar(s, ax=ax[0, 0], label="|error| MPa")
    ax[0, 1].scatter(p, r, s=16, alpha=.6, color=BLUE); ax[0, 1].axhline(0, color=RED, ls="--")
    lo = pd.Series(r).rolling(25, center=True, min_periods=5).mean().values[np.argsort(p)]
    ax[0, 1].plot(np.sort(p), lo, color=ORANGE, lw=2.2, label="rolling mean")
    ax[0, 1].set_xlabel("Predicted (MPa)"); ax[0, 1].set_ylabel("Residual (MPa)"); ax[0, 1].set_title("Residuals vs predicted"); ax[0, 1].legend()
    ax[1, 0].hist(r, bins=35, density=True, color=CYAN, alpha=.8, edgecolor="white")
    xs = np.linspace(r.min(), r.max(), 200); ax[1, 0].plot(xs, stats.norm.pdf(xs, r.mean(), r.std()), color=NAVY, ls="--", lw=2, label="normal fit")
    ax[1, 0].set_xlabel("Residual (MPa)"); ax[1, 0].set_title("Residual distribution"); ax[1, 0].legend()
    (osm, osr), (sl, ic, rr) = stats.probplot(r, dist="norm")
    ax[1, 1].scatter(osm, osr, s=12, color=PURPLE, alpha=.7); ax[1, 1].plot(osm, sl * np.array(osm) + ic, color=RED, ls="--")
    ax[1, 1].set_xlabel("Theoretical quantiles"); ax[1, 1].set_ylabel("Ordered residuals"); ax[1, 1].set_title(f"Q-Q plot (r={rr:.3f})")
    fig.tight_layout()
    _save(fig, "13_best_model_diagnostics")


def fig_cv_box(ctx):
    d = ctx["cv_rmse"][list(ctx["metrics"].Model)]
    fig, ax = plt.subplots(figsize=(12, 5.5))
    b = ax.boxplot([d[c] for c in d.columns], patch_artist=True)
    ax.set_xticklabels([c.replace(" ", "\n", 1) for c in d.columns])
    for patch, c in zip(b["boxes"], d.columns):
        patch.set_facecolor(mc(c)); patch.set_alpha(.85)
    ax.plot(range(1, len(d.columns) + 1), d.mean().values, "D--", color=NAVY, label="mean of 5 folds")
    ax.set_ylabel("Validation RMSE (MPa)"); ax.set_title("Grouped 5-fold cross-validation RMSE (lower is better)"); ax.legend()
    plt.setp(ax.get_xticklabels(), fontsize=8)
    _save(fig, "14_cross_validation_boxplot")


def fig_overfit(ctx):
    m = ctx["metrics"].sort_values("Test_R2", ascending=False)
    x = np.arange(len(m)); fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(x, m.Train_R2, "-o", color=BLUE, lw=2.4, label="Train R²")
    ax.plot(x, m.CV_R2, "--s", color=ORANGE, lw=2.2, label="CV R²")
    ax.plot(x, m.Test_R2, ":D", color=RED, lw=2.6, label="Test R²")
    ax.fill_between(x, m.Test_R2, m.Train_R2, color=CYAN, alpha=.15, label="over-fitting gap")
    ax.set_xticks(x); ax.set_xticklabels([n.replace(" ", "\n", 1) for n in m.Model], fontsize=8)
    ax.set_ylabel("R²"); ax.set_title("Generalisation check: train vs validation vs test"); ax.legend()
    _save(fig, "15_overfitting_check")


def fig_learning_curve(ctx):
    from sklearn.model_selection import learning_curve, GroupKFold
    est = ctx["fitted"][ctx["best_name"]]
    sizes, tr, va = learning_curve(est, ctx["Xtr"], ctx["ytr"], groups=ctx["gtr"], cv=GroupKFold(4),
                                   train_sizes=np.linspace(.15, 1, 6), scoring="r2", n_jobs=1)
    fig, ax = plt.subplots(figsize=(9, 5))
    for arr, c, ls, lab in [(tr, BLUE, "-", "Training R²"), (va, RED, ":", "Validation R²")]:
        mu, sd = arr.mean(1), arr.std(1)
        ax.plot(sizes, mu, ls=ls, marker="o", color=c, lw=2.4, label=lab); ax.fill_between(sizes, mu - sd, mu + sd, color=c, alpha=.15)
    ax.set_xlabel("Training specimens"); ax.set_ylabel("R²"); ax.set_title(f"Learning curve - {ctx['best_name']}"); ax.legend()
    _save(fig, "16_learning_curve")


def fig_error_bins(ctx):
    b = ctx["best_name"]; d = pd.DataFrame({"y": ctx["yte"].values, "e": np.abs(ctx["yte"].values - ctx["test_pred"][b]),
                                            "age": ctx["Xte"].age_days.values})
    d["band"] = pd.cut(d.y, [0, 20, 30, 40, 50, 60, 100])
    d["ageband"] = pd.cut(d.age, [0, 7, 14, 28, 90, 400])
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    g = d.groupby("band", observed=True).e.agg(["mean", "count"])
    ax[0].bar([str(i) for i in g.index], g["mean"], color=CONC(np.linspace(0, 1, len(g))))
    for i, (v, n) in enumerate(zip(g["mean"], g["count"])):
        ax[0].text(i, v + .05, f"n={n}", ha="center", fontsize=8)
    ax[0].set_xlabel("Measured strength band (MPa)"); ax[0].set_ylabel("Mean absolute error (MPa)"); ax[0].set_title("Error by strength range")
    g = d.groupby("ageband", observed=True).e.agg(["mean", "count"])
    ax[1].plot([str(i) for i in g.index], g["mean"], "--o", color=PURPLE, lw=2.4)
    for i, (v, n) in enumerate(zip(g["mean"], g["count"])):
        ax[1].text(i, v + .05, f"n={n}", ha="center", fontsize=8)
    ax[1].set_xlabel("Curing age band (days)"); ax[1].set_ylabel("Mean absolute error (MPa)"); ax[1].set_title("Error by curing age")
    _save(fig, "17_error_by_range")


# ------------------------------------------------------------------ explainability
def fig_perm_importance(ctx):
    p = ctx["perm"].sort_values("importance_rmse_increase")
    fig, ax = plt.subplots(figsize=(9, 5.6))
    ax.barh([SHORT[f] for f in p.feature], p.importance_rmse_increase, xerr=p["std"], color=CONC(np.linspace(0, 1, len(p))), edgecolor="white", capsize=3)
    ax.set_xlabel("Increase in test RMSE when feature is shuffled (MPa)")
    ax.set_title(f"Permutation importance - {ctx['best_name']}")
    _save(fig, "18_permutation_importance")


def fig_pdp(ctx):
    model = ctx["final"][ctx["best_name"]]; Xs = ctx["X"]
    feats = ["water_binder_ratio", "age_days", "cement", "sandstone_pct", "water", "fly_ash"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8)); axes = axes.ravel()
    rng = np.random.RandomState(SEED); samp = Xs.iloc[rng.choice(len(Xs), 120, replace=False)]
    for ax, f, c in zip(axes, feats, [NAVY, BLUE, ORANGE, RED, GREEN, PURPLE]):
        lo, hi = Xs[f].quantile(.02), Xs[f].quantile(.98)
        if f == "fly_ash":
            hi = max(hi, 150)
        if f == "sandstone_pct":
            lo, hi = 0, 40
        grid = np.linspace(lo, hi, 25); allc = []
        for _, row in samp.iterrows():
            t = pd.DataFrame([row] * len(grid)); t[f] = grid
            if f == "sandstone_pct":
                tot = t.coarse_aggregate + t.sandstone
                t["sandstone"] = tot * grid / 100; t["coarse_aggregate"] = tot - t["sandstone"]
            elif f == "water_binder_ratio":
                t["water"] = grid * (t.cement + t.fly_ash + t.ggbs_slag)
            t = add_derived(t) if f != "sandstone_pct" else t
            allc.append(model.predict(t[FEATURES]))
        allc = np.array(allc)
        ax.plot(grid, allc.T, color=c, alpha=.06)
        ax.plot(grid, allc.mean(0), color=c, lw=3, label="average (PDP)")
        ax.plot(grid, np.percentile(allc, 10, axis=0), ":", color=NAVY); ax.plot(grid, np.percentile(allc, 90, axis=0), ":", color=NAVY)
        ax.set_xlabel(LABELS[f]); ax.set_ylabel("Predicted f'c (MPa)"); ax.set_title(f"Effect of {SHORT[f]}")
    fig.suptitle("Partial-dependence curves (thin = individual mixes, dotted = 10-90 % band)", fontsize=14, fontweight="bold", color=NAVY)
    fig.tight_layout(); _save(fig, "19_partial_dependence")


def fig_shap(ctx, log=print):
    try:
        import shap
        model = ctx["final"][ctx["best_name"]]; Xs = ctx["X"].sample(min(600, len(ctx["X"])), random_state=SEED)
        explainer = shap.Explainer(model.predict, Xs.iloc[:100])
        sv = explainer(Xs)
        plt.figure(); shap.summary_plot(sv, Xs, show=False, plot_size=(10, 6)); plt.title("SHAP summary (feature impact on predicted f'c)")
        plt.savefig(FIG_DIR / "20_shap_summary.png", bbox_inches="tight", dpi=170); plt.close()
        plt.figure(); shap.summary_plot(sv, Xs, plot_type="bar", show=False, plot_size=(9, 5))
        plt.savefig(FIG_DIR / "21_shap_bar.png", bbox_inches="tight", dpi=170); plt.close()
        log("[viz] SHAP figures created")
    except Exception as e:
        log(f"[viz] SHAP skipped ({type(e).__name__}); install with: pip install shap")


def fig_hypothesis(ctx):
    corr = ctx["corr"].sort_values("spearman_rho")
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    ax[0].barh([SHORT[f] for f in corr.feature], corr.spearman_rho, color=[GREEN if v > 0 else RED for v in corr.spearman_rho])
    for i, (v, p) in enumerate(zip(corr.spearman_rho, corr.spearman_p)):
        star = "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else "ns"
        ax[0].text(v + (.01 if v > 0 else -.01), i, star, va="center", ha="left" if v > 0 else "right")
    ax[0].axvline(0, color=NAVY); ax[0].set_xlabel("Spearman ρ with compressive strength"); ax[0].set_title("H1: constituent / age relationships (*** p<0.001)")
    r = ctx["test_abs_err"] if "test_abs_err" in ctx else pd.DataFrame({m: np.abs(ctx["yte"].values - ctx["test_pred"][m]) for m in ctx["test_pred"]})
    ranks = r.rank(axis=1).mean().sort_values()
    ax[1].barh(ranks.index, ranks.values, color=[mc(m) for m in ranks.index])
    ax[1].set_xlabel("Mean rank of absolute error (1 = most accurate)"); ax[1].set_title("H2: Friedman mean ranks of the models")
    _save(fig, "22_hypothesis_tests")


def fig_corr_bubble(ctx):
    df = ctx["df"]; fig, ax = plt.subplots(figsize=(8.5, 5.5))
    d = df[df.age_days.isin([7, 28])]
    sc = ax.scatter(d.cement, d[TARGET], s=d.water / 3, c=d.water_cement_ratio.clip(upper=1), cmap="coolwarm_r", alpha=.55, edgecolor="white", lw=.3)
    fig.colorbar(sc, ax=ax, label="W/C (capped at 1.0)"); ax.set_xlabel("Cement (kg/m³)"); ax.set_ylabel("Strength (MPa)")
    ax.set_title("Cement vs strength (bubble size = water content)")
    _save(fig, "23_cement_strength_bubble")


def make_all_figures(ctx, log=print):
    ctx = dict(ctx)
    ctx["test_abs_err"] = pd.DataFrame({m: np.abs(ctx["yte"].values - ctx["test_pred"][m]) for m in ctx["test_pred"]})
    funcs = [fig_pipeline, fig_data_scope, fig_distributions, fig_correlation, fig_wc_age, fig_3d_scatter, fig_3d_surfaces,
             fig_sandstone_lines, fig_model_comparison, fig_radar, fig_3d_bars, fig_pred_actual_grid, fig_best_diagnostics,
             fig_cv_box, fig_overfit, fig_learning_curve, fig_error_bins, fig_perm_importance, fig_pdp, fig_hypothesis,
             fig_corr_bubble]
    for f in funcs:
        try:
            f(ctx); log(f"[viz] {f.__name__} ok")
        except Exception as e:
            log(f"[viz] {f.__name__} FAILED: {type(e).__name__}: {e}")
    fig_shap(ctx, log)
