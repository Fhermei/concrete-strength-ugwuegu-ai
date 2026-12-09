"""Prediction + engineering decision logic used by the Streamlit app (testable without Streamlit)."""
import json, warnings
import joblib
import numpy as np
import pandas as pd
import sklearn
from .config import *

warnings.filterwarnings("ignore")


def load_artifacts():
    meta = json.loads((MODEL_DIR / "meta.json").read_text())
    if meta.get("sklearn_version") != sklearn.__version__:
        raise RuntimeError(f"model trained with scikit-learn {meta.get('sklearn_version')}, "
                           f"installed {sklearn.__version__}")
    best = joblib.load(MODEL_DIR / "best_model.joblib")
    committee = joblib.load(MODEL_DIR / "committee.joblib")
    return meta, best, committee


def mix_to_frame(cement, fine, granite, sandstone, water, age, fly=0.0, ggbs=0.0, sp=0.0, wc=None):
    wc = water / cement if wc is None else wc
    tot = granite + sandstone
    row = dict(cement=cement, fine_aggregate=fine, coarse_aggregate=granite, sandstone=sandstone, water=water,
               water_cement_ratio=wc, age_days=age, fly_ash=fly, ggbs_slag=ggbs, superplasticizer=sp,
               sandstone_pct=100 * sandstone / tot if tot > 0 else 0.0,
               water_binder_ratio=water / (cement + fly + ggbs))
    return pd.DataFrame([row])[FEATURES]


def ratio_to_mix(rs, rg, wc, pct, cement=None, fly=0.0, ggbs=0.0, air=ENTRAPPED_AIR):
    """Convert a nominal mix ratio 1 : rs : rg (cement : sand : coarse, by mass) into kg/m3.

    cement=None  -> cement content found from the absolute-volume (yield) equation so the batch makes 1 m3:
        1 = c/SGc + rs*c/SGs + rg*c*[(1-p)/SGg + p/SGss] + wc*c/SGw + fly/SGf + ggbs/SGb + air
    cement=value -> the user's own cement content is used (ratio and w/c still fix the rest).
    pct          -> % of the coarse aggregate that is Ugwuegu sandstone (rest is granite).
    """
    p = pct / 100.0
    if cement is None:
        per_kg = (1 / SG["cement"] + rs / SG["sand"] + rg * ((1 - p) / SG["granite"] + p / SG["sandstone"])
                  + wc / SG["water"]) / 1000.0
        rest = 1.0 - air - (fly / SG["fly_ash"] + ggbs / SG["ggbs_slag"]) / 1000.0
        cement = max(rest, 0.05) / per_kg
    coarse = rg * cement
    return dict(cement=cement, fine=rs * cement, coarse=coarse, granite=coarse * (1 - p), sandstone=coarse * p,
                water=wc * cement)


def predict(meta, best, committee, X):
    """Returns dict with best-model value, 90% interval, committee spread."""
    p = float(best.predict(X)[0])
    lo = p * (1 + meta["rel_resid_q05"]); hi = p * (1 + meta["rel_resid_q95"])
    comm = {k: float(m.predict(X)[0]) for k, m in committee.items()}
    return dict(prediction=p, lower=min(lo, hi), upper=max(lo, hi), committee=comm,
                spread=float(np.std(list(comm.values()))))


def domain_check(meta, X):
    """Applicability-domain flags: inputs outside the 1-99 % training range."""
    flags = []
    for f in BASE_FEATURES:
        lo, hi, mn, mx = meta["ranges"][f]
        v = float(X.iloc[0][f])
        if v < mn - 1e-9 or v > mx + 1e-9:
            flags.append(("high", f"{LABELS[f]} = {v:g} is OUTSIDE the data range ({mn:g}-{mx:g}); prediction is an extrapolation."))
        elif (v < lo or v > hi) and f not in ("sandstone", "fly_ash", "ggbs_slag", "superplasticizer") and hi > lo:
            flags.append(("medium", f"{LABELS[f]} = {v:g} is near the edge of the data (typical {lo:g}-{hi:g})."))
    pct = float(X.iloc[0]["sandstone_pct"])
    if pct > 20 and pct < 99:
        flags.append(("high", "Sandstone replacement above 20 % is outside the researcher's own laboratory series (0-20 %); "
                              "few literature specimens exist between 20 % and 100 %."))
    if pct > 0:
        flags.append(("info", "Only 37 sandstone-bearing specimens exist in the dataset (20 own-lab, 17 literature); "
                              "confirm any sandstone mix with laboratory cube tests."))
    return flags


def target_mean_strength(fck, sd=STD_DEV_MPA):
    return fck + MARGIN_FACTOR * sd


def achievable_grade(pred, sd=STD_DEV_MPA):
    ok = [g for g in GRADES if pred >= target_mean_strength(g, sd)]
    return max(ok) if ok else None


def _sweep(meta, best, base, key_fn, values):
    rows = [key_fn(base, v) for v in values]
    X = pd.concat(rows, ignore_index=True)[FEATURES]
    return best.predict(X)


def sandstone_sweep(best, mix, steps=SANDSTONE_LEVELS):
    """Vary % sandstone replacement (0, 5, 10, 15, 20 % - the laboratory levels); keep everything else fixed."""
    steps = np.array(steps)
    tot = mix["granite"] + mix["sandstone"]
    out = []
    for pct in steps:
        s = tot * pct / 100
        out.append(mix_to_frame(mix["cement"], mix["fine"], tot - s, s, mix["water"], 28, mix["fly"], mix["ggbs"], mix["sp"], mix["wc"]))
    X = pd.concat(out, ignore_index=True)[FEATURES]
    return pd.DataFrame({"sandstone_pct": steps, "pred_28d": best.predict(X)})


def age_sweep(best, mix, ages=(1, 3, 7, 14, 21, 28, 56, 90)):
    X = pd.concat([mix_to_frame(mix["cement"], mix["fine"], mix["granite"], mix["sandstone"], mix["water"], a,
                                mix["fly"], mix["ggbs"], mix["sp"], mix["wc"]) for a in ages], ignore_index=True)[FEATURES]
    return pd.DataFrame({"age_days": ages, "pred": best.predict(X)})


def wc_sweep(best, mix, wcs=np.linspace(0.35, 0.75, 21)):
    """Vary w/c by changing water at constant cement."""
    X = pd.concat([mix_to_frame(mix["cement"], mix["fine"], mix["granite"], mix["sandstone"], w * mix["cement"], 28,
                                mix["fly"], mix["ggbs"], mix["sp"], w) for w in wcs], ignore_index=True)[FEATURES]
    return pd.DataFrame({"wc": wcs, "pred_28d": best.predict(X)})


def recommendations(meta, best, mix, pred28, fck, sd=STD_DEV_MPA):
    """Rule + model-based engineering advice. mix: dict of inputs (kg/m3)."""
    tgt = target_mean_strength(fck, sd)
    recs, status = [], None
    margin = pred28 - tgt
    if margin >= 0:
        status = "PASS"
        recs.append(("good", f"Predicted 28-day strength {pred28:.1f} MPa meets the target mean strength {tgt:.1f} MPa "
                             f"(f_ck {fck} + {MARGIN_FACTOR}×{sd:g}) with a {margin:.1f} MPa margin."))
    elif margin > -3:
        status = "MARGINAL"
        recs.append(("warn", f"Predicted 28-day strength {pred28:.1f} MPa is only {-margin:.1f} MPa below the target mean "
                             f"{tgt:.1f} MPa - marginal. Trial cubes are essential."))
    else:
        status = "FAIL"
        recs.append(("bad", f"Predicted 28-day strength {pred28:.1f} MPa is {-margin:.1f} MPa below the target mean {tgt:.1f} MPa."))

    # maximum sandstone replacement that still meets target
    sw = sandstone_sweep(best, mix)
    ok = sw[sw.pred_28d >= tgt]
    cur_pct = 100 * mix["sandstone"] / max(mix["granite"] + mix["sandstone"], 1e-9)
    if len(ok):
        # contiguous from the first passing level up to the first failure after it
        first = ok.sandstone_pct.min()
        run = [first]
        for p in sw.sandstone_pct[sw.sandstone_pct > first]:
            if sw.loc[sw.sandstone_pct == p, "pred_28d"].iloc[0] >= tgt:
                run.append(p)
            else:
                break
        cap = " Levels tested: 0, 5, 10, 15 and 20 % (the laboratory series)."
        recs.append(("info", f"Model sweep: with this cement/water/aggregate system the highest sandstone replacement that still "
                             f"meets {tgt:.1f} MPa is about {max(run):.0f} % of the coarse aggregate (you entered {cur_pct:.0f} %)." + cap))
    else:
        recs.append(("warn", "Model sweep: no sandstone replacement level (0, 5, 10, 15 or 20 %) meets the target with this cement/water system - "
                             "improve the paste first (lower w/c or higher cement)."))
    # fix suggestions if not passing
    if margin < 0:
        ws = wc_sweep(best, mix)
        cur_wc = mix["wc"]
        good = ws[(ws.pred_28d >= tgt) & (ws.wc <= cur_wc)]
        if len(good):
            w = good.wc.max()
            recs.append(("info", f"Lowering w/c from {cur_wc:.2f} to about {w:.2f} (cement fixed) is predicted to reach the target; "
                                 f"use a superplasticizer to keep workability."))
        else:
            for f in (1.05, 1.1, 1.15, 1.2, 1.25, 1.3):
                X = mix_to_frame(mix["cement"] * f, mix["fine"], mix["granite"], mix["sandstone"], mix["water"] * f, 28,
                                 mix["fly"], mix["ggbs"], mix["sp"], mix["wc"])
                if float(best.predict(X)[0]) >= tgt:
                    recs.append(("info", f"Raising cement (and water) by about {100 * (f - 1):.0f} % at constant w/c is predicted to reach the target."))
                    break
            else:
                recs.append(("warn", "Neither a lower w/c nor up to +30 % cement reaches the target in the model - consider a lower strength class or admixtures."))
    wcv = mix["wc"]
    if wcv > 0.60:
        recs.append(("warn", f"w/c = {wcv:.2f} is above 0.60: higher porosity and poorer durability are generally expected."))
    if wcv < 0.35:
        recs.append(("info", f"w/c = {wcv:.2f} is low: a superplasticizer is needed for adequate workability and compaction."))
    if mix["age"] < 28:
        recs.append(("info", "Strength continues to develop after the age entered; the grade decision is always made at 28 days."))
    recs.append(("info", "Keep specimens moist-cured for at least 7 days (ideally 28); early drying lowers strength below prediction."))
    return status, tgt, recs
