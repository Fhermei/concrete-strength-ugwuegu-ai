"""Step 1-2 of the pipeline: load the merged dataset and keep ONLY what the topic needs."""
import numpy as np
import pandas as pd
from .config import *


def load_raw(path=RAW_CSV):
    return pd.read_csv(path, low_memory=False)


def build_model_dataset(raw: pd.DataFrame, log=print):
    """Scope filter.

    Keeps rows flagged ``model_use_hint == 'core'`` in the merged file: conventional
    cement-sand-coarse-aggregate concretes (with optional fly ash / GGBS / superplasticizer)
    plus the Ugwuegu-sandstone laboratory data. Specialised families (UHPC, geopolymer,
    recycled aggregate, foamed, ...) are excluded because they fall outside the topic.
    """
    n0 = len(raw)
    df = raw[raw["model_use_hint"] == "core"].copy()
    log(f"[data] raw rows: {n0:,} -> in-scope 'core' rows: {len(df):,}")

    # sandstone / SCMs not reported => not used in the mix => 0 kg/m3
    for c in ["sandstone", "fly_ash", "ggbs_slag", "superplasticizer"]:
        df[c] = df[c].fillna(0.0)

    # w/c: use reported, otherwise compute water / cement
    wc = df["water"] / df["cement"].replace(0, np.nan)
    df["water_cement_ratio"] = df["water_cement_ratio"].fillna(wc)

    need = BASE_FEATURES + [TARGET]
    before = len(df)
    df = df.dropna(subset=need)
    df = df[(df.cement > 0) & (df.water > 0) & (df.age_days > 0) & (df[TARGET] > 0)]
    df = df[(df.coarse_aggregate + df.sandstone) > 0]
    log(f"[data] dropped incomplete / impossible rows: {before - len(df)}")

    df["water_binder_ratio"] = df.water / (df.cement + df.fly_ash + df.ggbs_slag)
    tot = df.coarse_aggregate + df.sandstone
    df["sandstone_pct"] = 100.0 * df.sandstone / tot

    keep = ["source_id", "concrete_family", "mix_id", "coarse_rock_type"] + FEATURES + [TARGET]
    df = df[keep]
    before = len(df)
    df = df.drop_duplicates(subset=FEATURES + [TARGET]).reset_index(drop=True)
    log(f"[data] removed exact duplicate specimens: {before - len(df)}")

    # group id = one concrete mix (so that the same mix tested at several ages never
    # appears in both training and testing -> honest 'new-mix' generalisation test)
    sig_cols = ["cement", "fine_aggregate", "coarse_aggregate", "sandstone", "water",
                "fly_ash", "ggbs_slag", "superplasticizer"]
    sig = df[sig_cols].round(1).astype(str).agg("|".join, axis=1)
    df["mix_group"] = pd.factorize(sig)[0]
    log(f"[data] final modelling dataset: {len(df):,} specimens, {df.mix_group.nunique():,} distinct mixes")
    return df


def prepare(log=print, save=True):
    raw = load_raw()
    df = build_model_dataset(raw, log)
    if save:
        df.to_csv(MODEL_CSV, index=False)
    return raw, df
