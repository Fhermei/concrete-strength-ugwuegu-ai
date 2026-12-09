"""Project-wide configuration: student identity, topic, feature definitions, palette."""
from pathlib import Path

STUDENT_NAME = "MBEYI, PASCHAL AGHA"
MATRIC_NO = "2021100000511"
TOPIC = ("Artificial Intelligence Method for Predicting the Strength of "
         "Concrete Using Ugwuegu Sandstone")
PROGRAMME = "PhD Seminar Paper - Civil Engineering"

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
RESULT_DIR = BASE_DIR / "results"
FIG_DIR = BASE_DIR / "figures"
RAW_CSV = DATA_DIR / "MERGED_CONCRETE_DATASET_V2.csv"
MODEL_CSV = DATA_DIR / "model_dataset.csv"

SEED = 42
TARGET = "compressive_strength_mpa"

# Inputs requested by the researcher: cement, fine aggregate, coarse aggregate (granite),
# Ugwuegu sandstone, water, water-cement ratio, curing age + optional fly ash, GGBS, superplasticizer.
BASE_FEATURES = ["cement", "fine_aggregate", "coarse_aggregate", "sandstone", "water",
                 "water_cement_ratio", "age_days", "fly_ash", "ggbs_slag", "superplasticizer"]
ENGINEERED = ["sandstone_pct", "water_binder_ratio"]   # sandstone % of coarse; water / (cement+fly ash+GGBS)
FEATURES = BASE_FEATURES + ENGINEERED

LABELS = {
    "cement": "Cement (kg/m³)",
    "fine_aggregate": "Fine aggregate / sand (kg/m³)",
    "coarse_aggregate": "Granite coarse aggregate (kg/m³)",
    "sandstone": "Ugwuegu sandstone (kg/m³)",
    "water": "Water (kg/m³)",
    "water_cement_ratio": "Water-cement ratio",
    "age_days": "Curing age (days)",
    "fly_ash": "Fly ash (kg/m³)",
    "ggbs_slag": "GGBS slag (kg/m³)",
    "superplasticizer": "Superplasticizer (kg/m³)",
    "sandstone_pct": "Sandstone replacement (% of coarse)",
    "water_binder_ratio": "Water-binder ratio",
    TARGET: "Compressive strength (MPa)",
}
SHORT = {
    "cement": "Cement", "fine_aggregate": "Sand", "coarse_aggregate": "Granite",
    "sandstone": "Sandstone", "water": "Water", "water_cement_ratio": "W/C",
    "age_days": "Age", "fly_ash": "Fly ash", "ggbs_slag": "GGBS",
    "superplasticizer": "SP", "sandstone_pct": "Sandstone %", "water_binder_ratio": "W/B", TARGET: "f'c",
}

# Distinct, colour-blind-friendly palette (one colour per model)
MODEL_COLORS = {
    "Multiple Linear Regression": "#6C757D",
    "Decision Tree": "#E76F51",
    "Random Forest": "#2A9D8F",
    "Extra Trees": "#8AB17D",
    "Gradient Boosting": "#F4A261",
    "HistGradientBoosting": "#E9C46A",
    "SVR": "#7B5EA7",
    "MLP Neural Network": "#D1495B",
    "XGBoost": "#1D70A2",
    "LightGBM": "#00A6A6",
    "CatBoost": "#B5838D",
}
NAVY, BLUE, CYAN, SAND, ORANGE, ROCK, RED, GREEN, PURPLE = (
    "#0B3C5D", "#1D70A2", "#2EC4B6", "#E9C46A", "#F4A261", "#6C757D", "#E76F51", "#2A9D8F", "#7B5EA7")

# Characteristic strength classes (N/mm²) and margin used for target mean strength
GRADES = [15, 20, 25, 30, 35, 40, 45, 50]
MARGIN_FACTOR = 1.64     # 5 % defective fraction
STD_DEV_MPA = 5.0        # assumed site standard deviation (editable in the app)


# Physics-guided monotone constraints used by the gradient-boosting family:
# more water -> weaker, more cement -> stronger, older -> stronger (all else equal)
MONOTONE = {"water": -1, "water_cement_ratio": -1, "water_binder_ratio": -1, "cement": 1, "age_days": 1}


def monotone_list(features=None):
    features = features or FEATURES
    return [MONOTONE.get(f, 0) for f in features]


def add_derived(df):
    """(Re)compute w/c, w/b and sandstone % from the raw constituents."""
    df = df.copy()
    df["water_cement_ratio"] = df["water"] / df["cement"]
    df["water_binder_ratio"] = df["water"] / (df["cement"] + df["fly_ash"] + df["ggbs_slag"])
    tot = df["coarse_aggregate"] + df["sandstone"]
    df["sandstone_pct"] = 100.0 * df["sandstone"] / tot.where(tot > 0, 1.0)
    return df


# ---- Supervisor's corrections -------------------------------------------------------------
# (1) Mix designs entered as nominal ratios by mass, cement : sand : coarse aggregate
RATIO_PRESETS = {"1 : 2 : 4": (2.0, 4.0), "1 : 3 : 6": (3.0, 6.0),
                 "1 : 4 : 8": (4.0, 8.0), "1 : 5 : 10": (5.0, 10.0)}
CUSTOM_RATIO = "Custom ratio"
# (2) Sandstone replacing granite is restricted to the researcher's laboratory levels
SANDSTONE_LEVELS = [0, 5, 10, 15, 20]
# Relative densities (t/m3) used to convert a ratio into kg per m3 of compacted concrete
SG = {"cement": 3.15, "sand": 2.65, "granite": 2.65, "sandstone": 2.55,
      "fly_ash": 2.30, "ggbs_slag": 2.90, "water": 1.00}
ENTRAPPED_AIR = 0.01      # 1 % entrapped air by volume
