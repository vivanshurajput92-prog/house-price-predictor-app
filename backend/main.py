"""
House Price Predictor — FastAPI Backend
========================================
Loads a serialized Scikit-Learn Ridge Regression pipeline and exposes
a /predict POST endpoint. The frontend only sends 6 key features; the
remaining columns are filled with neutral baseline values.

Launch:
    python -m uvicorn main:app --reload
"""

import numpy as np
import pandas as pd
import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from contextlib import asynccontextmanager
import warnings
import sklearn.compose._column_transformer as _ct_module
from sklearn.impute import SimpleImputer

# ---------------------------------------------------------------------------
# Compatibility shims for models saved with scikit-learn 1.6.1 running on 1.8+
# ---------------------------------------------------------------------------

# 1. _RemainderColsList was removed in sklearn >= 1.8
if not hasattr(_ct_module, "_RemainderColsList"):
    class _RemainderColsList(list):
        """Shim for sklearn <1.8 pickled ColumnTransformer objects."""
        def get_indexer(self, target):
            return list(range(len(target)))
    _ct_module._RemainderColsList = _RemainderColsList

# 2. SimpleImputer in 1.8 expects _fill_dtype which 1.6.1 pickles lack.
#    We monkey-patch __setstate__ to inject it if missing.
_original_setstate = getattr(SimpleImputer, "__setstate__", None)

def _patched_setstate(self, state):
    # Inject _fill_dtype if missing from the old pickle
    if "_fill_dtype" not in state and "statistics_" in state:
        import numpy as _np
        state["_fill_dtype"] = _np.asarray(state["statistics_"]).dtype
    if _original_setstate:
        _original_setstate(self, state)
    else:
        self.__dict__.update(state)

SimpleImputer.__setstate__ = _patched_setstate

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

# ---------------------------------------------------------------------------
# Pydantic request schema — only the 6 features the user provides
# ---------------------------------------------------------------------------

class HouseFeatures(BaseModel):
    OverallQual: int = Field(..., ge=1, le=10, description="Overall material and finish quality (1-10)")
    TotalSF: float = Field(..., gt=0, description="Total square footage (basement + 1st + 2nd floor)")
    Neighborhood: str = Field(..., description="Physical location within Ames city limits")
    YearBuilt: int = Field(..., ge=1872, le=2026, description="Original construction date")
    GarageCars: int = Field(..., ge=0, le=5, description="Size of garage in car capacity")
    FullBath: int = Field(..., ge=0, le=4, description="Full bathrooms above grade")


# ---------------------------------------------------------------------------
# The exact 80 columns from the training set (including 'Id')
# ---------------------------------------------------------------------------

ALL_COLUMNS = [
    "Id", "MSSubClass", "MSZoning", "LotFrontage", "LotArea", "Street",
    "Alley", "LotShape", "LandContour", "Utilities", "LotConfig",
    "LandSlope", "Neighborhood", "Condition1", "Condition2", "BldgType",
    "HouseStyle", "OverallQual", "OverallCond", "YearBuilt", "YearRemodAdd",
    "RoofStyle", "RoofMatl", "Exterior1st", "Exterior2nd", "MasVnrType",
    "MasVnrArea", "ExterQual", "ExterCond", "Foundation", "BsmtQual",
    "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinSF1",
    "BsmtFinType2", "BsmtFinSF2", "BsmtUnfSF", "TotalBsmtSF", "Heating",
    "HeatingQC", "CentralAir", "Electrical", "1stFlrSF", "2ndFlrSF",
    "LowQualFinSF", "GrLivArea", "BsmtFullBath", "BsmtHalfBath",
    "FullBath", "HalfBath", "BedroomAbvGr", "KitchenAbvGr", "KitchenQual",
    "TotRmsAbvGrd", "Functional", "Fireplaces", "FireplaceQu",
    "GarageType", "GarageYrBlt", "GarageFinish", "GarageCars",
    "GarageArea", "GarageQual", "GarageCond", "PavedDrive", "WoodDeckSF",
    "OpenPorchSF", "EnclosedPorch", "3SsnPorch", "ScreenPorch",
    "PoolArea", "PoolQC", "Fence", "MiscFeature", "MiscVal", "MoSold",
    "YrSold", "SaleType", "SaleCondition",
]

# ---------------------------------------------------------------------------
# Neutral / baseline defaults for every column
# These are typical median or most-frequent values from the Ames dataset.
# ---------------------------------------------------------------------------

BASELINE: dict = {
    # --- Identifiers ---
    "Id":               1,
    # --- Numerical (medians / neutral zeros) ---
    "MSSubClass":       20,
    "LotFrontage":      69.0,
    "LotArea":          9478,
    "MasVnrArea":       0.0,
    "BsmtFinSF1":       383.5,
    "BsmtFinSF2":       0.0,
    "BsmtUnfSF":        477.5,
    "TotalBsmtSF":      991.5,
    "1stFlrSF":         1087,
    "2ndFlrSF":         0,
    "LowQualFinSF":     0,
    "GrLivArea":        1464,
    "BsmtFullBath":     0,
    "BsmtHalfBath":     0,
    "FullBath":         2,
    "HalfBath":         0,
    "BedroomAbvGr":     3,
    "KitchenAbvGr":     1,
    "TotRmsAbvGrd":     6,
    "Fireplaces":       1,
    "GarageYrBlt":      1980.0,
    "GarageCars":       2,
    "GarageArea":       472.0,
    "WoodDeckSF":       0,
    "OpenPorchSF":      25,
    "EnclosedPorch":    0,
    "3SsnPorch":        0,
    "ScreenPorch":      0,
    "PoolArea":         0,
    "MiscVal":          0,
    "MoSold":           6,
    "YrSold":           2008,
    "OverallQual":      6,
    "OverallCond":      5,
    "YearBuilt":        1973,
    "YearRemodAdd":     1994,
    # --- Categorical (most frequent / neutral) ---
    "MSZoning":         "RL",
    "Street":           "Pave",
    "Alley":            "None",
    "LotShape":         "Reg",
    "LandContour":      "Lvl",
    "Utilities":        "AllPub",
    "LotConfig":        "Inside",
    "LandSlope":        "Gtl",
    "Neighborhood":     "NAmes",
    "Condition1":       "Norm",
    "Condition2":       "Norm",
    "BldgType":         "1Fam",
    "HouseStyle":       "1Story",
    "RoofStyle":        "Gable",
    "RoofMatl":         "CompShg",
    "Exterior1st":      "VinylSd",
    "Exterior2nd":      "VinylSd",
    "MasVnrType":       "None",
    "ExterQual":        "TA",
    "ExterCond":        "TA",
    "Foundation":       "PConc",
    "BsmtQual":         "TA",
    "BsmtCond":         "TA",
    "BsmtExposure":     "No",
    "BsmtFinType1":     "Unf",
    "BsmtFinType2":     "Unf",
    "Heating":          "GasA",
    "HeatingQC":        "Ex",
    "CentralAir":       "Y",
    "Electrical":       "SBrkr",
    "KitchenQual":      "TA",
    "Functional":       "Typ",
    "FireplaceQu":      "None",
    "GarageType":       "Attchd",
    "GarageFinish":     "Unf",
    "GarageQual":       "TA",
    "GarageCond":       "TA",
    "PavedDrive":       "Y",
    "PoolQC":           "None",
    "Fence":            "None",
    "MiscFeature":      "None",
    "SaleType":         "WD",
    "SaleCondition":    "Normal",
}


# ---------------------------------------------------------------------------
# Application lifespan — load model once at startup
# ---------------------------------------------------------------------------

ml_model = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global ml_model
    try:
        ml_model = joblib.load("house_price_model.pkl")
        print("[OK] Model loaded successfully.")
    except FileNotFoundError:
        print("[ERROR] house_price_model.pkl not found in the working directory!")
        raise
    yield
    # Cleanup (if needed)
    ml_model = None
    print("[INFO] Model unloaded.")


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="House Price Predictor API",
    description="Predicts house prices using a Ridge Regression pipeline trained on the Ames Housing dataset.",
    version="1.0.0",
    lifespan=lifespan,
)

# Allow the local frontend (file:// or localhost dev server) to call the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Health-check
# ---------------------------------------------------------------------------

@app.get("/")
async def root():
    return {"status": "ok", "message": "House Price Predictor API is running."}


# ---------------------------------------------------------------------------
# Prediction endpoint
# ---------------------------------------------------------------------------

@app.post("/predict")
async def predict_price(features: HouseFeatures):
    """
    Accept 6 user-facing features, build the full 79-column DataFrame,
    run the pipeline, and return the predicted sale price.
    """
    if ml_model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    # Start with all baseline values
    row = dict(BASELINE)

    # Override with user-supplied values
    row["OverallQual"]  = features.OverallQual
    row["Neighborhood"] = features.Neighborhood
    row["YearBuilt"]    = features.YearBuilt
    row["YearRemodAdd"]  = features.YearBuilt   # Sensible default: same as built
    row["GarageCars"]   = features.GarageCars
    row["GarageArea"]   = features.GarageCars * 220  # ~220 sqft per car slot
    row["GarageYrBlt"]  = float(features.YearBuilt)
    row["FullBath"]     = features.FullBath

    # Distribute TotalSF across the component columns
    total_sf = features.TotalSF
    row["TotalBsmtSF"]  = total_sf * 0.35
    row["1stFlrSF"]     = int(total_sf * 0.45)
    row["2ndFlrSF"]     = int(total_sf * 0.20)
    row["GrLivArea"]    = row["1stFlrSF"] + row["2ndFlrSF"]

    # Sensible derived defaults
    row["TotRmsAbvGrd"] = max(4, features.FullBath + 3)

    # Build the DataFrame in the exact column order the pipeline expects
    df = pd.DataFrame([row], columns=ALL_COLUMNS)

    try:
        prediction = ml_model.predict(df)
        raw_value = float(prediction[0])

        # Heuristic: if the predicted value is small (< 100), assume
        # the target was log1p-transformed and reverse it.
        if raw_value < 100:
            predicted_price = float(np.expm1(raw_value))
        else:
            predicted_price = raw_value

        # Ensure we don't return a negative price
        predicted_price = max(predicted_price, 0)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

    return {
        "predicted_price": round(predicted_price, 2),
        "formatted_price": f"${predicted_price:,.0f}",
        "features_received": features.model_dump(),
    }
