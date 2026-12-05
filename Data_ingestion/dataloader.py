import pandas as pd
import numpy as np
from pathlib import Path
from Data_ingestion.validation import (
    detect_outliers_iqr,
    detect_outliers_zscore
)

def load_csv(file_path):
    extension=Path(file_path).suffix.lower()

    if extension==".csv":
        df=pd.read_csv(file_path)
    elif extension==".json":
        df=pd.read_json(file_path)
    elif extension in (".xlsx", ".xls"):
        df = pd.read_excel(file_path)

    elif extension == ".parquet":
        df = pd.read_parquet(file_path)

    else:
        raise ValueError(f"Unsupported file format: {extension}")

    return df

def data_profiler(df):
    numeric_df= df.select_dtypes(include="number")
    print(numeric_df.columns)
    profile= {}

    for column in numeric_df.columns:
        series=numeric_df[column]
        valid= series[np.isfinite(series)]
        details={
            "count":len(valid),
            "missing_count":int(series.isna().sum()),
            "non_finite_count":int((series.notna()&~np.isfinite(series)).sum())
        }
        if len(valid)<4:
            details["status"]="Insufficient data"
            details["recommended_method"] = None

            profile[column] = details
            continue
        
        details.update({
            "mean": valid.mean(),
            "median": valid.median(),
            "std": valid.std(),
            "skewness": valid.skew()
        })
        
        if valid.nunique()==1:   #Checks for unique values if there is only one unique value in the column
            details["status"]="Constant value"
            details["recommended_method"] = None
            profile[column] = details
            continue
        else:
            skewness=details["skewness"]
            if not np.isfinite(skewness):
                details["status"]="Invalid_statistics"
                details["recommended_method"] = None
            else:
                details["status"]="ready"
                if abs(skewness)<0.5:
                    details["recommended_method"]="zscore"
                else:
                    details["recommended_method"]="iqr"
        profile[column]=details
    return profile

def detect_outliers(df,profile):
    
    if not isinstance(profile, dict):
            raise TypeError("Expected a profile dictionary")
    
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame")
    
    results={}
    
    for column, details in profile.items():
        if column not in df.columns:
            raise ValueError(
                f"Column '{column}' does not exist in DataFrame"
            )
        status=details.get("status")
        if status!="ready":
            results[column]={
                "status":status,
                "method":None,
                "outlier_values": [],
                "outlier_indices": []
            }
            continue
        method=details["recommended_method"]
        if method == "iqr":
            outliers = detect_outliers_iqr(df[column])

        elif method == "zscore":
            outliers = detect_outliers_zscore(df[column])

        else:
            raise ValueError(
                f"Unsupported detection method: {method}"
            )
        results[column] = {
            "status": "completed",
            "method": method,
            "outlier_values": outliers.tolist(),
            "outlier_indices": outliers.index.tolist()
        }

    return results

df = load_csv("data/sample_data.csv")
profile = data_profiler(df)
    


