import pandas as pd
import numpy as np

def get_valid_values(series):
    if not isinstance(series, pd.Series):
        raise TypeError("Expected a pandas Series")
    valid_mask=np.isfinite(series)
    valid_values=series[valid_mask]
    return valid_values

def detect_outliers_iqr(series, multiplier=1.5):
    if multiplier <= 0:
        raise ValueError("Multiplier must be positive")

    valid = get_valid_values(series)

    if len(valid) < 4:
        return valid.iloc[0:0]
    
    q1=valid.quantile(0.25)
    q3=valid.quantile(0.75)

    iqr=q3-q1
    lower_bound=q1-multiplier*iqr
    upper_bound=q3+multiplier*iqr

    outliers=series[(series<lower_bound)| (series>upper_bound)]

    return outliers

def detect_outliers_zscore(series, threshold=3):
    if threshold <= 0:
        raise ValueError("Threshold must be positive")

    valid = get_valid_values(series)
    if len(valid) < 4:
        return valid.iloc[0:0]
    mean = valid.mean()
    std = valid.std()
    
    if std==0 or not np.isinfinite(std):
        return valid.iloc[0:0]
    
    z_scores=(series-mean)/std
    
    outliers=series[z_scores.abs()>threshold]
    
    return outliers