import numpy as np
import pandas as pd
from Data_ingestion.dataloader import data_profiler, detect_outliers, load_csv

def test_empty_dataframe():

    df = pd.DataFrame()

    result = data_profiler(df)

    assert result == {}
    
def test_non_numeric_dataframe():
    df = pd.DataFrame({
        "name": ["Alice", "Bob", "Charlie"],
        "city": ["Delhi", "Mumbai", "Pune"]
    })
    
    result=data_profiler(df)
    assert result=={}
    
def test_normal_numeric_dataframe():

    df = pd.DataFrame({
        "temperature": [10, 20, 30, 40, 50]
    })

    result = data_profiler(df)

    profile = result["temperature"]

    assert profile["count"] == 5
    assert profile["mean"] == 30
    assert profile["median"] == 30
    assert profile["missing_count"] == 0
    assert profile["non_finite_count"] == 0

    assert profile["status"] == "ready"
    assert profile["recommended_method"] == "zscore"
    
def test_zscore_outlier_detection():

    df = pd.DataFrame({
        "temperature": [20, 21, 19, 22, 20, 21, 19, 100]
    })

    profile = data_profiler(df)

    result = detect_outliers(df, profile)

    assert "temperature" in result
    assert 100 in result["temperature"]["outlier_values"]
    
def test_multiple_zscore_outliers():

    df = pd.DataFrame({
        "temperature": [
            20, 21, 19, 22, 20, 21, 19,
            100, 120
        ]
    })

    profile = data_profiler(df)
    result = detect_outliers(df, profile)

    assert 100 in result["temperature"]["outlier_values"]
    assert 120 in result["temperature"]["outlier_values"]

    assert len(result["temperature"]["outlier_values"]) == 2