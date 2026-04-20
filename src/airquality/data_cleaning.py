"""
Data Cleaning Functions for Air Quality Analysis

This module contains functions for preprocessing and cleaning air quality
sensor data, including:
- Removing invalid sensor values
- Handling frozen (stuck) sensor readings
- Reindexing to hourly frequency
- Computing cleaning metrics
"""

import pandas as pd
import numpy as np
from typing import List, Tuple, Dict, Any


def clean_dataframe(
    df: pd.DataFrame,
    col_name: str = "CO media horaria",
    invalid_threshold: float = 6.0,
    min_frozen_length: int = 2
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Clean a single DataFrame by removing invalid and frozen values.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame with datetime index and sensor column.
    col_name : str
        Name of the column to clean (default: "CO media horaria").
    invalid_threshold : float
        Values below this threshold are considered invalid sensor readings
        (default: 6.0).
    min_frozen_length : int
        Minimum consecutive equal values to consider as "frozen" sensor
        (default: 2).

    Returns
    -------
    Tuple[pd.DataFrame, Dict[str, Any]]
        - Cleaned DataFrame
        - Dictionary with cleaning metrics

    Notes
    -----
    The cleaning process:
    1. Count initial NaN values
    2. Mark values < threshold as NaN (invalid sensor readings)
    3. Reindex to hourly frequency using asfreq("h")
    4. Detect and mark frozen values as NaN (keeping first value of each run)
    5. Compute final metrics
    """
    df = df.copy()
    total_rows = len(df)

    # 1) Initial NaN count
    nan_before = df[col_name].isna().sum()
    pct_nan_before = (nan_before / total_rows * 100) if total_rows else 0

    # 2) Mark invalid sensor values as NaN
    invalid_mask = df[col_name] < invalid_threshold
    invalid_count = invalid_mask.sum()
    pct_invalid = (invalid_count / total_rows * 100) if total_rows else 0
    df.loc[invalid_mask, col_name] = np.nan

    # 3) Reindex to hourly frequency
    df = df.asfreq("h")
    rows_after_asfreq = len(df)

    # 4) Detect and mark frozen values as NaN
    s = df[col_name]
    grp = (s.ne(s.shift()) | s.isna()).cumsum()

    frozen_removed = 0
    frozen_mask = pd.Series(False, index=df.index)

    for _, g in s.groupby(grp):
        if g.notna().all() and len(g) >= min_frozen_length:
            # Mark all but the first value in the frozen segment as NaN
            idx = g.index[1:]
            frozen_mask.loc[idx] = True
            frozen_removed += len(idx)

    df.loc[frozen_mask, col_name] = np.nan
    pct_frozen = (frozen_removed / rows_after_asfreq * 100) if rows_after_asfreq else 0

    # 5) Final metrics
    nan_after = df[col_name].isna().sum()
    missing_pct = (nan_after / rows_after_asfreq * 100) if rows_after_asfreq else 0

    metrics = {
        "filas_originales": int(total_rows),
        "filas_tras_asfreq": int(rows_after_asfreq),
        "nan_antes": int(nan_before),
        "pct_nan_inicial": round(pct_nan_before, 2),
        "invalidos_bajo_umbral": int(invalid_count),
        "pct_invalidos": round(pct_invalid, 2),
        "congelados_marcados_nan": int(frozen_removed),
        "pct_congelados": round(pct_frozen, 2),
        "nan_final": int(nan_after),
        "pct_missing_final": round(missing_pct, 2),
    }

    return df, metrics


def clean_datasets(
    datasets: List[pd.DataFrame],
    station_names: List[str],
    col_name: str = "CO media horaria",
    invalid_threshold: float = 6.0,
    min_frozen_length: int = 2,
    verbose: bool = False
) -> Tuple[List[pd.DataFrame], pd.DataFrame]:
    """
    Clean multiple DataFrames and return cleaned data with summary metrics.

    Parameters
    ----------
    datasets : List[pd.DataFrame]
        List of DataFrames to clean.
    station_names : List[str]
        List of station names corresponding to each DataFrame.
    col_name : str
        Name of the column to clean (default: "CO media horaria").
    invalid_threshold : float
        Values below this threshold are considered invalid (default: 6.0).
    min_frozen_length : int
        Minimum consecutive equal values to consider as frozen (default: 2).
    verbose : bool
        If True, print progress information (default: False).

    Returns
    -------
    Tuple[List[pd.DataFrame], pd.DataFrame]
        - List of cleaned DataFrames
        - DataFrame with cleaning metrics for each station
    """
    cleaned_datasets = []
    results = []

    for df, estacion in zip(datasets, station_names):
        if verbose:
            print(f"Limpiando datos de estación: {estacion}")

        cleaned_df, metrics = clean_dataframe(
            df,
            col_name=col_name,
            invalid_threshold=invalid_threshold,
            min_frozen_length=min_frozen_length
        )

        metrics["estacion"] = estacion
        results.append(metrics)
        cleaned_datasets.append(cleaned_df)

    # Create summary DataFrame
    results_df = pd.DataFrame(results)
    # Reorder columns to put station name first
    cols = ["estacion"] + [c for c in results_df.columns if c != "estacion"]
    results_df = results_df[cols]

    return cleaned_datasets, results_df


def compute_error_percentages(
    datasets: List[pd.DataFrame],
    station_names: List[str],
    col_name: str = "CO media horaria",
    invalid_threshold: float = 6.0
) -> pd.DataFrame:
    """
    Compute percentages of different error types in raw data.

    Parameters
    ----------
    datasets : List[pd.DataFrame]
        List of raw DataFrames (before cleaning).
    station_names : List[str]
        List of station names.
    col_name : str
        Name of the column to analyze.
    invalid_threshold : float
        Threshold for invalid values.

    Returns
    -------
    pd.DataFrame
        DataFrame with error percentages per station.
    """
    results = []

    for df, estacion in zip(datasets, station_names):
        total_rows = len(df)

        if total_rows == 0:
            results.append({
                "estacion": estacion,
                "pct_zeros": 0,
                "pct_bajo_umbral": 0,
                "pct_congelados": 0,
                "pct_nan": 0
            })
            continue

        # Count NaN
        nan_rows = df[col_name].isna().sum()
        nan_pct = (nan_rows / total_rows) * 100

        # Count zeros
        count_zeros = (df[col_name] == 0).sum()
        zeros_pct = (count_zeros / total_rows) * 100

        # Count values below threshold (but not NaN)
        range_count = ((df[col_name] < invalid_threshold) & df[col_name].notna()).sum()
        range_pct = (range_count / total_rows) * 100

        # Count frozen values
        col = df[col_name]
        grouping_keys = (col != col.shift()).cumsum()
        grouped = col.groupby(grouping_keys)

        segments_filtered = [
            (key, segment)
            for key, segment in grouped
            if len(segment) >= 2 and segment.iloc[0] != 0 and pd.notna(segment.iloc[0])
        ]
        total_frozen_rows = sum(len(segment) - 1 for key, segment in segments_filtered)
        frozen_pct = (total_frozen_rows / total_rows) * 100

        results.append({
            "estacion": estacion,
            "pct_zeros": round(zeros_pct, 2),
            "pct_bajo_umbral": round(range_pct, 2),
            "pct_congelados": round(frozen_pct, 2),
            "pct_nan": round(nan_pct, 2)
        })

    return pd.DataFrame(results)
