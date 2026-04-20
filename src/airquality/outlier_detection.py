"""
Outlier Detection Functions for Air Quality Analysis

This module contains functions for detecting outliers in air quality sensor data
using different methods:
- Modified Z-Score
- IQR (Interquartile Range)
- Hampel filter
- Isolation Forest (ML)
- Local Outlier Factor — LOF (ML)
- Prophet confidence interval + Prophet residuals with IsolationForest (ML)

"""

import warnings

import pandas as pd
import numpy as np
from typing import Tuple
from hampel import hampel


def modif_z_score(x):
    """
    Calculate the Modified Z-Score for a series.

    The Modified Z-Score uses the median and MAD (Median Absolute Deviation)
    instead of mean and standard deviation, making it more robust to outliers.

    Parameters
    ----------
    x : pd.Series
        Data series to calculate modified z-scores for.

    Returns
    -------
    pd.Series
        Modified z-scores for each value.

    Notes
    -----
    Formula: MZ = 0.6745 * (x - median) / MAD
    where MAD = median(|x - median|)

    The constant 0.6745 is used to make the MAD comparable to the standard
    deviation for normally distributed data.
    """
    x_mid = x.median()
    mad = abs(x - x_mid).median()
    mz = 0.6745 * (x - x_mid) / mad

    return mz



def outliers_detection(
    data: pd.Series,
    station_name: str,
    method: str = "modifiedzscore",
    **kwargs
) -> Tuple[pd.DataFrame, pd.Index]:
    """
    Detect outliers in a data series using different methods.

    Parameters
    ----------
    data : pd.Series
        Data series to analyze for outliers.
    station_name : str
        Name of the station (for labeling results).
    method : str
        Detection method: "modifiedzscore", "iqr", or "hampel".
    **kwargs : dict
        Additional parameters depending on method:
        - modifiedzscore: threshold (float), modif_z_score (function)
        - iqr: (no additional params, uses 1.5*IQR)
        - hampel: window_size (int)

    Returns
    -------
    Tuple[pd.DataFrame, pd.Index]
        - DataFrame with outlier statistics
        - Index of outlier timestamps

    Examples
    --------
    >>> # Using IQR method
    >>> outliers_info, outliers_idx = outliers_detection(
    ...     df["CO media horaria"], "Station1", method="iqr"
    ... )

    >>> # Using Modified Z-Score
    >>> outliers_info, outliers_idx = outliers_detection(
    ...     df["CO media horaria"], "Station1",
    ...     method="modifiedzscore",
    ...     modif_z_score=modif_z_score,
    ...     threshold=3
    ... )

    >>> # Using Hampel filter
    >>> outliers_info, outliers_idx = outliers_detection(
    ...     df["CO media horaria"], "Station1",
    ...     method="hampel",
    ...     window_size=24
    ... )
    """
    # Remove NaN values before processing
    data = data.dropna()
    n_samples = len(data)

    if n_samples == 0:
        # Return empty results if no valid data
        empty_df = pd.DataFrame([{
            "Estación": station_name,
            "N": 0,
            f"Total Outliers {method}": 0,
            f"Outlier % {method}": np.nan,
        }])
        if method == "hampel":
            empty_df[f"Min outlier {method}"] = np.nan
            empty_df[f"Max outlier {method}"] = np.nan
        else:
            empty_df[f"Min outlier lower {method}"] = np.nan
            empty_df[f"Max outlier lower {method}"] = np.nan
            empty_df[f"Min outlier upper {method}"] = np.nan
            empty_df[f"Max outlier upper {method}"] = np.nan
        return empty_df, pd.Index([])

    if method == "modifiedzscore":
        threshold = kwargs["threshold"]
        modif_z_score_func = kwargs["modif_z_score"]
        scores = modif_z_score_func(data)
        outliers_lower = data[scores < -threshold]
        outliers_upper = data[modif_z_score_func(data) > threshold]

    elif method == "iqr":
        # Calcular Q1, Q3 e IQR
        Q1 = np.percentile(data, 25)
        Q3 = np.percentile(data, 75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        # Detectar outliers por debajo y por encima
        outliers_lower = data[data < lower_bound]
        outliers_upper = data[data > upper_bound]

    elif method == "hampel":
        window_size = kwargs["window_size"]
        result = hampel(data, window_size=window_size)

        outliers = data.iloc[result.outlier_indices]
        total_outliers = len(outliers)
        outlier_percentage = (total_outliers / n_samples * 100) if n_samples > 0 else np.nan

        return pd.DataFrame([{
            "Estación": station_name,
            "N": n_samples,
            f"Total Outliers {method}": total_outliers,
            f"Outlier % {method}": outlier_percentage,
            f"Min outlier {method}": min(outliers) if total_outliers > 0 else np.nan,
            f"Max outlier {method}": max(outliers) if total_outliers > 0 else np.nan
        }]), outliers.index

    else:
        raise ValueError(f"Unknown method: {method}. Use 'modifiedzscore', 'iqr', or 'hampel'.")

    # Common processing for modifiedzscore and iqr methods
    num_lower = len(outliers_lower)
    num_upper = len(outliers_upper)

    total_outliers = num_lower + num_upper
    outlier_percentage = (total_outliers / n_samples * 100) if n_samples > 0 else np.nan

    # Calcular el rango de los outliers, si existen
    if num_lower > 0:
        range_lower = (outliers_lower.min(), outliers_lower.max())
    else:
        range_lower = (np.nan, np.nan)

    if num_upper > 0:
        range_upper = (outliers_upper.min(), outliers_upper.max())
    else:
        range_upper = (np.nan, np.nan)

    return pd.DataFrame([{
        "Estación": station_name,
        "N": n_samples,
        f"Total Outliers {method}": total_outliers,
        f"Outlier % {method}": outlier_percentage,
        f"Min outlier lower {method}": range_lower[0],
        f"Max outlier lower {method}": range_lower[1],
        f"Min outlier upper {method}": range_upper[0],
        f"Max outlier upper {method}": range_upper[1]
    }]), pd.concat([outliers_lower, outliers_upper]).index


def calculate_outlier_weekday_distribution(
    outliers_idx: pd.Index,
    original_data: pd.Series
) -> dict:
    """
    Calculate the percentage of outliers by day of week.

    Parameters
    ----------
    outliers_idx : pd.Index
        Index of outlier timestamps (returned by outliers_detection).
    original_data : pd.Series
        Original complete data series with datetime index.

    Returns
    -------
    dict
        Dictionary with 7 entries {0: pct, ..., 6: pct} where
        Monday=0 and Sunday=6.
    """
    clean_data = original_data.dropna()

    if len(clean_data) == 0 or len(outliers_idx) == 0:
        return {i: 0.0 for i in range(7)}

    total_by_weekday = pd.Series(clean_data.index.dayofweek).value_counts()
    outliers_by_weekday = pd.Series(outliers_idx.dayofweek).value_counts()

    weekday_percentages = {}
    for day in range(7):
        total = total_by_weekday.get(day, 0)
        outliers = outliers_by_weekday.get(day, 0)
        weekday_percentages[day] = (outliers / total * 100) if total > 0 else 0.0

    return weekday_percentages


def calculate_outlier_monthly_distribution(
    outliers_idx: pd.Index,
    original_data: pd.Series
) -> dict:
    """
    Calculate the percentage of outliers by month.

    Parameters
    ----------
    outliers_idx : pd.Index
        Index of outlier timestamps (returned by outliers_detection).
    original_data : pd.Series
        Original complete data series with datetime index.

    Returns
    -------
    dict
        Dictionary with 12 entries {1: pct, ..., 12: pct}.
    """
    clean_data = original_data.dropna()

    if len(clean_data) == 0 or len(outliers_idx) == 0:
        return {i: 0.0 for i in range(1, 13)}

    total_by_month = clean_data.index.month.value_counts()
    outliers_by_month = outliers_idx.month.value_counts()

    month_percentages = {}
    for month in range(1, 13):
        total = total_by_month.get(month, 0)
        outliers = outliers_by_month.get(month, 0)
        month_percentages[month] = (outliers / total * 100) if total > 0 else 0.0

    return month_percentages


def calculate_outlier_distribution(
    outliers_idx: pd.Index,
    original_data: pd.Series
) -> dict:
    """
    Calculate the percentage of outliers by day of week and by month.

    Delegates to ``calculate_outlier_weekday_distribution`` and
    ``calculate_outlier_monthly_distribution``.  Kept for backward
    compatibility.

    Returns
    -------
    dict
        ``{'by_weekday': {0: pct, ..., 6: pct},
          'by_month':   {1: pct, ..., 12: pct}}``
    """
    return {
        'by_weekday': calculate_outlier_weekday_distribution(outliers_idx, original_data),
        'by_month': calculate_outlier_monthly_distribution(outliers_idx, original_data),
    }


def compute_distribution_table(
    proc_ds_filtered: list,
    estaciones: list,
    outliers_by_method: dict,
    distribution_fn,
    period_labels,
    col_name: str = "CO media horaria",
) -> tuple:
    """
    Build a pivoted distribution table for any temporal distribution function.

    Iterates over stations and detection methods, calls *distribution_fn*
    for each (outliers_idx, data) pair, then pivots the results into a wide
    DataFrame with one row per station and columns ``Period_Method``.

    Parameters
    ----------
    proc_ds_filtered : list[pd.DataFrame]
        Per-station DataFrames (same order as *estaciones*).
    estaciones : list[str]
        Station names.
    outliers_by_method : dict[str, list[pd.Index]]
        ``{method_name: [outlier_idx_station0, ...]}``
    distribution_fn : callable
        ``fn(outliers_idx, data) -> dict`` where keys are period identifiers.
    period_labels : list[str] | list[tuple[key, str]]
        If ``list[str]``, the strings are used both as dict keys and column
        labels.  If ``list[tuple]``, each element is ``(key, label)`` to map
        integer dict keys to readable column names.
    col_name : str
        Column to extract from each station DataFrame.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, list]
        ``(df_dist, df_summary, skipped)`` where:

        - *df_dist*: wide table (Estacion × Period_Method columns).
        - *df_summary*: mean percentage per method and period.
        - *skipped*: list of ``(station, reason)`` tuples.
    """
    # Resolve label mapping
    if period_labels and isinstance(period_labels[0], tuple):
        keys = [k for k, _ in period_labels]
        labels = [lbl for _, lbl in period_labels]
    else:
        keys = labels = period_labels

    n_proc = min(len(proc_ds_filtered), len(estaciones))
    metodos_orden = list(outliers_by_method.keys())
    rows = []
    skipped = []

    for i in range(n_proc):
        df_est = proc_ds_filtered[i]
        estacion = estaciones[i]

        try:
            if df_est is None or len(df_est) == 0:
                skipped.append((estacion, "DataFrame vacío"))
                continue
            if col_name not in df_est.columns:
                skipped.append((estacion, "Columna no encontrada"))
                continue

            data = df_est[col_name]
            if len(data.dropna()) < 10:
                skipped.append((estacion, f"Datos insuficientes ({len(data.dropna())} valores)"))
                continue

            for method_name, outliers_list in outliers_by_method.items():
                try:
                    outliers_idx = outliers_list[i]
                    if outliers_idx is None or len(outliers_idx) == 0:
                        dist = {k: 0.0 for k in keys}
                    else:
                        dist = distribution_fn(outliers_idx, data)

                    row = {'Estacion': estacion, 'Metodo': method_name}
                    for k, lbl in zip(keys, labels):
                        row[lbl] = dist.get(k, 0.0)
                    rows.append(row)
                except Exception as e:
                    warnings.warn(f"Error procesando {method_name} para {estacion}: {e}")
        except Exception as e:
            skipped.append((estacion, f"Error: {e}"))

    if not rows:
        empty = pd.DataFrame()
        return empty, empty, skipped

    df_long = pd.DataFrame(rows)

    # Pivot to wide: one row per station, columns = Label_Method
    df_pivot = df_long.set_index(['Estacion', 'Metodo']).stack().reset_index()
    df_pivot.columns = ['Estacion', 'Metodo', 'Periodo', 'Porcentaje']
    df_pivot['Columna'] = df_pivot['Periodo'] + '_' + df_pivot['Metodo']
    df_dist = df_pivot.pivot(
        index='Estacion', columns='Columna', values='Porcentaje'
    ).reset_index()

    # Order columns: group by period, then by method within each period
    cols_ordered = ['Estacion']
    for lbl in labels:
        for m in metodos_orden:
            cn = f"{lbl}_{m}"
            if cn in df_dist.columns:
                cols_ordered.append(cn)
    df_dist = df_dist[cols_ordered]

    # Summary: mean per method × period
    resumen = []
    for m in metodos_orden:
        fila = {'Metodo': m}
        for lbl in labels:
            cn = f"{lbl}_{m}"
            if cn in df_dist.columns:
                fila[lbl] = df_dist[cn].mean()
        resumen.append(fila)
    df_summary = pd.DataFrame(resumen)

    return df_dist, df_summary, skipped


def _classify_hour(hour):
    """Classify an hour (0-23) into a time slot."""
    if (hour >= 22) or (hour < 6):
        return 'Noche'
    elif 6 <= hour < 9:
        return 'Pico_Mañana'
    elif 17 <= hour < 20:
        return 'Pico_Tarde'
    else:  # 9-17 and 19-22
        return 'Resto'


_SLOTS = ['Noche', 'Pico_Mañana', 'Pico_Tarde', 'Resto']


def calculate_outlier_hourly_distribution(
    outliers_idx: pd.Index,
    original_data: pd.Series
) -> dict:
    """
    Proportion of outliers in each time slot (sums to 100%).

    For each slot the value is:
    ``(outliers in slot / total outliers) * 100``

    Time slots:
    Noche 22-06h, Pico_Mañana 06-09h, Pico_Tarde 17-20h, Resto 09-17h + 20-22h.
    """
    if len(outliers_idx) == 0:
        return {s: 0.0 for s in _SLOTS}

    outliers_slots = outliers_idx.hour.map(_classify_hour)
    outliers_by_slot = pd.Series(outliers_slots).value_counts()
    total_outliers = len(outliers_idx)

    return {
        slot: (outliers_by_slot.get(slot, 0) / total_outliers * 100)
        for slot in _SLOTS
    }


def calculate_slot_outlier_rate(
    outliers_idx: pd.Index,
    original_data: pd.Series
) -> dict:
    """
    Outlier rate within each time slot (does NOT sum to 100%).

    For each slot the value is:
    ``(outliers in slot / total data points in slot) * 100``

    This answers "what % of the data in each slot are outliers",
    controlling for the different number of hours per slot.

    Time slots:
    Noche 22-06h, Pico_Mañana 06-09h, Pico_Tarde 17-19h, Resto 09-17h + 19-22h.
    """
    clean_data = original_data.dropna()

    if len(clean_data) == 0 or len(outliers_idx) == 0:
        return {s: 0.0 for s in _SLOTS}

    data_slots = pd.Series(clean_data.index.hour.map(_classify_hour))
    outliers_slots = pd.Series(outliers_idx.hour.map(_classify_hour))

    total_by_slot = data_slots.value_counts()
    outliers_by_slot = outliers_slots.value_counts()

    result = {}
    for slot in _SLOTS:
        total = total_by_slot.get(slot, 0)
        n_out = outliers_by_slot.get(slot, 0)
        result[slot] = (n_out / total * 100) if total > 0 else 0.0

    return result


def calculate_outlier_weekly_distribution(
    outliers_idx: pd.Index,
    original_data: pd.Series,
) -> dict:
    """
    Calculate the percentage of outliers by ISO week.

    Parameters
    ----------
    outliers_idx : pd.Index
        Index of outlier timestamps.
    original_data : pd.Series
        Original complete data series with datetime index.

    Returns
    -------
    dict
        ``{'W01': pct, ..., 'W53': pct}`` for every ISO week present in the
        data.  Weeks with no observations are omitted.
    """
    clean_data = original_data.dropna()

    if len(clean_data) == 0 or len(outliers_idx) == 0:
        weeks = clean_data.index.isocalendar().week.unique() if len(clean_data) > 0 else []
        return {f"W{w:02d}": 0.0 for w in sorted(weeks)}

    data_weeks = clean_data.index.isocalendar().week
    outlier_weeks = outliers_idx.isocalendar().week

    total_by_week = data_weeks.value_counts()
    outliers_by_week = outlier_weeks.value_counts()

    all_weeks = sorted(total_by_week.index)
    result = {}
    for w in all_weeks:
        total = total_by_week.get(w, 0)
        out = outliers_by_week.get(w, 0)
        result[f"W{w:02d}"] = (out / total * 100) if total > 0 else 0.0

    return result


def get_top_n_outliers(
    data: pd.Series,
    outliers_idx: pd.Index,
    n: int = 10,
    highest: bool = True
) -> pd.DataFrame:
    """
    Get the top N highest (or lowest) outliers from the data.

    Parameters
    ----------
    data : pd.Series
        Original data series with datetime index.
    outliers_idx : pd.Index
        Indices of detected outliers (returned by outliers_detection).
    n : int, optional
        Number of outliers to return (default: 10).
    highest : bool, optional
        If True, return highest values; if False, return lowest (default: True).

    Returns
    -------
    pd.DataFrame
        DataFrame with columns ['Timestamp', 'Value'] containing the top N outliers,
        sorted by value (descending if highest=True, ascending if highest=False).

    Examples
    --------
    >>> outliers_info, outliers_idx = outliers_detection(
    ...     df["CO media horaria"], "Station1", method="iqr"
    ... )
    >>> top_10 = get_top_n_outliers(df["CO media horaria"], outliers_idx, n=10)
    >>> print(top_10)  # Shows the 10 highest outliers

    Notes
    -----
    - If there are fewer than N outliers, returns all available outliers
    - Useful for identifying extreme events or anomalies
    """
    if len(outliers_idx) == 0:
        # Return empty DataFrame if no outliers
        return pd.DataFrame(columns=['Timestamp', 'Value'])

    # Extract outlier values
    outlier_values = data.loc[outliers_idx]

    # Sort by value
    if highest:
        outlier_values = outlier_values.sort_values(ascending=False)
    else:
        outlier_values = outlier_values.sort_values(ascending=True)

    # Take top N
    top_n = outlier_values.head(n)

    # Create DataFrame with timestamp and value
    result = pd.DataFrame({
        'Timestamp': top_n.index,
        'Value': top_n.values
    }).reset_index(drop=True)

    return result


def get_intermediate_outliers(
    data: pd.Series,
    outliers_idx: pd.Index,
    n: int = 10,
) -> pd.DataFrame:
    """
    Select outliers whose values are closest to the data median.

    These are the *least extreme* flagged points — useful for inspecting
    whether the detection method is being too sensitive.

    Parameters
    ----------
    data : pd.Series
        Original data series with datetime index.
    outliers_idx : pd.Index
        Indices of detected outliers.
    n : int
        Number of intermediate outliers to return (default 10).

    Returns
    -------
    pd.DataFrame
        Columns ``['Timestamp', 'Value', 'Dist_to_Median']``, sorted by
        ascending distance to the series median.
    """
    if len(outliers_idx) == 0:
        return pd.DataFrame(columns=['Timestamp', 'Value', 'Dist_to_Median'])

    outlier_vals = data.loc[outliers_idx].dropna()
    median_val = data.dropna().median()
    dist = (outlier_vals - median_val).abs()
    closest = dist.sort_values().head(n)

    return pd.DataFrame({
        'Timestamp': closest.index,
        'Value': outlier_vals.loc[closest.index].values,
        'Dist_to_Median': closest.values,
    }).reset_index(drop=True)


def calculate_outlier_overlap(
    station_outliers_idx: pd.Index,
    station_name: str,
    all_outliers_lists: list,
    all_stations: list,
    time_window_hours: int = 1,
    all_datasets: list = None,
    col_name: str = "CO media horaria",
) -> dict:
    """
    Calculate temporal overlap of outliers between one station and all others.

    This function identifies outliers that occur simultaneously (or within a time
    window) across multiple stations, which can indicate regional events affecting
    air quality (e.g., weather patterns, traffic incidents, industrial events).

    Parameters
    ----------
    station_outliers_idx : pd.Index
        Outlier indices (timestamps) for the target station.
    station_name : str
        Name of the target station.
    all_outliers_lists : list
        List of outlier indices for all stations (same order as all_stations).
    all_stations : list
        List of station names (same order as all_outliers_lists).
    time_window_hours : int, optional
        Time window for matching in hours (±hours, default: 1).
        A match occurs if outliers are within ±time_window_hours.
    all_datasets : list[pd.DataFrame], optional
        Full DataFrames for all stations (same order as *all_stations*).
        When provided, a station is only considered for overlap if it has
        valid (non-NaN) data at the outlier timestamp.  When *None*, all
        stations are considered regardless of data availability.
    col_name : str, optional
        Column name for checking data validity (default: "CO media horaria").

    Returns
    -------
    dict
        Dictionary with overlap statistics:
        - 'station': name of target station
        - 'total_outliers': total number of outliers in target station
        - 'overlaps': dict with {other_station: count_of_overlapping_outliers}
        - 'overlap_percentage': dict with {other_station: percentage_of_overlap}
        - 'shared_timestamps': dict with {other_station: list_of_shared_timestamps}
        - 'summary': dict with aggregate statistics (total_matches, avg_overlap_pct, etc.)

    Examples
    --------
    >>> # Get outliers for all stations
    >>> iqr_outliers = IQR_outliers_index_list
    >>>
    >>> # Calculate overlap for station 0
    >>> overlap_stats = calculate_outlier_overlap(
    ...     iqr_outliers[0],
    ...     estaciones[0],
    ...     iqr_outliers,
    ...     estaciones,
    ...     time_window_hours=1
    ... )
    >>>
    >>> print(f"Station {overlap_stats['station']} has overlaps with:")
    >>> for other_station, count in overlap_stats['overlaps'].items():
    ...     pct = overlap_stats['overlap_percentage'][other_station]
    ...     print(f"  - {other_station}: {count} outliers ({pct:.1f}%)")

    Notes
    -----
    - Time window is applied symmetrically: ±time_window_hours
    - The target station is excluded from comparison with itself
    - Empty outlier lists are handled gracefully (return 0 overlaps)
    - Shared timestamps are returned for further analysis
    """
    total_outliers = len(station_outliers_idx)

    if total_outliers == 0:
        # Return empty statistics if no outliers
        return {
            'station': station_name,
            'total_outliers': 0,
            'overlaps': {},
            'overlap_percentage': {},
            'shared_timestamps': {},
            'summary': {
                'total_matches': 0,
                'avg_overlap_pct': 0.0,
                'stations_with_overlap': 0
            }
        }

    overlaps = {}
    overlap_percentages = {}
    shared_timestamps = {}

    # Convert time window to timedelta
    time_delta = pd.Timedelta(hours=time_window_hours)

    # Iterate through all other stations
    for i, (other_station, other_outliers_idx) in enumerate(zip(all_stations, all_outliers_lists)):
        # Skip comparison with itself
        if other_station == station_name:
            continue

        if len(other_outliers_idx) == 0:
            overlaps[other_station] = 0
            overlap_percentages[other_station] = 0.0
            shared_timestamps[other_station] = []
            continue

        # Pre-fetch other station's series for NaN checks
        other_series = (
            all_datasets[i][col_name] if all_datasets is not None else None
        )

        # Find overlapping timestamps within time window
        matches = []
        matched_timestamps = []
        n_comparable = 0  # timestamps where other station has valid data

        for timestamp in station_outliers_idx:
            # Skip if the other station has no valid data at this timestamp
            if other_series is not None:
                if timestamp not in other_series.index or pd.isna(
                    other_series.get(timestamp, np.nan)
                ):
                    continue  # other station has NaN → not comparable
            n_comparable += 1

            # Check if any outlier in other station is within time window
            time_diff = abs(other_outliers_idx - timestamp)
            within_window = time_diff <= time_delta

            if within_window.any():
                matches.append(timestamp)
                # Find the closest matching timestamp in other station
                closest_idx = time_diff.argmin()
                matched_timestamps.append({
                    'station_timestamp': timestamp,
                    'other_timestamp': other_outliers_idx[closest_idx],
                    'time_diff_hours': time_diff[closest_idx].total_seconds() / 3600
                })

        # Store results — normalise by comparable timestamps, not total
        num_matches = len(matches)
        overlaps[other_station] = num_matches
        denom = n_comparable if n_comparable > 0 else total_outliers
        overlap_percentages[other_station] = (num_matches / denom * 100) if denom > 0 else 0.0
        shared_timestamps[other_station] = matched_timestamps

    # Calculate summary statistics
    total_matches = sum(overlaps.values())
    non_zero_overlaps = [pct for pct in overlap_percentages.values() if pct > 0]
    avg_overlap_pct = np.mean(non_zero_overlaps) if non_zero_overlaps else 0.0
    stations_with_overlap = sum(1 for count in overlaps.values() if count > 0)

    return {
        'station': station_name,
        'total_outliers': total_outliers,
        'overlaps': overlaps,
        'overlap_percentage': overlap_percentages,
        'shared_timestamps': shared_timestamps,
        'summary': {
            'total_matches': total_matches,
            'avg_overlap_pct': avg_overlap_pct,
            'stations_with_overlap': stations_with_overlap,
            'max_overlap_station': max(overlaps, key=overlaps.get) if overlaps else None,
            'max_overlap_count': max(overlaps.values()) if overlaps else 0
        }
    }


def compute_overlap_summary(
    all_outlier_lists: list,
    estaciones: list,
    time_window_hours: int = 1,
    k_shared: int = 5,
    all_datasets: list = None,
    col_name: str = "CO media horaria",
) -> tuple:
    """
    Build a per-station overlap summary using ``calculate_outlier_overlap``.

    Parameters
    ----------
    all_outlier_lists : list[pd.Index]
        Outlier indices for each station (same order as *estaciones*).
    estaciones : list[str]
        Station names.
    time_window_hours : int
        Time window for matching (default 1 h).
    k_shared : int
        Threshold for "highly shared" outliers (default 5).  An outlier
        is considered highly shared if it coincides with more than
        *k_shared* other stations simultaneously.
    all_datasets : list[pd.DataFrame], optional
        Full DataFrames for all stations.  Passed through to
        ``calculate_outlier_overlap`` for NaN-aware normalisation.
    col_name : str, optional
        Column name for checking data validity (default: "CO media horaria").

    Returns
    -------
    tuple[pd.DataFrame, dict[str, pd.DatetimeIndex]]
        ``(df_summary, highly_shared)`` where:

        - *df_summary*: one row per station with overlap statistics.
        - *highly_shared*: ``{estacion: DatetimeIndex}`` of outliers that
          overlap with more than *k_shared* stations.
    """
    from collections import Counter

    rows = []
    highly_shared = {}

    for i, estacion in enumerate(estaciones):
        idx = all_outlier_lists[i]
        overlap = calculate_outlier_overlap(
            idx, estacion, all_outlier_lists, estaciones,
            time_window_hours=time_window_hours,
            all_datasets=all_datasets,
            col_name=col_name,
        )
        total = overlap['total_outliers']

        # Per-outlier: count with how many OTHER stations it coincides
        ts_station_count = Counter()
        for other, matches in overlap['shared_timestamps'].items():
            for m in matches:
                ts_station_count[m['station_timestamp']] += 1

        shared_count = len(ts_station_count)  # outliers matching ≥1 station
        shared_pct = (shared_count / total * 100) if total > 0 else 0.0

        # Outliers shared with > k_shared stations
        gt_k_timestamps = [
            ts for ts, cnt in ts_station_count.items() if cnt > k_shared
        ]
        gt_k_count = len(gt_k_timestamps)
        gt_k_pct = (gt_k_count / total * 100) if total > 0 else 0.0

        highly_shared[estacion] = pd.DatetimeIndex(gt_k_timestamps)

        # Bin outliers by number of coinciding stations
        # Isolated outliers (not in ts_station_count) have 0 stations
        isolated = total - shared_count
        n_le5 = isolated + sum(1 for c in ts_station_count.values() if c <= 5)
        n_6_10 = sum(1 for c in ts_station_count.values() if 6 <= c <= 10)
        n_11_14 = sum(1 for c in ts_station_count.values() if 11 <= c <= 14)
        n_ge15 = sum(1 for c in ts_station_count.values() if c >= 15)

        pct = lambda n: round(n / total * 100, 2) if total > 0 else 0.0

        # Pairwise % for the max-overlap station
        max_station = overlap['summary']['max_overlap_station']
        max_station_pct = (
            round(overlap['overlap_percentage'].get(max_station, 0.0), 2)
            if max_station else 0.0
        )

        rows.append({
            'Estacion': estacion,
            'Total_Outliers': total,
            'Shared_Count': shared_count,
            'Shared_Pct': round(shared_pct, 2),
            'Stations_With_Overlap': overlap['summary']['stations_with_overlap'],
            'Max_Overlap_Station': max_station,
            'Max_Overlap_Pct': max_station_pct,
            f'Shared_GT_{k_shared}_Count': gt_k_count,
            f'Shared_GT_{k_shared}_Pct': round(gt_k_pct, 2),
            'Less_5_Pct': pct(n_le5),
            'Between_6_10_Pct': pct(n_6_10),
            'Between_11_14_Pct': pct(n_11_14),
            'Above_15_Pct': pct(n_ge15),
        })

    return pd.DataFrame(rows), highly_shared


def outliers_detection_hampel(
    data: pd.Series,
    station_name: str,
    window_size: int,
    n_sigmas: float = 3.0
) -> dict:
    """
    Detect outliers using the Hampel filter, keeping all filter outputs.

    Unlike ``outliers_detection(method="hampel")``, this function preserves
    the rolling medians and thresholds computed by the Hampel filter, which
    are needed to visualise the adaptive threshold band.

    Parameters
    ----------
    data : pd.Series
        Data series with DatetimeIndex.
    station_name : str
        Name of the station (for labeling the summary).
    window_size : int
        Hampel rolling-window full size.  Internally the library computes
        ``half_window = window_size // 2``, so the actual window spans
        ``2 * (window_size // 2) + 1`` samples centred on each point.
    n_sigmas : float, optional
        Number of sigmas for the outlier threshold (default 3.0).

    Returns
    -------
    dict
        Dictionary with the following keys:

        - ``summary`` (pd.DataFrame): one-row summary with station name,
          sample count, outlier count/percentage, and min/max outlier values.
        - ``outlier_idx`` (pd.DatetimeIndex): timestamps of detected outliers.
        - ``medians`` (pd.Series): rolling median at every data point.
        - ``thresholds`` (pd.Series): half-width of the acceptance band
          at every data point (= *n_sigmas* × 1.4826 × MAD).
        - ``filtered_data`` (pd.Series): data with outliers replaced by
          the rolling median.
    """
    data = data.dropna()
    n_samples = len(data)

    if n_samples == 0:
        empty_summary = pd.DataFrame([{
            "Estación": station_name,
            "N": 0,
            "Total Outliers hampel": 0,
            "Outlier % hampel": np.nan,
            "Min outlier hampel": np.nan,
            "Max outlier hampel": np.nan,
        }])
        return {
            'summary': empty_summary,
            'outlier_idx': pd.DatetimeIndex([]),
            'medians': pd.Series(dtype=float),
            'thresholds': pd.Series(dtype=float),
            'filtered_data': pd.Series(dtype=float),
        }

    result = hampel(data, window_size=window_size, n_sigma=n_sigmas)

    outliers = data.iloc[result.outlier_indices]
    total_outliers = len(outliers)
    outlier_percentage = (total_outliers / n_samples * 100) if n_samples > 0 else np.nan

    summary = pd.DataFrame([{
        "Estación": station_name,
        "N": n_samples,
        "Total Outliers hampel": total_outliers,
        "Outlier % hampel": outlier_percentage,
        "Min outlier hampel": min(outliers) if total_outliers > 0 else np.nan,
        "Max outlier hampel": max(outliers) if total_outliers > 0 else np.nan,
    }])

    # The hampel library returns numpy arrays; wrap them as pd.Series
    # so downstream code can use .loc[] for label-based slicing.
    medians = pd.Series(result.medians, index=data.index)
    thresh = pd.Series(result.thresholds, index=data.index)
    filtered = pd.Series(result.filtered_data, index=data.index)

    return {
        'summary': summary,
        'outlier_idx': outliers.index,
        'medians': medians,
        'thresholds': thresh,
        'filtered_data': filtered,
    }


def classify_outlier_streaks(
    outliers_idx: pd.Index,
    k: int = 3,
    freq_hours: int = 1
) -> dict:
    """
    Classify outliers into standalone (isolated) and streak (consecutive run) categories.

    Two outliers are considered consecutive if their timestamps differ by exactly
    ``freq_hours`` hours. Outliers are grouped into runs of consecutive values, then
    each run is classified by its length:

    - **Standalone**: runs of length 1 (isolated outlier).
    - **Streak**: runs of length ≥ k (persistent anomaly).
    - **Intermediate**: runs of length 2..k-1 (short bursts, reported separately).

    Parameters
    ----------
    outliers_idx : pd.Index
        DatetimeIndex of outlier timestamps (as returned by ``outliers_detection``).
    k : int, optional
        Minimum run length to be considered a streak (default: 3).
        Must be ≥ 2.
    freq_hours : int, optional
        Expected spacing between consecutive data points in hours (default: 1).

    Returns
    -------
    dict
        Dictionary with the following keys:

        - ``total_outliers`` (int): total number of outliers in the input.
        - ``standalone_count`` (int): number of isolated outliers (run length == 1).
        - ``standalone_pct`` (float): percentage of standalone outliers over total.
        - ``streak_outlier_count`` (int): number of individual outliers belonging
          to streaks of length ≥ k.
        - ``streak_pct`` (float): percentage of streak outliers over total.
        - ``streak_run_count`` (int): number of distinct streak runs (length ≥ k).
        - ``intermediate_count`` (int): outliers in runs of length 2..k-1.
        - ``intermediate_pct`` (float): percentage of intermediate outliers.
        - ``mean_streak_length`` (float): average length of streak runs (0 if none).
        - ``max_streak_length`` (int): length of the longest streak (0 if none).
        - ``runs`` (list[dict]): detail of every run, each with keys
          ``length``, ``start``, ``end``, ``category``
          (``'standalone'``, ``'streak'``, or ``'intermediate'``).

    Examples
    --------
    >>> outliers_info, outliers_idx = outliers_detection(
    ...     df["CO media horaria"], "Station1", method="iqr"
    ... )
    >>> result = classify_outlier_streaks(outliers_idx, k=3)
    >>> print(f"Standalone: {result['standalone_count']} ({result['standalone_pct']:.1f}%)")
    >>> print(f"Streaks ≥3: {result['streak_outlier_count']} ({result['streak_pct']:.1f}%)")
    >>> # Inspect individual runs
    >>> for run in result['runs']:
    ...     print(f"  {run['category']:13s}  len={run['length']}  "
    ...           f"{run['start']} → {run['end']}")
    """
    if k < 2:
        raise ValueError(f"k must be >= 2, got {k}")

    total = len(outliers_idx)

    if total == 0:
        return {
            'total_outliers': 0,
            'standalone_count': 0,
            'standalone_pct': 0.0,
            'streak_outlier_count': 0,
            'streak_pct': 0.0,
            'streak_run_count': 0,
            'intermediate_count': 0,
            'intermediate_pct': 0.0,
            'mean_streak_length': 0.0,
            'max_streak_length': 0,
            'runs': []
        }

    sorted_idx = outliers_idx.sort_values()
    freq = pd.Timedelta(hours=freq_hours)

    # --- Build runs of consecutive outliers ---
    runs_raw = []          # list of lists of timestamps
    current_run = [sorted_idx[0]]

    for i in range(1, len(sorted_idx)):
        if sorted_idx[i] - sorted_idx[i - 1] == freq:
            current_run.append(sorted_idx[i])
        else:
            runs_raw.append(current_run)
            current_run = [sorted_idx[i]]
    runs_raw.append(current_run)  # last run

    # --- Classify each run ---
    standalone_count = 0
    streak_outlier_count = 0
    streak_run_count = 0
    intermediate_count = 0
    streak_lengths = []
    runs_detail = []

    for run in runs_raw:
        length = len(run)

        if length == 1:
            category = 'standalone'
            standalone_count += 1
        elif length >= k:
            category = 'streak'
            streak_outlier_count += length
            streak_run_count += 1
            streak_lengths.append(length)
        else:
            category = 'intermediate'
            intermediate_count += length

        runs_detail.append({
            'length': length,
            'start': run[0],
            'end': run[-1],
            'category': category
        })

    # --- Percentages ---
    standalone_pct = (standalone_count / total * 100) if total > 0 else 0.0
    streak_pct = (streak_outlier_count / total * 100) if total > 0 else 0.0
    intermediate_pct = (intermediate_count / total * 100) if total > 0 else 0.0

    # --- Streak summary ---
    mean_streak_length = float(np.mean(streak_lengths)) if streak_lengths else 0.0
    max_streak_length = int(np.max(streak_lengths)) if streak_lengths else 0

    return {
        'total_outliers': total,
        'standalone_count': standalone_count,
        'standalone_pct': standalone_pct,
        'streak_outlier_count': streak_outlier_count,
        'streak_pct': streak_pct,
        'streak_run_count': streak_run_count,
        'intermediate_count': intermediate_count,
        'intermediate_pct': intermediate_pct,
        'mean_streak_length': mean_streak_length,
        'max_streak_length': max_streak_length,
        'runs': runs_detail
    }


# ============================================================
# ML-based outlier detection
# ============================================================

def build_ml_features(data, col_name="CO media horaria", n_lags=4):
    """
    Build a feature matrix for ML-based outlier detection.

    Applies the same feature engineering used by the IsolationForest and LOF
    detectors: day-of-week scaling, StandardScaler on the target column,
    cyclic hour encoding, one-hot time-slot classification, and temporal lags.

    Parameters
    ----------
    data : pd.DataFrame
        DataFrame with DatetimeIndex containing at least *col_name*.
    col_name : str
        Column to scale and lag (default ``"CO media horaria"``).
    n_lags : int
        Number of temporal lags to add (default 4).

    Returns
    -------
    pd.DataFrame
        Feature matrix with NaN rows (from lags) removed.
        Retains the original DatetimeIndex.
    """
    from sklearn.preprocessing import StandardScaler, MinMaxScaler

    df = data.copy()

    # Day of week → MinMaxScaler [0, 1]
    df["day_week"] = df.index.day_of_week
    df[["day_week"]] = MinMaxScaler().fit_transform(df[["day_week"]])

    # StandardScaler on target column
    df[[col_name]] = StandardScaler().fit_transform(df[[col_name]])

    # Cyclic hour encoding (sin / cos)
    hour = df.index.hour
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)

    # Hour class one-hot (reuses module-level _classify_hour)
    df["hour_class"] = [_classify_hour(h) for h in hour]
    dummies = pd.get_dummies(df["hour_class"], prefix="hc", dtype=float)
    df = pd.concat([df.drop(columns=["hour_class"]), dummies], axis=1)

    # Temporal lags on the (scaled) target column
    for lag in range(1, n_lags + 1):
        df[f"lag_{lag}"] = df[col_name].shift(lag)

    return df.dropna(axis=0)


def _find_knee_point(scores: np.ndarray) -> float:
    """
    Find the knee/elbow point in sorted anomaly scores.

    Uses the maximum-distance method: sorts the scores, normalises both
    axes to [0, 1], draws the line from the first to the last point, and
    returns the score at the point of maximum perpendicular distance from
    that line.  Points with scores **below** the returned threshold are
    considered outliers.

    Parameters
    ----------
    scores : np.ndarray
        1-D array of anomaly scores (lower = more anomalous).

    Returns
    -------
    float
        Score value at the knee point.
    """
    sorted_scores = np.sort(scores)
    n = len(sorted_scores)
    if n < 3:
        return float(sorted_scores[0])

    # Normalise both axes to [0, 1]
    x = np.linspace(0.0, 1.0, n)
    y_min, y_max = sorted_scores[0], sorted_scores[-1]
    if y_max == y_min:
        return float(sorted_scores[0])
    y = (sorted_scores - y_min) / (y_max - y_min)

    # The sorted-scores curve rises steeply near the outlier/normal
    # boundary, so it bulges *above* the diagonal.  The knee is the
    # point of maximum distance above the line from (0,0) to (1,1).
    distances = (y - x) / np.sqrt(2.0)
    knee_idx = int(np.argmax(distances))

    return float(sorted_scores[knee_idx])


def outliers_detection_iforest(
    data,
    station_name,
    col_name="CO media horaria",
    n_estimators=200,
    max_samples=1024,
    contamination=0.02,
    random_state=1,
    n_lags=4,
    features=None,
    use_knee_point=False,
) -> Tuple[pd.DataFrame, pd.Index]:
    """
    Detect outliers using Isolation Forest on engineered features.

    Parameters
    ----------
    data : pd.DataFrame
        Original DataFrame (used for summary statistics on unscaled values).
    station_name : str
        Station name for labeling.
    col_name : str
        Target column name.
    n_estimators, max_samples, contamination, random_state
        ``IsolationForest`` hyperparameters.
    n_lags : int
        Lags for feature engineering (ignored when *features* is provided).
    features : pd.DataFrame, optional
        Pre-built feature matrix from ``build_ml_features()``.
    use_knee_point : bool
        If True, ignore *contamination* and determine the outlier threshold
        automatically from the knee/elbow of the sorted anomaly scores.
        This adapts the number of outliers to the natural structure of the
        data rather than forcing a fixed proportion.

    Returns
    -------
    Tuple[pd.DataFrame, pd.Index]
        Summary DataFrame and DatetimeIndex of detected outliers.
    """
    from sklearn.ensemble import IsolationForest

    if features is None:
        features = build_ml_features(data, col_name=col_name, n_lags=n_lags)

    n_total = len(features)

    if use_knee_point:
        model = IsolationForest(
            n_estimators=n_estimators,
            max_samples=min(max_samples, n_total),
            contamination="auto",
            random_state=random_state,
        )
        model.fit(features)
        scores = model.decision_function(features)
        threshold = _find_knee_point(scores)
        outlier_idx = features.index[scores < threshold]
    else:
        model = IsolationForest(
            n_estimators=n_estimators,
            max_samples=min(max_samples, n_total),
            contamination=contamination,
            random_state=random_state,
        )
        pred = model.fit_predict(features)
        outlier_idx = features.index[pred == -1]

    # Stats on original (unscaled) values
    co_orig = data[col_name]
    co_out = co_orig.loc[co_orig.index.intersection(outlier_idx)]

    summary = pd.DataFrame([{
        "Estación": station_name,
        "N": n_total,
        "Total Outliers iforest": len(outlier_idx),
        "Outlier % iforest": round(100 * len(outlier_idx) / n_total, 2) if n_total > 0 else 0.0,
        "Min outlier iforest": round(co_out.min(), 2) if len(co_out) > 0 else np.nan,
        "Max outlier iforest": round(co_out.max(), 2) if len(co_out) > 0 else np.nan,
    }])

    return summary, outlier_idx


def outliers_detection_lof(
    data,
    station_name,
    col_name="CO media horaria",
    n_neighbors=50,
    contamination="auto",
    n_lags=4,
    features=None,
    use_knee_point=False,
) -> Tuple[pd.DataFrame, pd.Index]:
    """
    Detect outliers using Local Outlier Factor (LOF).

    Parameters
    ----------
    data : pd.DataFrame
        Original DataFrame (used for summary statistics on unscaled values).
    station_name : str
        Station name for labeling.
    col_name : str
        Target column name.
    n_neighbors : int
        LOF neighborhood size.  Larger values give more stable results
        but may miss very localised anomalies.
    contamination : float or ``"auto"``
        Expected proportion of outliers, or ``"auto"`` to let sklearn
        use an internal offset (``-1.5``) as decision boundary.
    n_lags : int
        Lags for feature engineering (ignored when *features* is provided).
    features : pd.DataFrame, optional
        Pre-built feature matrix from ``build_ml_features()``.
    use_knee_point : bool
        If True, ignore *contamination* and determine the outlier threshold
        from the knee/elbow of the sorted LOF scores.

    Returns
    -------
    Tuple[pd.DataFrame, pd.Index]
        Summary DataFrame and DatetimeIndex of detected outliers.
    """
    from sklearn.neighbors import LocalOutlierFactor

    if features is None:
        features = build_ml_features(data, col_name=col_name, n_lags=n_lags)

    n_total = len(features)

    if use_knee_point:
        model = LocalOutlierFactor(
            n_neighbors=min(n_neighbors, n_total - 1),
            contamination="auto",
            novelty=False,
            n_jobs=-1,
        )
        model.fit_predict(features)  # needed to populate negative_outlier_factor_
        scores = model.negative_outlier_factor_  # more negative = more anomalous
        threshold = _find_knee_point(scores)
        outlier_idx = features.index[scores < threshold]
    else:
        model = LocalOutlierFactor(
            n_neighbors=min(n_neighbors, n_total - 1),
            contamination=contamination,
            novelty=False,
            n_jobs=-1,
        )
        pred = model.fit_predict(features)
        outlier_idx = features.index[pred == -1]

    co_orig = data[col_name]
    co_out = co_orig.loc[co_orig.index.intersection(outlier_idx)]

    summary = pd.DataFrame([{
        "Estación": station_name,
        "N": n_total,
        "Total Outliers lof": len(outlier_idx),
        "Outlier % lof": round(100 * len(outlier_idx) / n_total, 2) if n_total > 0 else 0.0,
        "Min outlier lof": round(co_out.min(), 2) if len(co_out) > 0 else np.nan,
        "Max outlier lof": round(co_out.max(), 2) if len(co_out) > 0 else np.nan,
    }])

    return summary, outlier_idx


def outliers_detection_prophet_ci(
    data,
    station_name,
    col_name="CO media horaria",
    coverage=0.95,
    seasonality_mode="additive",
) -> Tuple[pd.DataFrame, pd.Index]:
    """
    Detect outliers that fall outside a Prophet confidence interval.

    Fits a Prophet model and flags data points outside the prediction
    interval at the given *coverage* level.

    Parameters
    ----------
    data : pd.DataFrame
        DataFrame with DatetimeIndex containing *col_name*.
    station_name : str
        Station name for labeling.
    col_name : str
        Target column.
    coverage : float
        Prediction interval coverage (default 0.95).
    seasonality_mode : str
        Prophet seasonality mode (default ``"additive"``).

    Returns
    -------
    Tuple[pd.DataFrame, pd.Index]
        Summary DataFrame and DatetimeIndex of detected outliers.
    """
    result = outliers_detection_prophet_combined(
        data, station_name, col_name=col_name, coverage=coverage,
        seasonality_mode=seasonality_mode,
    )
    return result["ci"]


def outliers_detection_prophet_iforest(
    data,
    station_name,
    col_name="CO media horaria",
    residual_contamination=0.03,
    residual_random_state=1,
    seasonality_mode="additive",
    use_knee_point=False,
) -> Tuple[pd.DataFrame, pd.Index]:
    """
    Detect outliers by applying IsolationForest on Prophet residuals.

    Fits a Prophet model, computes residuals ``y - y_hat``, then runs
    IsolationForest on the 1-D residual vector.

    Parameters
    ----------
    data : pd.DataFrame
        DataFrame with DatetimeIndex containing *col_name*.
    station_name : str
        Station name for labeling.
    col_name : str
        Target column.
    residual_contamination : float
        ``contamination`` parameter for the residual IsolationForest (default 0.03).
    residual_random_state : int
        Random seed for IsolationForest (default 1).
    seasonality_mode : str
        Prophet seasonality mode (default ``"additive"``).
    use_knee_point : bool
        If True, use knee-point detection instead of fixed contamination
        for the residual IsolationForest.

    Returns
    -------
    Tuple[pd.DataFrame, pd.Index]
        Summary DataFrame and DatetimeIndex of detected outliers.
    """
    result = outliers_detection_prophet_combined(
        data, station_name, col_name=col_name,
        residual_contamination=residual_contamination,
        residual_random_state=residual_random_state,
        seasonality_mode=seasonality_mode,
        use_knee_point=use_knee_point,
    )
    return result["iforest"]


def outliers_detection_prophet_combined(
    data,
    station_name,
    col_name="CO media horaria",
    coverage=0.95,
    residual_contamination=0.03,
    residual_random_state=1,
    seasonality_mode="additive",
    use_knee_point=False,
) -> dict:
    """
    Detect outliers using Prophet (CI + IsolationForest on residuals).

    Fits the Prophet model **once** and returns both detection results,
    avoiding the cost of a second model fit (~5-20 s per station).

    Parameters
    ----------
    data : pd.DataFrame
        DataFrame with DatetimeIndex containing *col_name*.
    station_name : str
        Station name for labeling.
    col_name : str
        Target column.
    coverage : float
        Prediction interval coverage for CI method (default 0.95).
    residual_contamination : float
        ``contamination`` for IsolationForest on residuals (default 0.03).
    residual_random_state : int
        Random seed for IsolationForest (default 1).
    seasonality_mode : str
        Prophet seasonality mode: ``"additive"`` (default) or
        ``"multiplicative"``.  Additive is more appropriate when the
        seasonal amplitude does not scale with the signal level.
    use_knee_point : bool
        If True, ignore *residual_contamination* for the residual
        IsolationForest and use knee-point detection on anomaly scores.

    Returns
    -------
    dict
        ``{"ci": (summary_df, outlier_idx), "iforest": (summary_df, outlier_idx)}``
    """
    import logging
    logging.getLogger("cmdstanpy").setLevel(logging.WARNING)

    try:
        from sktime.forecasting.fbprophet import Prophet
    except ImportError:
        from sktime.forecasting.prophet import Prophet
    from sktime.forecasting.base import ForecastingHorizon
    from sklearn.ensemble import IsolationForest

    y = data[col_name].copy().astype(float).dropna()
    n_total = len(y)

    fh = ForecastingHorizon(y.index, is_relative=False)

    model = Prophet(
        yearly_seasonality=False,
        weekly_seasonality=True,
        daily_seasonality=True,
        seasonality_mode=seasonality_mode,
    )
    model.fit(y)

    y_pred = model.predict(fh=fh)
    y_interval = model.predict_interval(fh=fh, coverage=coverage)

    if isinstance(y_interval.columns, pd.MultiIndex):
        y_interval.columns = ["yhat_lower", "yhat_upper"]

    # --- Confidence-interval outliers ---
    ci_mask = (y < y_interval["yhat_lower"]) | (y > y_interval["yhat_upper"])
    ci_idx = y.index[ci_mask]
    co_ci = y.loc[ci_idx]

    ci_summary = pd.DataFrame([{
        "Estación": station_name,
        "N": n_total,
        "Total Outliers prophet_ci": len(ci_idx),
        "Outlier % prophet_ci": round(100 * len(ci_idx) / n_total, 2) if n_total > 0 else 0.0,
        "Min outlier prophet_ci": round(co_ci.min(), 2) if len(co_ci) > 0 else np.nan,
        "Max outlier prophet_ci": round(co_ci.max(), 2) if len(co_ci) > 0 else np.nan,
    }])

    # --- IsolationForest on residuals ---
    residuals = y - y_pred.values.flatten()
    resid_array = residuals.values.reshape(-1, 1)

    if use_knee_point:
        iso = IsolationForest(
            contamination="auto",
            random_state=residual_random_state,
        )
        iso.fit(resid_array)
        resid_scores = iso.decision_function(resid_array)
        resid_threshold = _find_knee_point(resid_scores)
        resid_idx = y.index[resid_scores < resid_threshold]
    else:
        iso = IsolationForest(
            contamination=residual_contamination,
            random_state=residual_random_state,
        )
        pred_resid = iso.fit_predict(resid_array)
        resid_idx = y.index[pred_resid == -1]

        # Fallback: if IsolationForest yields 0 outliers (1-D instability),
        # use percentile-based threshold on anomaly scores.
        if len(resid_idx) == 0 and n_total > 0:
            resid_scores = iso.decision_function(resid_array)
            pct_threshold = np.percentile(
                resid_scores, residual_contamination * 100
            )
            resid_idx = y.index[resid_scores <= pct_threshold]

    co_resid = y.loc[resid_idx]

    resid_summary = pd.DataFrame([{
        "Estación": station_name,
        "N": n_total,
        "Total Outliers prophet_iforest": len(resid_idx),
        "Outlier % prophet_iforest": round(100 * len(resid_idx) / n_total, 2) if n_total > 0 else 0.0,
        "Min outlier prophet_iforest": round(co_resid.min(), 2) if len(co_resid) > 0 else np.nan,
        "Max outlier prophet_iforest": round(co_resid.max(), 2) if len(co_resid) > 0 else np.nan,
    }])

    return {
        "ci": (ci_summary, ci_idx),
        "iforest": (resid_summary, resid_idx),
    }


# ============================================================
# Cross-method comparison and visualisation
# ============================================================


def compare_methods_by_station(
    methods: dict,
    datasets: list,
    estaciones: list,
    col_name: str = "CO media horaria",
) -> pd.DataFrame:
    """
    Build a per-station comparison table for the given outlier methods.

    Parameters
    ----------
    methods : dict
        ``{method_name: [outlier_idx_station_0, …, outlier_idx_station_N]}``.
    datasets : list of pd.DataFrame
        One processed DataFrame per station (with DatetimeIndex).
    estaciones : list of str
        Station names (same order as *datasets*).
    col_name : str
        Column from which outlier values are read.

    Returns
    -------
    pd.DataFrame
        One row per station.  Columns: ``Estacion``, then for each method
        ``<method>_%``, ``<method>_Max``, ``<method>_Min``.
    """
    rows = []
    for i, (df, est) in enumerate(zip(datasets, estaciones)):
        n = len(df)
        co = df[col_name]
        row = {"Estacion": est}
        for method_name, idx_list in methods.items():
            idx = idx_list[i]
            n_out = len(idx)
            co_out = co.loc[co.index.intersection(idx)]
            row[f"{method_name}_%"] = (
                round(100 * n_out / n, 2) if n > 0 else 0.0
            )
            row[f"{method_name}_Max"] = (
                round(co_out.max(), 2) if len(co_out) > 0 else np.nan
            )
            row[f"{method_name}_Min"] = (
                round(co_out.min(), 2) if len(co_out) > 0 else np.nan
            )
        rows.append(row)

    result = pd.DataFrame(rows)

    # Reorder: Estacion, all %, all Max, all Min
    method_names = list(methods.keys())
    col_order = ["Estacion"]
    col_order += [f"{m}_%" for m in method_names]
    col_order += [f"{m}_Max" for m in method_names]
    col_order += [f"{m}_Min" for m in method_names]
    return result[[c for c in col_order if c in result.columns]]


def plot_methods_by_station(
    summary: pd.DataFrame,
    methods_order: list = None,
) -> None:
    """
    Bar charts comparing outlier methods across stations.

    Produces two figures:

    1. **% of outliers** per method and station.
    2. **Max outlier value** per method and station.

    Parameters
    ----------
    summary : pd.DataFrame
        Output of :func:`compare_methods_by_station`.
    methods_order : list of str, optional
        Method names in the desired legend order.  If *None*, auto-detected
        from the ``*_%`` columns in *summary*.
    """
    import matplotlib.pyplot as plt

    stations = summary["Estacion"].values
    x = np.arange(len(stations))

    if methods_order is None:
        methods_order = [
            c.replace("_%", "")
            for c in summary.columns
            if c.endswith("_%")
        ]

    width = min(0.8 / max(len(methods_order), 1), 0.15)

    # --- Figure 1: % outliers ---
    fig, ax = plt.subplots(figsize=(14, 6))
    for i, method in enumerate(methods_order):
        col = f"{method}_%"
        if col not in summary.columns:
            continue
        offset = (i - (len(methods_order) - 1) / 2) * width
        ax.bar(x + offset, summary[col].values, width, label=method)
    ax.set_xticks(x)
    ax.set_xticklabels(stations, rotation=45, ha="right")
    ax.set_ylabel("% Outliers", fontsize=12)
    ax.set_title(
        "Porcentaje de outliers por método y estación",
        fontsize=14, fontweight="bold",
    )
    ax.legend(loc="best")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    plt.show()

    # --- Figure 2: Max outlier value ---
    fig, ax = plt.subplots(figsize=(14, 6))
    for i, method in enumerate(methods_order):
        col = f"{method}_Max"
        if col not in summary.columns:
            continue
        offset = (i - (len(methods_order) - 1) / 2) * width
        ax.bar(x + offset, summary[col].values, width, label=method)
    ax.set_xticks(x)
    ax.set_xticklabels(stations, rotation=45, ha="right")
    ax.set_ylabel("Max Outlier Value", fontsize=12)
    ax.set_title(
        "Máximo outlier por método y estación",
        fontsize=14, fontweight="bold",
    )
    ax.legend(loc="best")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    plt.show()


def compare_methods_detailed(
    methods: dict,
    datasets: list,
    estaciones: list,
    col_name: str = "CO media horaria",
) -> tuple:
    """
    Comprehensive method comparison: pivot tables and time-slot analysis.

    Parameters
    ----------
    methods : dict
        ``{method_name: [outlier_idx_per_station]}``.
    datasets : list of pd.DataFrame
        Processed station DataFrames.
    estaciones : list of str
        Station names.
    col_name : str
        Target column.

    Returns
    -------
    tuple of (pivot_pct, pivot_abs, df_slot)
        *pivot_pct* — ``Outlier %`` pivot (rows=station, cols=method).
        *pivot_abs* — absolute outlier count pivot.
        *df_slot*   — outlier rate by time slot (rows=method, cols=slot).
    """
    rows = []
    method_order = list(methods.keys())

    for method_name, idx_list in methods.items():
        for idx, df, est in zip(idx_list, datasets, estaciones):
            n = len(df)
            n_out = len(idx)
            rows.append({
                "Estación": est,
                "Método": method_name,
                "Total Outliers": n_out,
                "Outlier %": round(100 * n_out / n, 2) if n > 0 else 0.0,
            })

    df_all = pd.DataFrame(rows)

    pivot_pct = df_all.pivot_table(
        index="Estación", columns="Método", values="Outlier %",
    )
    pivot_pct = pivot_pct[[m for m in method_order if m in pivot_pct.columns]]

    pivot_abs = df_all.pivot_table(
        index="Estación", columns="Método", values="Total Outliers",
    )
    pivot_abs = pivot_abs[[m for m in method_order if m in pivot_abs.columns]]

    # Time-slot analysis
    franjas = ["Noche", "Pico_Mañana", "Pico_Tarde", "Resto"]
    slot_rows = []
    for method_name, idx_list in methods.items():
        slot_accum = {f: [] for f in franjas}
        for idx, df in zip(idx_list, datasets):
            rates = calculate_slot_outlier_rate(idx, df[col_name])
            for f in franjas:
                slot_accum[f].append(rates.get(f, 0.0))
        row = {"Método": method_name}
        for f in franjas:
            row[f] = round(
                sum(slot_accum[f]) / len(slot_accum[f]), 2
            )
        slot_rows.append(row)

    df_slot = pd.DataFrame(slot_rows).set_index("Método")
    df_slot = df_slot.loc[
        [m for m in method_order if m in df_slot.index]
    ]

    return pivot_pct, pivot_abs, df_slot


def compare_methods_weekly(
    methods: dict,
    datasets: list,
) -> pd.DataFrame:
    """
    Weekly breakdown: % outliers per ISO week per method.

    Parameters
    ----------
    methods : dict
        ``{method_name: [outlier_idx_per_station]}``.
    datasets : list of pd.DataFrame
        Processed station DataFrames.

    Returns
    -------
    pd.DataFrame
        Rows = ISO weeks (``"YYYY-Www"``), columns = method names,
        values = % outliers aggregated across all stations.
    """
    # Discover global week range
    all_week_year = set()
    for df_est in datasets:
        iso = df_est.index.isocalendar()
        for y, w in zip(iso.year, iso.week):
            all_week_year.add((y, w))
    all_week_year = sorted(all_week_year)
    week_labels = [f"{y}-W{w:02d}" for y, w in all_week_year]

    # Total data points per (year, week) across all stations
    data_counts: dict = {}
    for df_est in datasets:
        iso = df_est.index.isocalendar()
        for y, w in zip(iso.year, iso.week):
            key = (y, w)
            data_counts[key] = data_counts.get(key, 0) + 1

    # Outlier counts per week per method
    weekly_pct: dict = {}
    for method_name, idx_list in methods.items():
        out_counts: dict = {}
        for idx in idx_list:
            if len(idx) == 0:
                continue
            iso = idx.isocalendar()
            for y, w in zip(iso.year, iso.week):
                key = (y, w)
                out_counts[key] = out_counts.get(key, 0) + 1
        pcts = []
        for yw in all_week_year:
            total = data_counts.get(yw, 0)
            n_out = out_counts.get(yw, 0)
            pcts.append(
                round(100 * n_out / total, 2) if total > 0 else 0.0
            )
        weekly_pct[method_name] = pcts

    df_weekly = pd.DataFrame(weekly_pct, index=week_labels)
    df_weekly.index.name = "Semana"
    return df_weekly


def plot_worst_week(
    methods: dict,
    df_weekly: pd.DataFrame,
    datasets: list,
    estaciones: list,
    col_name: str = "CO media horaria",
) -> None:
    """
    Visualise the week with the highest aggregate outlier rate.

    Produces a grid of subplots (one per method) showing the raw time
    series for every station during the worst week, with outliers
    highlighted in red.

    Parameters
    ----------
    methods : dict
        ``{method_name: [outlier_idx_per_station]}``.
    df_weekly : pd.DataFrame
        Output of :func:`compare_methods_weekly`.
    datasets : list of pd.DataFrame
        Processed station DataFrames.
    estaciones : list of str
        Station names.
    col_name : str
        Target column.
    """
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    total_per_week = df_weekly.sum(axis=1)
    worst_week_label = total_per_week.idxmax()
    print(f"Semana con mayor % de outliers agregado: {worst_week_label}")
    print(
        f"  Suma de % outliers (todos los métodos): "
        f"{total_per_week.loc[worst_week_label]:.2f}"
    )
    print("  Desglose por método:")
    for col in df_weekly.columns:
        val = df_weekly.loc[worst_week_label, col]
        if val > 0:
            print(f"    {col}: {val:.2f}%")
    print()

    y_w = worst_week_label.split("-W")
    worst_year, worst_week = int(y_w[0]), int(y_w[1])

    n_methods = len(methods)
    n_cols = 3
    n_rows = int(np.ceil(n_methods / n_cols))

    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(7 * n_cols, 4 * n_rows),
    )
    axes = np.array(axes).flatten()

    for ax_i, (method_name, idx_list) in enumerate(methods.items()):
        ax = axes[ax_i]
        has_data = False

        for est_i, (idx, df_est) in enumerate(
            zip(idx_list, datasets)
        ):
            co = df_est[col_name].dropna()
            iso = co.index.isocalendar()
            mask_week = (iso.year == worst_year) & (
                iso.week == worst_week
            )
            co_week = co[mask_week.values]
            if len(co_week) == 0:
                continue
            has_data = True

            if len(idx) > 0:
                out_iso = idx.isocalendar()
                out_mask = (out_iso.year == worst_year) & (
                    out_iso.week == worst_week
                )
                out_in_week = idx[out_mask.values]
            else:
                out_in_week = pd.Index([])

            ax.plot(
                co_week.index, co_week.values,
                linewidth=0.6, alpha=0.5,
                label=estaciones[est_i] if est_i < len(estaciones) else None,
            )

            co_out = co_week.loc[co_week.index.isin(out_in_week)]
            if len(co_out) > 0:
                ax.scatter(
                    co_out.index, co_out.values,
                    color="red", s=18, zorder=5, alpha=0.8,
                    label="Outlier" if est_i == 0 else None,
                )

        if not has_data:
            ax.set_title(f"{method_name} (sin datos)", fontsize=10)
            continue

        ax.set_title(f"{method_name}", fontsize=11, fontweight="bold")
        ax.xaxis.set_major_locator(mdates.DayLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %d"))
        ax.tick_params(axis="x", rotation=45, labelsize=8)
        ax.set_ylabel("CO (ug/m3)", fontsize=9)
        ax.grid(alpha=0.3)
        if ax_i == 0:
            ax.legend(fontsize=7, loc="upper right")

    for j in range(n_methods, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle(
        f"Semana {worst_week_label}: datos y outliers por método",
        fontsize=14, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    plt.show()


# ============================================================
# Parametrised analysis functions
# ============================================================


def compare_streak_composition(
    methods: dict,
    estaciones: list,
    k: int = 3,
) -> tuple:
    """
    Streak composition (standalone / intermediate / streak) for every method.

    Parameters
    ----------
    methods : dict
        ``{method_name: [outlier_idx_station_0, …]}``.
    estaciones : list[str]
        Station names.
    k : int
        Minimum run length to be considered a streak (default 3).

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        ``(df_agg, df_detail)`` where:

        - *df_agg*: one row per method with aggregate streak statistics.
        - *df_detail*: one row per (station, method) with per-station detail.
    """
    agg_rows = []
    detail_rows = []

    for label, idx_list in methods.items():
        agg = dict(standalone=0, streak=0, intermediate=0, total=0,
                   streak_runs=0, max_streak=0)

        for estacion, idx in zip(estaciones, idx_list):
            r = classify_outlier_streaks(idx, k=k)
            agg['standalone']   += r['standalone_count']
            agg['streak']       += r['streak_outlier_count']
            agg['intermediate'] += r['intermediate_count']
            agg['total']        += r['total_outliers']
            agg['streak_runs']  += r['streak_run_count']
            agg['max_streak']    = max(agg['max_streak'], r['max_streak_length'])

            detail_rows.append({
                'Estacion': estacion,
                'Metodo': label,
                'Total': r['total_outliers'],
                'Standalone %': round(r['standalone_pct'], 1),
                f'Racha >= {k} %': round(r['streak_pct'], 1),
                'Intermedio %': round(r['intermediate_pct'], 1),
                'Racha max': r['max_streak_length'],
            })

        t = agg['total']
        pct = lambda n, t=t: round(n / t * 100, 1) if t else 0.0
        agg_rows.append({
            'Metodo': label,
            'Total outliers': t,
            'Standalone': agg['standalone'],
            'Standalone %': pct(agg['standalone']),
            f'Racha >= {k}': agg['streak'],
            f'Racha >= {k} %': pct(agg['streak']),
            'N rachas': agg['streak_runs'],
            'Intermedio': agg['intermediate'],
            'Intermedio %': pct(agg['intermediate']),
            'Racha mas larga (h)': agg['max_streak'],
        })

    df_agg = pd.DataFrame(agg_rows)
    df_detail = pd.DataFrame(detail_rows)
    return df_agg, df_detail


def plot_streak_composition(
    df_streaks: pd.DataFrame,
    df_detail: pd.DataFrame,
    k: int = 3,
) -> None:
    """
    Visualise streak composition: stacked bar (aggregate) + grouped bar (per station).

    Parameters
    ----------
    df_streaks : pd.DataFrame
        Aggregate table from :func:`compare_streak_composition`.
    df_detail : pd.DataFrame
        Per-station detail table from :func:`compare_streak_composition`.
    k : int
        Streak threshold (for axis labels).
    """
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # --- Left: stacked bars (aggregate) ---
    method_labels = df_streaks['Metodo'].values
    standalone = df_streaks['Standalone %'].values
    streak = df_streaks[f'Racha >= {k} %'].values
    interm = df_streaks['Intermedio %'].values

    x = np.arange(len(method_labels))
    w = min(0.5, 0.8 / max(len(method_labels) / 3, 1))

    axes[0].bar(x, standalone, w, label='Standalone', color='#66BB6A')
    axes[0].bar(x, interm, w, bottom=standalone,
                label=f'Intermedio (2..{k-1}h)', color='#FFA726')
    axes[0].bar(x, streak, w, bottom=standalone + interm,
                label=f'Racha >= {k}h', color='#EF5350')

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(method_labels, rotation=45, ha='right')
    axes[0].set_ylabel('% del total de outliers')
    axes[0].set_title('Composicion de outliers por metodo', fontweight='bold')
    axes[0].legend(loc='upper right')
    axes[0].set_ylim(0, 108)
    axes[0].grid(axis='y', alpha=0.3)

    for xi, (s, im, st) in enumerate(zip(standalone, interm, streak)):
        if s > 4:
            axes[0].text(xi, s / 2, f'{s:.1f}%',
                         ha='center', va='center', fontsize=9, fontweight='bold')
        if im > 4:
            axes[0].text(xi, s + im / 2, f'{im:.1f}%',
                         ha='center', va='center', fontsize=9, fontweight='bold')
        if st > 4:
            axes[0].text(xi, s + im + st / 2, f'{st:.1f}%',
                         ha='center', va='center', fontsize=9, fontweight='bold')

    # --- Right: grouped bars by station (% racha >= k) ---
    stations = df_detail['Estacion'].unique()
    x2 = np.arange(len(stations))
    method_names = df_detail['Metodo'].unique()
    n_methods = len(method_names)
    bar_w = min(0.25, 0.8 / max(n_methods, 1))

    colors = ['#42A5F5', '#AB47BC', '#FF7043', '#43FF4C', '#2A31F3',
              '#FFD54F', '#4DB6AC', '#7E57C2']
    for i, method in enumerate(method_names):
        mask = df_detail['Metodo'] == method
        vals = df_detail.loc[mask, f'Racha >= {k} %'].values
        offset = (i - (n_methods - 1) / 2) * bar_w
        axes[1].bar(x2 + offset, vals, bar_w, label=method,
                    color=colors[i % len(colors)])

    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(stations, rotation=45, ha='right')
    axes[1].set_ylabel(f'% outliers en racha >= {k}')
    axes[1].set_title(f'Porcentaje de rachas >= {k} por estacion', fontweight='bold')
    axes[1].legend(fontsize=7, loc='best')
    axes[1].grid(axis='y', alpha=0.3)

    fig.tight_layout()
    plt.show()


def find_longest_streaks(
    methods: dict,
    estaciones: list,
    datasets: list,
    k: int = 3,
    col_name: str = "CO media horaria",
) -> pd.DataFrame:
    """
    Find the longest outlier streak for each detection method.

    Parameters
    ----------
    methods : dict
        ``{method_name: [outlier_idx_station_0, …]}``.
    estaciones : list[str]
        Station names.
    datasets : list[pd.DataFrame]
        Per-station DataFrames.
    k : int
        Minimum run length for a streak (default 3).
    col_name : str
        Column containing the measurement values.

    Returns
    -------
    pd.DataFrame
        One row per longest streak found, with columns: Metodo, Estacion,
        Longitud (h), Inicio, Fin, Dia semana, Min valor, Max valor,
        Franja dominante.
    """
    _WEEKDAY_ES = {
        'Monday': 'Lunes', 'Tuesday': 'Martes', 'Wednesday': 'Miercoles',
        'Thursday': 'Jueves', 'Friday': 'Viernes',
        'Saturday': 'Sabado', 'Sunday': 'Domingo',
    }

    def _classify_franja(timestamps):
        hours = [t.hour for t in timestamps]
        night = sum(1 for h in hours if h >= 22 or h < 6)
        day = len(hours) - night
        if night > day:
            return 'Noche'
        elif day > night:
            return 'Dia'
        return 'Mixta'

    rows = []
    for label, idx_list in methods.items():
        all_streak_runs = []

        for estacion, idx, df in zip(estaciones, idx_list, datasets):
            r = classify_outlier_streaks(idx, k=k)
            for run in r['runs']:
                if run['category'] == 'streak':
                    all_streak_runs.append((estacion, df, run))

        if not all_streak_runs:
            continue

        global_max = max(run['length'] for _, _, run in all_streak_runs)
        longest_runs = [
            (est, df, run)
            for est, df, run in all_streak_runs
            if run['length'] == global_max
        ]

        for est, df, run in longest_runs:
            run_range = pd.date_range(
                start=run['start'], end=run['end'], freq='h',
            )
            common_idx = run_range.intersection(df.index)

            if len(common_idx) > 0:
                vals = df.loc[common_idx, col_name].dropna()
                min_val = round(vals.min(), 2) if len(vals) > 0 else np.nan
                max_val = round(vals.max(), 2) if len(vals) > 0 else np.nan
            else:
                min_val = max_val = np.nan

            franja = _classify_franja(run_range)
            dia_semana = _WEEKDAY_ES.get(
                run['start'].day_name(), run['start'].day_name(),
            )

            rows.append({
                'Metodo': label,
                'Estacion': est,
                'Longitud (h)': run['length'],
                'Inicio': run['start'],
                'Fin': run['end'],
                'Dia semana': dia_semana,
                'Min valor': min_val,
                'Max valor': max_val,
                'Franja dominante': franja,
            })

    return pd.DataFrame(rows)


def plot_streak_context(
    df_longest: pd.DataFrame,
    datasets: list,
    estaciones: list,
    col_name: str = "CO media horaria",
    hampel_results_map: dict = None,
    methods: dict = None,
    context_hours: int = 24,
) -> None:
    """
    Plot each longest streak with contextual time series.

    Parameters
    ----------
    df_longest : pd.DataFrame
        Output of :func:`find_longest_streaks`.
    datasets : list[pd.DataFrame]
        Per-station DataFrames.
    estaciones : list[str]
        Station names.
    col_name : str
        Measurement column.
    hampel_results_map : dict, optional
        ``{method_label: (window_size, results_list)}`` where *results_list*
        is a list of dicts (one per station) as returned by
        :func:`outliers_detection_hampel`.  When provided, the Hampel
        rolling-median and threshold band are overlaid on the plot.
    methods : dict, optional
        ``{method_name: [outlier_idx_per_station]}``.  Used to mark
        individual outlier points for non-Hampel methods.
    context_hours : int
        Hours of context to show before and after the streak (default 24).
    """
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    for _, row in df_longest.iterrows():
        est_name = row['Estacion']
        if est_name not in estaciones:
            continue
        est_idx = estaciones.index(est_name)
        series = datasets[est_idx][col_name]

        run_start = row['Inicio']
        run_end = row['Fin']
        plot_start = run_start - pd.Timedelta(hours=context_hours)
        plot_end = run_end + pd.Timedelta(hours=context_hours)

        seg = series.loc[plot_start:plot_end].dropna()
        if len(seg) == 0:
            continue

        fig, ax = plt.subplots(figsize=(15, 5))

        # Raw data
        ax.plot(seg.index, seg.values, '.-', color='steelblue',
                markersize=3, linewidth=0.8, alpha=0.85, label=col_name)

        # Hampel band (if available for this method)
        method_label = row['Metodo']
        if hampel_results_map and method_label in hampel_results_map:
            w_size, results_list = hampel_results_map[method_label]
            hr = results_list[est_idx]
            medians = hr['medians']
            thresholds_hr = hr['thresholds']
            upper = medians + thresholds_hr
            lower = medians - thresholds_hr

            med_p = medians.loc[plot_start:plot_end]
            up_p = upper.loc[plot_start:plot_end]
            lo_p = lower.loc[plot_start:plot_end]

            ax.plot(med_p.index, med_p.values, '--', color='seagreen',
                    linewidth=1.2, alpha=0.8,
                    label=f'Hampel median (W={w_size})')
            ax.fill_between(
                seg.index,
                lo_p.reindex(seg.index).values,
                up_p.reindex(seg.index).values,
                color='seagreen', alpha=0.12,
                label=r'Threshold band ($\pm 3\sigma$)',
            )
            ax.plot(up_p.index, up_p.values, '-', color='seagreen',
                    linewidth=0.6, alpha=0.4)
            ax.plot(lo_p.index, lo_p.values, '-', color='seagreen',
                    linewidth=0.6, alpha=0.4)

            # Outlier points from Hampel
            outlier_idx_hr = hr['outlier_idx']
            out_in_range = outlier_idx_hr[
                (outlier_idx_hr >= plot_start) & (outlier_idx_hr <= plot_end)
            ].intersection(seg.index)
            if len(out_in_range) > 0:
                ax.scatter(out_in_range, seg.loc[out_in_range].values,
                           color='red', s=45, zorder=5,
                           edgecolors='darkred', linewidths=0.5,
                           label=f'Outliers ({len(out_in_range)})')

        elif methods and method_label in methods:
            # Non-Hampel: mark outliers from the methods dict
            method_idx = methods[method_label][est_idx]
            out_in_range = method_idx[
                (method_idx >= plot_start) & (method_idx <= plot_end)
            ].intersection(seg.index)
            if len(out_in_range) > 0:
                ax.scatter(out_in_range, seg.loc[out_in_range].values,
                           color='red', s=45, zorder=5,
                           edgecolors='darkred', linewidths=0.5,
                           label=f'Outliers ({len(out_in_range)})')

        # Streak highlight
        ax.axvspan(run_start, run_end, alpha=0.08, color='red')
        ax.axvline(run_start, color='red', ls=':', lw=0.8, alpha=0.6)
        ax.axvline(run_end, color='red', ls=':', lw=0.8, alpha=0.6)

        streak_h = row['Longitud (h)']
        ax.set_title(
            f"{est_name} - {method_label} - Streak {streak_h}h "
            f"({run_start.strftime('%d-%b-%Y %H:%M')} \u2192 "
            f"{run_end.strftime('%d-%b-%Y %H:%M')})",
            fontsize=11, fontweight='bold',
        )
        ax.set_xlabel('Date')
        ax.set_ylabel(col_name)
        ax.legend(loc='best', fontsize=8, framealpha=0.9)
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%d-%b\n%H:%M'))
        plt.tight_layout()
        plt.show()


def compare_outlier_overlap(
    methods: dict,
    estaciones: list,
    time_window_hours: int = 1,
    k_shared: int = 5,
    all_datasets: list = None,
    col_name: str = "CO media horaria",
) -> tuple:
    """
    Overlap analysis for all detection methods.

    For each method, calls :func:`compute_overlap_summary` and concatenates
    the results.  Produces two charts: distribution by coincident-station
    bins and percentage of isolated outliers.

    Parameters
    ----------
    methods : dict
        ``{method_name: [outlier_idx_per_station]}``.
    estaciones : list[str]
        Station names.
    time_window_hours : int
        Time window for matching (default 1 h).
    k_shared : int
        Threshold for "highly shared" outliers (default 5).
    all_datasets : list[pd.DataFrame], optional
        Full DataFrames for all stations.  Passed through for NaN-aware
        normalisation in spatial overlap computations.
    col_name : str, optional
        Column name for checking data validity (default: "CO media horaria").

    Returns
    -------
    tuple[pd.DataFrame, dict, pd.DataFrame]
        ``(df_overlap_all, highly_shared_by_method, df_resumen)`` where:

        - *df_overlap_all*: concatenated per-station overlap summaries.
        - *highly_shared_by_method*: ``{method: {station: DatetimeIndex}}``.
        - *df_resumen*: average statistics per method.
    """
    import matplotlib.pyplot as plt

    n_est = min(len(lst) for lst in methods.values())
    est_valid = estaciones[:n_est]

    overlap_frames = {}
    highly_shared_by_method = {}

    ds_valid = all_datasets[:n_est] if all_datasets is not None else None

    for label, idx_list in methods.items():
        print(f"Calculando solapamiento para {label}...")
        df_ov, hs = compute_overlap_summary(
            idx_list[:n_est], est_valid,
            time_window_hours=time_window_hours,
            k_shared=k_shared,
            all_datasets=ds_valid,
            col_name=col_name,
        )
        df_ov.insert(1, 'Metodo', label)
        overlap_frames[label] = df_ov
        highly_shared_by_method[label] = hs

    df_overlap_all = pd.concat(overlap_frames.values(), ignore_index=True)

    # --- Summary per method ---
    df_resumen = df_overlap_all.groupby('Metodo').agg(
        Avg_Total=('Total_Outliers', 'mean'),
        Avg_Shared_Pct=('Shared_Pct', 'mean'),
        Avg_Less_5_Pct=('Less_5_Pct', 'mean'),
        Avg_Between_6_10_Pct=('Between_6_10_Pct', 'mean'),
        Avg_Between_11_14_Pct=('Between_11_14_Pct', 'mean'),
        Avg_Above_15_Pct=('Above_15_Pct', 'mean'),
    ).round(2).reset_index()

    # --- Chart 1: Distribution by coincident-station bins ---
    metodos_orden = list(methods.keys())
    bin_labels = ['\u22645', '6\u201310', '11\u201314', '\u226515']
    avg_cols = ['Avg_Less_5_Pct', 'Avg_Between_6_10_Pct',
                'Avg_Between_11_14_Pct', 'Avg_Above_15_Pct']
    chart_colors = ['#4e79a7', '#f28e2b', '#e15759', '#76b7b2']

    fig, ax = plt.subplots(figsize=(14, 6))
    x = np.arange(len(metodos_orden))
    width = min(0.18, 0.7 / max(len(avg_cols), 1))

    for j, (col, blabel, color) in enumerate(
        zip(avg_cols, bin_labels, chart_colors)
    ):
        vals = [
            df_resumen[df_resumen['Metodo'] == m][col].values[0]
            if len(df_resumen[df_resumen['Metodo'] == m]) > 0 else 0
            for m in metodos_orden
        ]
        offset = (j - 1.5) * width
        ax.bar(x + offset, vals, width, label=blabel, color=color)

    ax.set_xticks(x)
    ax.set_xticklabels(metodos_orden, rotation=45, ha='right')
    ax.set_ylabel('% de outliers (promedio)', fontsize=12)
    ax.set_title(
        'Distribucion de outliers por n.o de estaciones coincidentes',
        fontsize=14, fontweight='bold',
    )
    ax.legend(title='Estaciones coincidentes', loc='best')
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    plt.show()

    # --- Chart 2: % isolated outliers ---
    df_isolated = df_overlap_all.copy()
    df_isolated['Isolated_Pct'] = 100 - df_isolated['Shared_Pct']
    avg_isolated = df_isolated.groupby('Metodo')['Isolated_Pct'].mean()
    avg_isolated = avg_isolated.reindex(metodos_orden)

    fig2, ax2 = plt.subplots(figsize=(10, 5))
    bars = ax2.bar(
        metodos_orden, avg_isolated.values,
        color='#e15759', edgecolor='darkred', linewidth=0.5,
    )
    for bar, val in zip(bars, avg_isolated.values):
        ax2.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
            f'{val:.1f}%', ha='center', va='bottom',
            fontsize=10, fontweight='bold',
        )
    ax2.set_ylabel('% de outliers aislados (promedio)', fontsize=12)
    ax2.set_title(
        'Outliers aislados por metodo (sin coincidencia con otra estacion)',
        fontsize=13, fontweight='bold',
    )
    ax2.set_xticklabels(metodos_orden, rotation=45, ha='right')
    ax2.grid(axis='y', alpha=0.3)
    fig2.tight_layout()
    plt.show()

    print(f"\nOutliers compartidos con >{k_shared} estaciones "
          f"guardados en 'highly_shared_by_method'")

    return df_overlap_all, highly_shared_by_method, df_resumen


def compute_temporal_consistency(
    outlier_idx: pd.Index,
    data: pd.DataFrame,
    col_name: str = "CO media horaria",
) -> pd.Series:
    """
    Temporal consistency per outlier.

    For each outlier at time *t*, compares the value with the same hour
    +/-24 h.  Returns ``1 - |CO[t] - mean(CO[t-24h], CO[t+24h])| / (2 * std)``
    clipped to [0, 1].

    High values (close to 1) indicate the outlier is consistent with the
    surrounding daily pattern; low values suggest a sensor glitch.

    Parameters
    ----------
    outlier_idx : pd.Index
        DatetimeIndex of outlier timestamps.
    data : pd.DataFrame
        Station DataFrame with DatetimeIndex.
    col_name : str
        Column name (default ``"CO media horaria"``).

    Returns
    -------
    pd.Series
        Index = outlier timestamps, values in [0, 1].
    """
    series = data[col_name]
    std_station = series.std()
    if std_station == 0 or np.isnan(std_station):
        std_station = 1.0

    results = {}
    for ts in outlier_idx:
        co_val = series.get(ts, np.nan)
        val_m24 = series.get(ts - pd.Timedelta(hours=24), np.nan)
        val_p24 = series.get(ts + pd.Timedelta(hours=24), np.nan)
        ref_vals = [v for v in [val_m24, val_p24] if not np.isnan(v)]
        if ref_vals and not np.isnan(co_val):
            ref_mean = np.mean(ref_vals)
            deviation = abs(co_val - ref_mean) / (2 * std_station)
            results[ts] = float(np.clip(1 - deviation, 0, 1))
        else:
            results[ts] = np.nan

    return pd.Series(results, name="temporal_consistency")


def compute_gradient_abruptness(
    outlier_idx: pd.Index,
    data: pd.DataFrame,
    col_name: str = "CO media horaria",
) -> pd.Series:
    """
    Gradient abruptness per outlier.

    For each outlier at time *t*, computes
    ``max(|CO[t] - CO[t-1]|, |CO[t+1] - CO[t]|) / std_station``.

    High values indicate a sudden jump at the outlier; low values
    indicate the outlier sits in a smooth region.

    Parameters
    ----------
    outlier_idx : pd.Index
        DatetimeIndex of outlier timestamps.
    data : pd.DataFrame
        Station DataFrame with DatetimeIndex.
    col_name : str
        Column name (default ``"CO media horaria"``).

    Returns
    -------
    pd.Series
        Index = outlier timestamps, values in [0, +inf).
    """
    series = data[col_name]
    std_station = series.std()
    if std_station == 0 or np.isnan(std_station):
        std_station = 1.0

    results = {}
    for ts in outlier_idx:
        co_val = series.get(ts, np.nan)
        val_m1 = series.get(ts - pd.Timedelta(hours=1), np.nan)
        val_p1 = series.get(ts + pd.Timedelta(hours=1), np.nan)
        grads = []
        if not np.isnan(co_val):
            if not np.isnan(val_m1):
                grads.append(abs(co_val - val_m1))
            if not np.isnan(val_p1):
                grads.append(abs(val_p1 - co_val))
        results[ts] = max(grads) / std_station if grads else np.nan

    return pd.Series(results, name="gradient_abruptness")


def compare_feature_by_method(
    methods: dict,
    datasets: list,
    estaciones: list,
    feature_fn,
    feature_name: str,
    col_name: str = "CO media horaria",
    thresholds: tuple = (0.3, 0.7),
    threshold_direction: str = "divergent",
) -> pd.DataFrame:
    """
    Aggregate a per-outlier feature across methods.

    Parameters
    ----------
    methods : dict
        ``{method_name: [outlier_idx_per_station]}``.
    datasets : list[pd.DataFrame]
        Per-station DataFrames.
    estaciones : list[str]
        Station names.
    feature_fn : callable
        ``fn(outlier_idx, data, col_name) -> pd.Series``.
    feature_name : str
        Human-readable feature name (e.g. ``"Temporal Consistency"``).
    col_name : str
        Measurement column.
    thresholds : tuple[float, float]
        ``(low, high)`` threshold values.
    threshold_direction : str
        ``"divergent"`` (default): columns are ``% < low`` and ``% > high``.
        ``"upper"``: columns are ``% > low`` and ``% > high``.

    Returns
    -------
    pd.DataFrame
        One row per method with columns: Metodo, N outliers, Mean, Median,
        Std, Max, and two threshold-based percentage columns.
    """
    lo, hi = thresholds
    rows = []

    if threshold_direction == "upper":
        lo_label = f'% > {lo}'
        hi_label = f'% > {hi}'
    else:
        lo_label = f'% < {lo}'
        hi_label = f'% > {hi}'

    for method_name, idx_list in methods.items():
        all_vals = []
        for idx, df_est in zip(idx_list, datasets):
            if len(idx) == 0:
                continue
            vals = feature_fn(idx, df_est, col_name)
            all_vals.append(vals.dropna())

        if not all_vals:
            rows.append({
                'Metodo': method_name,
                'N outliers': 0,
                'Mean': np.nan,
                'Median': np.nan,
                'Std': np.nan,
                'Max': np.nan,
                lo_label: np.nan,
                hi_label: np.nan,
            })
            continue

        combined = pd.concat(all_vals)
        n = len(combined)

        if threshold_direction == "upper":
            lo_pct = round((combined > lo).sum() / n * 100, 1) if n > 0 else 0.0
        else:
            lo_pct = round((combined < lo).sum() / n * 100, 1) if n > 0 else 0.0
        hi_pct = round((combined > hi).sum() / n * 100, 1) if n > 0 else 0.0

        rows.append({
            'Metodo': method_name,
            'N outliers': n,
            'Mean': round(combined.mean(), 3),
            'Median': round(combined.median(), 3),
            'Std': round(combined.std(), 3),
            'Max': round(combined.max(), 3),
            lo_label: lo_pct,
            hi_label: hi_pct,
        })

    return pd.DataFrame(rows)


def plot_week_with_feature(
    methods: dict,
    datasets: list,
    estaciones: list,
    feature_fn,
    feature_name: str,
    year: int,
    week: int,
    col_name: str = "CO media horaria",
) -> None:
    """
    Hourly time-series for selected days of one ISO week, with outliers
    coloured by a per-outlier feature value.

    Layout: **rows = methods**, **columns = up to 4 days** (those with the
    most outliers across all methods and stations).  Each cell shows the
    hourly series for every station overlaid, with outlier markers
    coloured using a divergent colour-map according to *feature_fn*.

    Parameters
    ----------
    methods : dict
        ``{method_name: [outlier_idx_per_station]}``.
    datasets : list[pd.DataFrame]
        Per-station DataFrames.
    estaciones : list[str]
        Station names.
    feature_fn : callable
        ``fn(outlier_idx, data, col_name) -> pd.Series``.
    feature_name : str
        Human-readable name for the colour-bar label.
    year, week : int
        ISO year and week number.
    col_name : str
        Measurement column.
    """
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable
    from collections import Counter

    # ------------------------------------------------------------------
    # 1. Count outliers per calendar date across all methods/stations
    # ------------------------------------------------------------------
    date_counts: Counter = Counter()
    for idx_list in methods.values():
        for idx in idx_list:
            if len(idx) == 0:
                continue
            out_iso = idx.isocalendar()
            out_mask = (out_iso.year == year) & (out_iso.week == week)
            out_in_week = idx[out_mask.values]
            for d in out_in_week.date:
                date_counts[d] += 1

    if not date_counts:
        print(f"No outliers in {year}-W{week:02d}; nothing to plot.")
        return

    # Pick the 4 dates with most outliers (or fewer if <4 available)
    top_dates = sorted(
        [d for d, _ in date_counts.most_common(4)]
    )
    n_days = len(top_dates)

    # ------------------------------------------------------------------
    # 2. Pre-compute feature range (percentile 2/98) for colour scale
    # ------------------------------------------------------------------
    all_feat = []
    for idx_list in methods.values():
        for idx, df_est in zip(idx_list, datasets):
            if len(idx) == 0:
                continue
            out_iso = idx.isocalendar()
            out_mask = (out_iso.year == year) & (out_iso.week == week)
            out_in_week = idx[out_mask.values]
            if len(out_in_week) > 0:
                fv = feature_fn(out_in_week, df_est, col_name).dropna()
                if len(fv) > 0:
                    all_feat.append(fv)

    if all_feat:
        combined_feat = pd.concat(all_feat)
        vmin = float(combined_feat.quantile(0.02))
        vmax = float(combined_feat.quantile(0.98))
        if vmin == vmax:
            vmin, vmax = 0.0, 1.0
    else:
        vmin, vmax = 0.0, 1.0

    cmap = plt.cm.RdYlGn
    norm = Normalize(vmin=vmin, vmax=vmax)

    # ------------------------------------------------------------------
    # 3. Create figure: n_methods rows x n_days columns
    # ------------------------------------------------------------------
    n_methods = len(methods)
    fig, axes = plt.subplots(
        n_methods, n_days,
        figsize=(4.5 * n_days, 3.5 * n_methods),
        squeeze=False,
    )

    has_scatter = False
    method_names = list(methods.keys())

    for row_i, method_name in enumerate(method_names):
        idx_list = methods[method_name]

        for col_i, day_date in enumerate(top_dates):
            ax = axes[row_i, col_i]

            for est_i, (idx, df_est) in enumerate(zip(idx_list, datasets)):
                co = df_est[col_name].dropna()
                # Filter to this specific calendar date
                co_day = co[co.index.date == day_date]
                if len(co_day) == 0:
                    continue

                ax.plot(
                    co_day.index, co_day.values,
                    linewidth=0.8, alpha=0.55,
                    label=(estaciones[est_i]
                           if est_i < len(estaciones) else None),
                )

                # Outliers on this date
                if len(idx) > 0:
                    out_on_day = idx[idx.date == day_date]
                else:
                    out_on_day = pd.Index([])

                if len(out_on_day) > 0:
                    feat_vals = feature_fn(out_on_day, df_est, col_name)
                    co_out = co_day.loc[co_day.index.isin(out_on_day)]
                    feat_at_out = feat_vals.reindex(co_out.index)

                    ax.scatter(
                        co_out.index, co_out.values,
                        c=feat_at_out.values, cmap=cmap, norm=norm,
                        s=30, zorder=5,
                        edgecolors="black", linewidths=0.3,
                    )
                    has_scatter = True

            # --- Axis formatting ---
            ax.xaxis.set_major_locator(mdates.HourLocator(interval=3))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
            ax.tick_params(axis="x", rotation=45, labelsize=7)
            ax.grid(alpha=0.3)

            # Column title (top row only): day name + date
            if row_i == 0:
                day_label = pd.Timestamp(day_date).strftime("%A %d-%b")
                ax.set_title(day_label, fontsize=10, fontweight="bold")

            # Row label (first column only): method name
            if col_i == 0:
                ax.set_ylabel(f"{method_name}\nCO (ug/m3)", fontsize=8)
            else:
                ax.set_ylabel("")

            # Legend only on first cell
            if row_i == 0 and col_i == 0:
                ax.legend(fontsize=6, loc="upper right")

    # ------------------------------------------------------------------
    # 4. Shared colour bar
    # ------------------------------------------------------------------
    if has_scatter:
        sm = ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(
            sm, ax=axes.ravel().tolist(), shrink=0.6, pad=0.02,
        )
        cbar.set_label(feature_name, fontsize=10)

    fig.suptitle(
        f"{year}-W{week:02d}: outliers coloreados por {feature_name}",
        fontsize=14, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    plt.show()


# ============================================================
# Runner functions — one per analytical perspective
# ============================================================


def run_station_comparison(
    all_methods: dict,
    datasets: list,
    estaciones: list,
    col_name: str = "CO media horaria",
    label: str = "",
) -> pd.DataFrame:
    """
    Perspective 1: compare outlier rates and extremes across stations.

    Calls :func:`compare_methods_by_station` and
    :func:`plot_methods_by_station`.

    Returns
    -------
    pd.DataFrame
        The ``outlier_summary`` table (one row per station).
    """
    if label:
        print(f"\n=== {label} ===")
    summary = compare_methods_by_station(
        all_methods, datasets, estaciones, col_name=col_name,
    )
    display(summary)
    plot_methods_by_station(summary, methods_order=list(all_methods.keys()))
    return summary


def run_temporal_comparison(
    all_methods: dict,
    datasets: list,
    estaciones: list,
    col_name: str = "CO media horaria",
    label: str = "",
) -> dict:
    """
    Perspective 2: temporal distribution (time slots + weekly).

    Calls :func:`compare_methods_detailed`, :func:`compare_methods_weekly`,
    and :func:`plot_worst_week`.

    Returns
    -------
    dict
        ``{"pivot_pct", "pivot_abs", "df_slot", "df_weekly"}``.
    """
    if label:
        print(f"\n=== {label} ===")

    pivot_pct, pivot_abs, df_slot = compare_methods_detailed(
        all_methods, datasets, estaciones, col_name=col_name,
    )
    print("— Outlier % por estación y método —")
    display(pivot_pct)

    # Build enriched slot table with total outliers, mean %, and renamed columns
    total_n = sum(len(df) for df in datasets)
    summary_rows = []
    for method_name, idx_list in all_methods.items():
        total_out = sum(len(idx) for idx in idx_list)
        pcts = [
            100 * len(idx) / len(df) if len(df) > 0 else 0.0
            for idx, df in zip(idx_list, datasets)
        ]
        row = {
            "Total": total_out,
            "Mean %": round(np.mean(pcts), 2),
            "Median %": round(np.median(pcts), 2),
            "Std %": round(np.std(pcts), 2),
        }
        if method_name in df_slot.index:
            for old, new in [
                ("Noche", "Night%"),
                ("Pico_Mañana", "MornPeak%"),
                ("Pico_Tarde", "EvenPeak%"),
                ("Resto", "Rest%"),
            ]:
                row[new] = df_slot.loc[method_name, old] if old in df_slot.columns else 0.0
        summary_rows.append(row)

    df_slot_enriched = pd.DataFrame(summary_rows, index=df_slot.index)
    print("— Outlier rate por franja horaria —")
    display(df_slot_enriched)

    df_weekly = compare_methods_weekly(all_methods, datasets)
    top5 = df_weekly.max(axis=1).sort_values(ascending=False).head(5)
    print("— Top-5 semanas con más outliers (max across methods) —")
    display(top5)

    plot_worst_week(
        all_methods, df_weekly, datasets, estaciones, col_name=col_name,
    )
    return {
        "pivot_pct": pivot_pct,
        "pivot_abs": pivot_abs,
        "df_slot": df_slot,
        "df_slot_enriched": df_slot_enriched,
        "df_weekly": df_weekly,
    }


def run_streak_analysis(
    all_methods: dict,
    estaciones: list,
    datasets: list,
    col_name: str = "CO media horaria",
    hampel_results_map: dict = None,
    k: int = 3,
    plot_context: bool = True,
    label: str = "",
) -> dict:
    """
    Perspective 3: consecutive-outlier streaks.

    Calls :func:`compare_streak_composition`,
    :func:`plot_streak_composition`, :func:`find_longest_streaks`,
    and optionally :func:`plot_streak_context`.

    Returns
    -------
    dict
        ``{"df_streaks", "df_detail", "df_longest"}``.
    """
    if label:
        print(f"\n=== {label} ===")

    df_streaks, df_detail = compare_streak_composition(
        all_methods, estaciones, k=k,
    )
    display(df_streaks)
    plot_streak_composition(df_streaks, df_detail, k=k)

    df_longest = find_longest_streaks(
        all_methods, estaciones, datasets, k=k, col_name=col_name,
    )
    display(df_longest)

    if plot_context:
        plot_streak_context(
            df_longest, datasets, estaciones,
            col_name=col_name,
            hampel_results_map=hampel_results_map,
            methods=all_methods,
        )

    return {
        "df_streaks": df_streaks,
        "df_detail": df_detail,
        "df_longest": df_longest,
    }


def run_overlap_analysis(
    all_methods: dict,
    estaciones: list,
    time_window_hours: int = 1,
    k_shared: int = 5,
    label: str = "",
    all_datasets: list = None,
    col_name: str = "CO media horaria",
) -> dict:
    """
    Perspective 4: cross-station temporal overlap.

    Calls :func:`compare_outlier_overlap` (which already produces plots).

    Returns
    -------
    dict
        ``{"df_overlap", "highly_shared", "df_resumen"}``.
    """
    if label:
        print(f"\n=== {label} ===")

    df_overlap, highly_shared, df_resumen = compare_outlier_overlap(
        all_methods, estaciones,
        time_window_hours=time_window_hours,
        k_shared=k_shared,
        all_datasets=all_datasets,
        col_name=col_name,
    )
    return {
        "df_overlap": df_overlap,
        "highly_shared": highly_shared,
        "df_resumen": df_resumen,
    }


def run_feature_analysis(
    all_methods: dict,
    datasets: list,
    estaciones: list,
    feature_fn,
    feature_name: str,
    col_name: str = "CO media horaria",
    thresholds: tuple = (0.3, 0.7),
    threshold_direction: str = "divergent",
    df_weekly: pd.DataFrame = None,
    label: str = "",
) -> pd.DataFrame:
    """
    Perspective 5: per-outlier feature analysis (e.g. temporal consistency).

    Calls :func:`compare_feature_by_method` and, when *df_weekly* is
    provided, :func:`plot_week_with_feature` for the worst week.

    Returns
    -------
    pd.DataFrame
        Feature summary table (one row per method).
    """
    if label:
        print(f"\n=== {label} ===")

    df_feature = compare_feature_by_method(
        all_methods, datasets, estaciones,
        feature_fn=feature_fn,
        feature_name=feature_name,
        col_name=col_name,
        thresholds=thresholds,
        threshold_direction=threshold_direction,
    )
    display(df_feature)

    if df_weekly is not None:
        worst_week_label = df_weekly.max(axis=1).idxmax()
        year = int(worst_week_label.split("-W")[0])
        week = int(worst_week_label.split("-W")[1])
        plot_week_with_feature(
            all_methods, datasets, estaciones,
            feature_fn=feature_fn,
            feature_name=feature_name,
            year=year, week=week,
            col_name=col_name,
        )

    return df_feature


# ============================================================
# Contextual reclassification of outliers
# ============================================================

def compute_outlier_context_features(
    outlier_idx: pd.Index,
    data: pd.DataFrame,
    station_name: str,
    station_index: int,
    all_methods_idx: dict,
    estaciones: list,
    col_name: str = "CO media horaria",
    time_window_hours: int = 1,
    all_datasets: list = None,
) -> pd.DataFrame:
    """
    Compute contextual features for each outlier to enable reclassification.

    For every outlier timestamp detected by a primary method, this function
    computes 7 features that capture spatial, temporal, and cross-method
    context.  The resulting DataFrame can be fed into
    ``score_outlier_context()`` or used for clustering / supervised learning.

    Parameters
    ----------
    outlier_idx : pd.Index
        DatetimeIndex of outliers for **one station** (from the primary method).
    data : pd.DataFrame
        Full DataFrame for this station (with DatetimeIndex).
    station_name : str
        Name of the station being analysed.
    station_index : int
        Position of this station in the per-station lists inside
        *all_methods_idx*.
    all_methods_idx : dict
        ``{method_name: [idx_station0, idx_station1, ...]}`` — outlier
        indices for every method and every station.
    estaciones : list[str]
        Station names (same order as the inner lists in *all_methods_idx*).
    col_name : str
        Column containing the pollutant measurement.
    time_window_hours : int
        ±hours window for spatial coherence matching (default 1).
    all_datasets : list[pd.DataFrame], optional
        Full DataFrames for all stations (same order as *estaciones*).
        When provided, ``spatial_coherence`` is normalised only by stations
        that have valid (non-NaN) data at each outlier timestamp, avoiding
        bias from missing data.  When *None*, the denominator falls back to
        ``len(estaciones) - 1`` (all stations).

    Returns
    -------
    pd.DataFrame
        One row per outlier with columns: ``timestamp``, ``station``,
        ``spatial_coherence``, ``temporal_consistency``, ``gradient_abruptness``,
        ``streak_length``, ``cross_method_consensus``, ``value_deviation``,
        ``co_value``.
    """
    if len(outlier_idx) == 0:
        return pd.DataFrame(columns=[
            "timestamp", "station",
            "spatial_coherence", "temporal_consistency",
            "gradient_abruptness", "streak_length",
            "cross_method_consensus", "value_deviation",
            "co_value",
        ])

    series = data[col_name]
    std_station = series.std()  # std of THIS station (not all stations)
    if std_station == 0 or np.isnan(std_station):
        std_station = 1.0  # avoid division by zero

    time_delta = pd.Timedelta(hours=time_window_hours)

    # --- Pre-compute streak mapping (f4) ---
    # Identify which method name was used as primary (first key in dict)
    primary_method = next(iter(all_methods_idx))
    streak_info = classify_outlier_streaks(outlier_idx, k=3, freq_hours=1)
    # Build a map: timestamp -> run length
    streak_map = {}
    for run in streak_info["runs"]:
        run_start = run["start"]
        run_end = run["end"]
        run_len = run["length"]
        # Iterate through all timestamps in this run
        ts = run_start
        freq = pd.Timedelta(hours=1)
        while ts <= run_end:
            streak_map[ts] = run_len
            ts += freq

    # --- Pre-compute hourly stats for value_deviation (f6) ---
    hourly_groups = series.dropna().groupby(series.dropna().index.hour)
    hourly_median = hourly_groups.median()
    hourly_std = hourly_groups.std()
    # Replace zero std with global std
    hourly_std = hourly_std.replace(0, std_station)

    # --- Pre-compute primary method outliers for other stations (f1) ---
    primary_all_stations = all_methods_idx[primary_method]

    # --- Pre-compute all method names (f5) ---
    method_names = list(all_methods_idx.keys())
    n_methods = len(method_names)

    # --- Build features row by row ---
    rows = []
    for ts in outlier_idx:
        co_val = series.get(ts, np.nan)

        # f1: spatial_coherence
        # Count how many OTHER stations have a coincident outlier at this
        # timestamp.  Normalise by the number of stations that actually have
        # valid (non-NaN) data at *ts*, so that missing data does not
        # artificially deflate the coherence.
        coincident = 0
        stations_with_data = 0
        for j, est in enumerate(estaciones):
            if j == station_index:
                continue
            # Check if station j has valid data at ts
            if all_datasets is not None:
                other_series = all_datasets[j][col_name]
                if ts not in other_series.index or pd.isna(other_series.get(ts, np.nan)):
                    continue  # skip station: no valid measurement at this hour
            stations_with_data += 1
            other_idx = primary_all_stations[j]
            if len(other_idx) == 0:
                continue
            time_diff = abs(other_idx - ts)
            if (time_diff <= time_delta).any():
                coincident += 1
        if stations_with_data > 0:
            spatial_coherence = coincident / stations_with_data
        else:
            spatial_coherence = np.nan

        # f2: temporal_consistency
        ts_minus_24 = ts - pd.Timedelta(hours=24)
        ts_plus_24 = ts + pd.Timedelta(hours=24)
        val_m24 = series.get(ts_minus_24, np.nan)
        val_p24 = series.get(ts_plus_24, np.nan)
        ref_vals = [v for v in [val_m24, val_p24] if not np.isnan(v)]
        if ref_vals and not np.isnan(co_val):
            ref_mean = np.mean(ref_vals)
            deviation = abs(co_val - ref_mean) / (2 * std_station)
            temporal_consistency = float(np.clip(1 - deviation, 0, 1))
        else:
            temporal_consistency = np.nan

        # f3: gradient_abruptness
        ts_minus_1 = ts - pd.Timedelta(hours=1)
        ts_plus_1 = ts + pd.Timedelta(hours=1)
        val_m1 = series.get(ts_minus_1, np.nan)
        val_p1 = series.get(ts_plus_1, np.nan)
        grads = []
        if not np.isnan(co_val):
            if not np.isnan(val_m1):
                grads.append(abs(co_val - val_m1))
            if not np.isnan(val_p1):
                grads.append(abs(val_p1 - co_val))
        gradient_abruptness = max(grads) / std_station if grads else np.nan

        # f4: streak_length
        streak_length = streak_map.get(ts, 1)

        # f5: cross_method_consensus
        methods_detecting = 0
        for m_name in method_names:
            m_idx_list = all_methods_idx[m_name]
            m_idx = m_idx_list[station_index]
            if len(m_idx) > 0 and ts in m_idx:
                methods_detecting += 1
        cross_method_consensus = methods_detecting / n_methods

        # f6: value_deviation
        if not np.isnan(co_val):
            hour = ts.hour
            h_med = hourly_median.get(hour, np.nan)
            h_std = hourly_std.get(hour, std_station)
            if h_std == 0 or np.isnan(h_std):
                h_std = std_station
            value_deviation = abs(co_val - h_med) / h_std if not np.isnan(h_med) else np.nan
        else:
            value_deviation = np.nan

        # f7: co_value (raw value, for context only — not used in scoring)
        rows.append({
            "timestamp": ts,
            "station": station_name,
            "spatial_coherence": spatial_coherence,
            "temporal_consistency": temporal_consistency,
            "gradient_abruptness": gradient_abruptness,
            "streak_length": streak_length,
            "cross_method_consensus": cross_method_consensus,
            "value_deviation": value_deviation,
            "co_value": co_val,
        })

    return pd.DataFrame(rows)


def score_outlier_context(
    features_df: pd.DataFrame,
    weights: dict = None,
    thresholds: tuple = (0.35, 0.65),
) -> pd.DataFrame:
    """
    Score each outlier on a 0–1 scale indicating likelihood of being a real event.

    Uses a weighted combination of normalised contextual features.  High scores
    indicate real pollution events; low scores indicate probable sensor errors.

    Parameters
    ----------
    features_df : pd.DataFrame
        Output of ``compute_outlier_context_features()``.
    weights : dict, optional
        Custom feature weights.  Keys must be a subset of
        ``{'spatial_coherence', 'temporal_consistency', 'gradient',
        'streak_length', 'cross_method_consensus', 'value_deviation'}``.
        If *None*, domain-knowledge defaults are used.
    thresholds : tuple of float
        ``(sensor_error_max, real_event_min)``.  Scores below the first
        value are classified as ``"sensor_error"``; scores at or above the
        second as ``"real_event"``; in between as ``"uncertain"``.

    Returns
    -------
    pd.DataFrame
        Copy of *features_df* with two extra columns:
        ``real_event_score`` (float 0–1) and ``classification`` (str).
    """
    if weights is None:
        weights = {
            "spatial_coherence": 0.25,
            "temporal_consistency": 0.15,
            "gradient": 0.15,
            "streak_length": 0.15,
            "cross_method_consensus": 0.20,
            "value_deviation": 0.10,
        }

    df = features_df.copy()

    # --- Normalise unbounded features to [0, 1] ---
    # gradient_abruptness: clip to [0, 10] then scale
    grad_clip = df["gradient_abruptness"].clip(0, 10)
    gradient_norm = grad_clip / 10.0

    # streak_length: log-transform then scale (1 -> 0, >=50 -> 1)
    streak_norm = np.log1p(df["streak_length"] - 1) / np.log1p(49)
    streak_norm = streak_norm.clip(0, 1)

    # value_deviation: clip to [0, 10] then scale
    vd_clip = df["value_deviation"].clip(0, 10)
    value_dev_norm = vd_clip / 10.0

    # --- Compute weighted score ---
    w_total = sum(weights.values())

    score = (
        weights["spatial_coherence"] * df["spatial_coherence"].fillna(0)
        + weights["temporal_consistency"] * df["temporal_consistency"].fillna(0.5)
        + weights["gradient"] * (1 - gradient_norm.fillna(0.5))
        + weights["streak_length"] * streak_norm.fillna(0)
        + weights["cross_method_consensus"] * df["cross_method_consensus"].fillna(0)
        + weights["value_deviation"] * (1 - value_dev_norm.fillna(0.5))
    ) / w_total

    df["real_event_score"] = score.clip(0, 1)

    # --- Classify ---
    se_max, re_min = thresholds
    df["classification"] = "uncertain"
    df.loc[df["real_event_score"] < se_max, "classification"] = "sensor_error"
    df.loc[df["real_event_score"] >= re_min, "classification"] = "real_event"

    return df


def generate_pseudo_labels(
    features_df: pd.DataFrame,
) -> pd.Series:
    """
    Generate high-confidence pseudo-labels for semi-supervised learning.

    Only the most clear-cut cases receive a label; ambiguous outliers get
    ``NaN`` and should **not** be used for training.

    Rules
    -----
    * **sensor_error**: ``spatial_coherence == 0`` AND ``streak_length == 1``
      AND ``gradient_abruptness > 3``.
    * **real_event**: ``spatial_coherence >= 0.3`` AND ``streak_length >= 3``.
    * Everything else → ``NaN``.

    Parameters
    ----------
    features_df : pd.DataFrame
        Output of ``compute_outlier_context_features()``.

    Returns
    -------
    pd.Series
        Series of labels (``"sensor_error"``, ``"real_event"``, or ``NaN``)
        aligned with *features_df* index.
    """
    labels = pd.Series(np.nan, index=features_df.index, dtype=object)

    sensor_mask = (
        (features_df["spatial_coherence"] == 0)
        & (features_df["streak_length"] == 1)
        & (features_df["gradient_abruptness"] > 3)
    )
    labels[sensor_mask] = "sensor_error"

    real_mask = (
        (features_df["spatial_coherence"] >= 0.3)
        & (features_df["streak_length"] >= 3)
    )
    labels[real_mask] = "real_event"

    return labels
