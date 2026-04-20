"""
Data Statistics Functions for Air Quality Analysis

This module contains functions for computing various statistics and quality
indicators for air quality sensor data, including:
- Data completeness metrics
- Gap analysis
- Segment analysis (continuous and discontinuous)
- Q-factor quality indicator

All functions support optional date range filtering via start_date and end_date parameters.
"""

import pandas as pd
import numpy as np
from typing import List, Tuple, Dict, Optional


def _filter_by_date_range(
    df: pd.DataFrame,
    start_date: Optional[pd.Timestamp] = None,
    end_date: Optional[pd.Timestamp] = None
) -> pd.DataFrame:
    """
    Filter DataFrame by date range (inclusive).

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with datetime index.
    start_date : pd.Timestamp, optional
        Start date (inclusive). If None, no lower bound.
    end_date : pd.Timestamp, optional
        End date (inclusive). If None, no upper bound.

    Returns
    -------
    pd.DataFrame
        Filtered DataFrame.
    """
    if df.empty:
        return df

    # Ensure datetime index
    if not isinstance(df.index, pd.DatetimeIndex):
        df = df.copy()
        df.index = pd.to_datetime(df.index)

    mask = pd.Series(True, index=df.index)

    if start_date is not None:
        mask = mask & (df.index >= start_date)

    if end_date is not None:
        mask = mask & (df.index <= end_date)

    return df[mask]


def filter_datasets_by_date(
    datasets: List[pd.DataFrame],
    start_date: Optional[pd.Timestamp] = None,
    end_date: Optional[pd.Timestamp] = None
) -> List[pd.DataFrame]:
    """
    Filter a list of DataFrames by date range.

    Creates NEW DataFrame copies filtered by the specified date range.
    The original DataFrames are NOT modified.

    Parameters
    ----------
    datasets : List[pd.DataFrame]
        List of DataFrames with datetime index.
    start_date : pd.Timestamp, optional
        Start date (inclusive). If None, no lower bound.
    end_date : pd.Timestamp, optional
        End date (inclusive). If None, no upper bound.

    Returns
    -------
    List[pd.DataFrame]
        New list containing filtered DataFrame copies.

    Example
    -------
    >>> START_DATE = pd.Timestamp("2023-04-01")
    >>> END_DATE = pd.Timestamp("2024-03-31")
    >>> filtered_datasets = filter_datasets_by_date(proc_ds_filtered, START_DATE, END_DATE)
    >>> # Now use filtered_datasets for all subsequent operations
    """
    filtered_datasets = []

    for df in datasets:
        # _filter_by_date_range returns a filtered copy
        filtered_df = _filter_by_date_range(df.copy(), start_date, end_date)
        filtered_datasets.append(filtered_df)

    return filtered_datasets


def correct_percentage(
    datasets: List[pd.DataFrame],
    station_names: List[str],
    col_name: str = "CO media horaria",
    invalid_threshold: float = 6.0,
    start_date: Optional[pd.Timestamp] = None,
    end_date: Optional[pd.Timestamp] = None
) -> List[float]:
    """
    Calculate the percentage of correct (valid) samples for each dataset.

    A sample is considered incorrect if it:
    - Is NaN
    - Is below the invalid threshold
    - Is part of a frozen segment (consecutive equal values)

    Parameters
    ----------
    datasets : List[pd.DataFrame]
        List of DataFrames to analyze.
    station_names : List[str]
        List of station names.
    col_name : str
        Column name to analyze (default: "CO media horaria").
    invalid_threshold : float
        Values below this are invalid (default: 6.0).
    start_date : pd.Timestamp, optional
        Start date for filtering (inclusive).
    end_date : pd.Timestamp, optional
        End date for filtering (inclusive).

    Returns
    -------
    List[float]
        List of correct percentages for each dataset.
    """
    correct_pct_list = []

    for df, estacion in zip(datasets, station_names):
        # Apply date filter
        df = _filter_by_date_range(df, start_date, end_date)

        total_rows = len(df)
        if total_rows == 0:
            correct_pct_list.append(0.0)
            continue

        # Count NaN
        nan_rows = df[col_name].isna().sum()
        nan_pct = (nan_rows / total_rows) * 100

        # Count values below threshold
        range_count = (df[col_name] < invalid_threshold).sum()
        range_pct = (range_count / total_rows) * 100

        # Count frozen values
        col = df[col_name]
        grouping_keys = (col != col.shift()).cumsum()
        grouped = col.groupby(grouping_keys)

        # Filter segments with at least 2 values, not zero
        segments_filtered = [
            (key, segment)
            for key, segment in grouped
            if len(segment) >= 2 and segment.iloc[0] != 0 and pd.notna(segment.iloc[0])
        ]

        total_frozen_rows = sum(len(segment) - 1 for key, segment in segments_filtered)
        frozen_pct = (total_frozen_rows / total_rows) * 100

        # Calculate correct percentage
        correct_pct = 100 - (nan_pct + range_pct + frozen_pct)
        correct_pct_list.append(correct_pct)

    return correct_pct_list


def size_longest_segment(
    datasets: List[pd.DataFrame],
    station_names: List[str],
    verbose: bool = False,
    start_date: Optional[pd.Timestamp] = None,
    end_date: Optional[pd.Timestamp] = None
) -> Tuple[List[int], List[int]]:
    """
    Calculate the size of the longest continuous segment for each dataset.

    A continuous segment is a sequence of consecutive hourly timestamps
    without gaps.

    Parameters
    ----------
    datasets : List[pd.DataFrame]
        List of cleaned DataFrames with hourly datetime index.
    station_names : List[str]
        List of station names.
    verbose : bool
        If True, print details for each station.
    start_date : pd.Timestamp, optional
        Start date for filtering (inclusive).
    end_date : pd.Timestamp, optional
        End date for filtering (inclusive).

    Returns
    -------
    Tuple[List[int], List[int]]
        - List of longest segment sizes (in hours)
        - List of total segment counts
    """
    longest_seg_list = []
    total_segs_list = []

    for df, estacion in zip(datasets, station_names):
        # Apply date filter
        df = _filter_by_date_range(df, start_date, end_date)

        if df.empty:
            longest_seg_list.append(0)
            total_segs_list.append(0)
            continue

        # Get valid timestamps and sort them
        timestamps = sorted(df.index)

        if len(timestamps) == 0:
            longest_seg_list.append(0)
            total_segs_list.append(0)
            continue

        # Initialize segment tracking
        current_start = timestamps[0]
        current_end = timestamps[0]
        best_seg = (current_start, current_end)
        best_duration = pd.Timedelta(0)
        total_segs = 0

        for t in timestamps[1:]:
            # If difference is exactly 1 hour, extend segment
            if (t - current_end).total_seconds() == 3600:
                current_end = t
            else:
                # Segment ends, calculate duration
                total_segs += 1
                duration = current_end - current_start
                if duration > best_duration:
                    best_duration = duration
                    best_seg = (current_start, current_end)
                # Start new segment
                current_start = t
                current_end = t

        # Evaluate last segment
        total_segs += 1
        duration = current_end - current_start
        if duration > best_duration:
            best_duration = duration
            best_seg = (current_start, current_end)

        # Calculate number of hours (duration in hours + 1)
        num_hours = int(best_duration.total_seconds() // 3600) + 1
        longest_seg_list.append(num_hours)
        total_segs_list.append(total_segs)

        if verbose:
            print(f"Estación {estacion}:")
            print(f"  Período continuo más largo: desde {best_seg[0]} hasta {best_seg[1]}")
            print(f"  Número total de horas: {num_hours}")
            print(f"  Número total de segmentos continuos: {total_segs}")
            print("-" * 40)

    return (longest_seg_list, total_segs_list)


def compute_best_discontinuous_segments(
    datasets: List[pd.DataFrame],
    station_names: List[str],
    max_missing_pct: float = 10.0,
    col_name: str = "CO media horaria",
    verbose: bool = False,
    start_date: Optional[pd.Timestamp] = None,
    end_date: Optional[pd.Timestamp] = None
) -> List[int]:
    """
    Find the best discontinuous segment for each dataset.

    The best segment is the longest time period where the percentage of
    missing hours is at most max_missing_pct.

    Parameters
    ----------
    datasets : List[pd.DataFrame]
        List of cleaned DataFrames.
    station_names : List[str]
        List of station names.
    max_missing_pct : float
        Maximum allowed percentage of missing hours (default: 10.0).
    col_name : str
        Column name to analyze.
    verbose : bool
        If True, print details.
    start_date : pd.Timestamp, optional
        Start date for filtering (inclusive).
    end_date : pd.Timestamp, optional
        End date for filtering (inclusive).

    Returns
    -------
    List[int]
        List of best segment durations (in hours, including missing hours).
    """
    best_hours_list = []

    for df, estacion in zip(datasets, station_names):
        # Apply date filter
        df = _filter_by_date_range(df, start_date, end_date)

        if df.empty:
            best_hours_list.append(0)
            continue

        # Ensure datetime index
        df.index = pd.to_datetime(df.index)
        timestamps = sorted(df.index)
        n = len(timestamps)

        if n == 0:
            best_hours_list.append(0)
            continue

        best_segment = None
        best_duration_hours = 0
        best_missing_pct_found = None

        # Evaluate all possible intervals [i, j]
        for i in range(n):
            for j in range(i, n):
                start = timestamps[i]
                end = timestamps[j]
                # Expected hours in interval (including missing)
                expected_hours = int(((end - start).total_seconds() // 3600) + 1)
                # Actual samples present
                actual_count = j - i + 1
                missing_pct = 100 * (expected_hours - actual_count) / expected_hours

                if missing_pct <= max_missing_pct:
                    if expected_hours > best_duration_hours:
                        best_duration_hours = expected_hours
                        best_segment = (start, end)
                        best_missing_pct_found = missing_pct
                else:
                    # Beyond threshold, no need to extend further
                    break

        if best_segment is None:
            if verbose:
                print(f"Estación {estacion}: No segment found with <= {max_missing_pct}% missing hours.")
            best_hours_list.append(0)
        else:
            if verbose:
                start_seg, end_seg = best_segment
                days = best_duration_hours / 24
                print(f"Estación {estacion}:")
                print(f"  Mejor segmento: desde {start_seg} hasta {end_seg}")
                print(f"  Número total de horas: {best_duration_hours}")
                print(f"  Porcentaje horas faltantes: {best_missing_pct_found:.2f}%")
                print(f"  Duración en días: {days:.2f}")
                print("-" * 40)
            best_hours_list.append(best_duration_hours)

    return best_hours_list


def get_gap_statistics(
    datasets: List[pd.DataFrame],
    station_names: List[str],
    col_name: str = "CO media horaria",
    start_date: Optional[pd.Timestamp] = None,
    end_date: Optional[pd.Timestamp] = None
) -> Dict[str, List[float]]:
    """
    Calculate statistics about gaps (consecutive NaN sequences) in the data.

    This function replicates the original notebook logic from cell 9:
    1. Sort index
    2. Apply asfreq("h") to create hourly grid
    3. Find consecutive NaN sequences as gaps
    4. Calculate derived metrics (fragmentation, HHI, score, etc.)

    Parameters
    ----------
    datasets : List[pd.DataFrame]
        List of DataFrames with datetime index.
    station_names : List[str]
        List of station names.
    col_name : str
        Column name to analyze.
    start_date : pd.Timestamp, optional
        Start date for filtering (inclusive).
    end_date : pd.Timestamp, optional
        End date for filtering (inclusive).

    Returns
    -------
    Dict[str, List[float]]
        Dictionary with:
        - 'total_hours': Total hours in grid
        - 'missing_hours': Total missing hours (NaN count)
        - 'gap_count': Number of gaps
        - 'mean_gap': Average gap size in hours
        - 'min_gap': Minimum gap size
        - 'max_gap': Maximum gap size
        - 'fragmentation': gaps/missing ratio
        - 'mean_spacing': Mean distance between gap starts (hours)
        - 'missing_pct': Missing hours as fraction of total
        - 'longest_share': Longest gap as fraction of missing hours
        - 'hhi': Concentration index of gap sizes
        - 'score': Quality score (0.7*missing_pct + 0.2*longest_share + 0.1*hhi)
    """
    mean_gap_list = []
    min_gap_list = []
    max_gap_list = []
    gap_count_list = []
    total_hours_list = []
    missing_hours_list = []

    # Indicadores
    fragmentation_list = []
    mean_spacing_list = []

    # Métricas para score
    missing_pct_list = []
    longest_share_list = []
    hhi_list = []
    score_list = []

    for df, estacion in zip(datasets, station_names):
        # Apply date filter first
        df = _filter_by_date_range(df, start_date, end_date)

        # Original notebook logic: sort and apply asfreq
        df = df.sort_index()
        df = df.asfreq("h")

        total_hours = len(df)
        total_hours_list.append(total_hours)

        is_gap = df[col_name].isna()
        missing_hours = int(is_gap.sum())
        missing_hours_list.append(missing_hours)

        print(f'Número de horas (rejilla) para {estacion}: {total_hours}')
        print(f'Horas missing (NaN) para {estacion}: {missing_hours}')

        # Segmentos consecutivos de NaN
        grp = is_gap.ne(is_gap.shift()).cumsum()

        gap_sizes = []
        gap_starts = []

        for _, g in is_gap.groupby(grp):
            if g.iloc[0]:  # grupo de NaN
                gap_sizes.append(len(g))
                gap_starts.append(g.index[0])

        gap_count = len(gap_sizes)
        gap_count_list.append(gap_count)

        print(f'Número de gaps para {estacion}: {gap_count}')

        if gap_sizes:
            mean_gap = float(np.mean(gap_sizes))
            min_gap = float(np.min(gap_sizes))
            max_gap = float(np.max(gap_sizes))
        else:
            mean_gap = 0.0
            min_gap = 0.0
            max_gap = 0.0

        # Fragmentación
        fragmentation = (gap_count / missing_hours) if missing_hours else 0.0

        # Distancia media entre gaps (en horas) usando inicios de gaps
        if len(gap_starts) >= 2:
            spacings = (pd.Series(gap_starts).diff().dropna() / pd.Timedelta(hours=1)).astype(float)
            mean_spacing = float(spacings.mean())
        else:
            mean_spacing = 0.0

        # ---- SCORE ----
        missing_pct = (missing_hours / total_hours) if total_hours else 0.0

        if missing_hours > 0 and gap_sizes:
            max_gap_for_score = float(np.max(gap_sizes))
            longest_share = max_gap_for_score / missing_hours  # 0..1

            p = np.array(gap_sizes, dtype=float) / missing_hours
            hhi = float(np.sum(p**2))  # 0..1
        else:
            longest_share = 0.0
            hhi = 0.0

        score = 0.7 * missing_pct + 0.2 * longest_share + 0.1 * hhi

        print(f'Gap medio para {estacion}: {mean_gap:.2f} horas')
        print(f'Gap mínimo para {estacion}: {min_gap:.2f} horas')
        print(f'Gap máximo para {estacion}: {max_gap:.2f} horas')
        print(f'Fragmentación (gaps/missing) para {estacion}: {fragmentation:.3f}')
        print(f'Distancia media entre gaps para {estacion}: {mean_spacing:.2f} horas')
        print(f'Missing % para {estacion}: {missing_pct:.3f}')
        print(f'Longest share para {estacion}: {longest_share:.3f}')
        print(f'HHI para {estacion}: {hhi:.3f}')
        print(f'Score para {estacion}: {score:.3f}')

        mean_gap_list.append(mean_gap)
        min_gap_list.append(min_gap)
        max_gap_list.append(max_gap)
        fragmentation_list.append(fragmentation)
        mean_spacing_list.append(mean_spacing)

        missing_pct_list.append(missing_pct)
        longest_share_list.append(longest_share)
        hhi_list.append(hhi)
        score_list.append(score)

    return {
        'total_hours': total_hours_list,
        'missing_hours': missing_hours_list,
        'gap_count': gap_count_list,
        'mean_gap': mean_gap_list,
        'min_gap': min_gap_list,
        'max_gap': max_gap_list,
        'fragmentation': fragmentation_list,
        'mean_spacing': mean_spacing_list,
        'missing_pct': missing_pct_list,
        'longest_share': longest_share_list,
        'hhi': hhi_list,
        'score': score_list
    }


def compute_basic_statistics(
    datasets: List[pd.DataFrame],
    station_names: List[str],
    col_name: str = "CO media horaria",
    start_date: Optional[pd.Timestamp] = None,
    end_date: Optional[pd.Timestamp] = None
) -> pd.DataFrame:
    """
    Compute basic descriptive statistics for each dataset.

    Parameters
    ----------
    datasets : List[pd.DataFrame]
        List of DataFrames to analyze.
    station_names : List[str]
        List of station names.
    col_name : str
        Column to analyze.
    start_date : pd.Timestamp, optional
        Start date for filtering (inclusive).
    end_date : pd.Timestamp, optional
        End date for filtering (inclusive).

    Returns
    -------
    pd.DataFrame
        DataFrame with statistics per station.
    """
    results = []

    for df, estacion in zip(datasets, station_names):
        # Apply date filter
        df = _filter_by_date_range(df, start_date, end_date)

        data = df[col_name].dropna()
        n_samples = len(data)

        if n_samples == 0:
            results.append({
                'estacion': estacion,
                'n_samples': 0,
                'mean': np.nan,
                'median': np.nan,
                'std': np.nan,
                'min': np.nan,
                'max': np.nan,
                'skewness': np.nan,
                'kurtosis': np.nan
            })
            continue

        # Calculate statistics
        mean_val = data.mean()
        median_val = data.median()
        std_val = data.std()
        min_val = data.min()
        max_val = data.max()
        skewness = data.skew()
        kurtosis = data.kurtosis()

        results.append({
            'estacion': estacion,
            'n_samples': n_samples,
            'mean': round(mean_val, 4),
            'median': round(median_val, 4),
            'std': round(std_val, 4),
            'min': round(min_val, 4),
            'max': round(max_val, 4),
            'skewness': round(skewness, 4),
            'kurtosis': round(kurtosis, 4)
        })

    return pd.DataFrame(results)


def compute_outlier_statistics(
    datasets: List[pd.DataFrame],
    station_names: List[str],
    col_name: str = "CO media horaria",
    iqr_multiplier: float = 1.5,
    start_date: Optional[pd.Timestamp] = None,
    end_date: Optional[pd.Timestamp] = None
) -> pd.DataFrame:
    """
    Compute outlier statistics using IQR method along with basic descriptive statistics.

    This function replicates the original notebook logic from cell 12, computing:
    - Basic statistics: N, mean, median, std, skewness, kurtosis
    - Outlier detection using IQR method
    - Outlier ranges (min/max for both lower and upper outliers)

    Parameters
    ----------
    datasets : List[pd.DataFrame]
        List of DataFrames to analyze.
    station_names : List[str]
        List of station names.
    col_name : str
        Column to analyze.
    iqr_multiplier : float
        Multiplier for IQR bounds (default: 1.5).
    start_date : pd.Timestamp, optional
        Start date for filtering (inclusive).
    end_date : pd.Timestamp, optional
        End date for filtering (inclusive).

    Returns
    -------
    pd.DataFrame
        DataFrame with columns: Estación, N, Media, Mediana, Std, Simetría, Curtosis,
        Total Outliers, Outlier %, Min outlier lower, Max outlier lower,
        Min outlier upper, Max outlier upper
    """
    # Lists to store results (matching original code structure)
    station_names_list = []
    n_samples_list = []
    mean_list = []
    median_list = []
    std_list = []
    skewness_list = []
    kurtosis_list = []
    total_outliers_list = []
    outlier_percentage_list = []
    mins_outliers_lower_list = []
    max_outliers_lower_list = []
    mins_outliers_upper_list = []
    max_outliers_upper_list = []

    for df, estacion in zip(datasets, station_names):
        # Apply date filter
        df = _filter_by_date_range(df, start_date, end_date)

        # Extraer la columna y eliminar NaN
        data = df[col_name].dropna()
        n_samples = len(data)

        if n_samples == 0:
            station_names_list.append(estacion)
            n_samples_list.append(0)
            mean_list.append(np.nan)
            median_list.append(np.nan)
            std_list.append(np.nan)
            skewness_list.append(np.nan)
            kurtosis_list.append(np.nan)
            total_outliers_list.append(0)
            outlier_percentage_list.append(np.nan)
            mins_outliers_lower_list.append("N/A")
            max_outliers_lower_list.append("N/A")
            mins_outliers_upper_list.append("N/A")
            max_outliers_upper_list.append("N/A")
            continue

        # Calcular Q1, Q3 e IQR
        Q1 = np.percentile(data, 25)
        Q3 = np.percentile(data, 75)
        IQR = Q3 - Q1
        lower_bound = Q1 - iqr_multiplier * IQR
        upper_bound = Q3 + iqr_multiplier * IQR

        # Detectar outliers por debajo y por encima
        outliers_lower = data[data < lower_bound]
        outliers_upper = data[data > upper_bound]

        num_lower = len(outliers_lower)
        num_upper = len(outliers_upper)

        total_outliers = num_lower + num_upper
        outlier_percentage = (total_outliers / n_samples * 100) if n_samples > 0 else np.nan

        # Calcular el rango de los outliers, si existen
        if num_lower > 0:
            range_lower = (outliers_lower.min(), outliers_lower.max())
        else:
            range_lower = ("N/A", "N/A")

        if num_upper > 0:
            range_upper = (outliers_upper.min(), outliers_upper.max())
        else:
            range_upper = ("N/A", "N/A")

        # Calcular estadísticos básicos
        mean_val = data.mean()
        median_val = data.median()
        std_val = data.std()
        skew_val = data.skew()
        kurt_val = data.kurt()  # Curtosis de Fisher (0 para la normal)

        # Almacenar los resultados
        station_names_list.append(estacion)
        n_samples_list.append(n_samples)
        mean_list.append(mean_val)
        median_list.append(median_val)
        std_list.append(std_val)
        skewness_list.append(skew_val)
        kurtosis_list.append(kurt_val)
        total_outliers_list.append(total_outliers)
        outlier_percentage_list.append(outlier_percentage)
        mins_outliers_lower_list.append(range_lower[0])
        max_outliers_lower_list.append(range_lower[1])
        mins_outliers_upper_list.append(range_upper[0])
        max_outliers_upper_list.append(range_upper[1])

    # Crear un DataFrame resumen con toda la información
    summary_df = pd.DataFrame({
        "Estación": station_names_list,
        "N": n_samples_list,
        "Media": mean_list,
        "Mediana": median_list,
        "Std": std_list,
        "Simetría": skewness_list,
        "Curtosis": kurtosis_list,
        "Total Outliers": total_outliers_list,
        "Outlier %": outlier_percentage_list,
        "Min outlier lower": mins_outliers_lower_list,
        "Max outlier lower": max_outliers_lower_list,
        "Min outlier upper": mins_outliers_upper_list,
        "Max outlier upper": max_outliers_upper_list
    })

    # Redondear a un decimal las columnas de tipo float
    float_cols = ["Media", "Mediana", "Std", "Simetría", "Curtosis", "Outlier %"]
    for col in float_cols:
        summary_df[col] = pd.to_numeric(summary_df[col], errors='coerce').round(1)

    # Round outlier range columns (handle "N/A" strings)
    range_cols = ["Min outlier lower", "Max outlier lower", "Min outlier upper", "Max outlier upper"]
    for col in range_cols:
        summary_df[col] = summary_df[col].apply(
            lambda x: round(x, 1) if isinstance(x, (int, float)) and not pd.isna(x) else x
        )

    return summary_df


def monthly_sample_counts(
    datasets: List[pd.DataFrame],
    station_names: List[str],
    col_name: str = "CO media horaria",
    start_date: Optional[pd.Timestamp] = None,
    end_date: Optional[pd.Timestamp] = None
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Count valid samples per month across all datasets.

    Parameters
    ----------
    datasets : List[pd.DataFrame]
        List of DataFrames.
    station_names : List[str]
        Station names.
    col_name : str
        Column to analyze.
    start_date : pd.Timestamp, optional
        Start date for filtering (inclusive).
    end_date : pd.Timestamp, optional
        End date for filtering (inclusive).

    Returns
    -------
    Tuple[pd.DataFrame, pd.Series]
        - DataFrame with monthly counts per station
        - Series with total counts per month
    """
    monthly_data = {}

    for df, estacion in zip(datasets, station_names):
        # Apply date filter
        df = _filter_by_date_range(df, start_date, end_date)

        valid = df[df[col_name].notna()]
        monthly_counts = valid.groupby(valid.index.to_period('M')).size()
        monthly_data[estacion] = monthly_counts

    # Create DataFrame
    monthly_df = pd.DataFrame(monthly_data)
    monthly_df = monthly_df.fillna(0).astype(int)

    # Total across all stations
    total_counts = monthly_df.sum(axis=1)

    return monthly_df, total_counts
