"""
Full analysis pipeline for air quality outlier detection.

Loads station data, cleans it, computes statistics, generates time-variation
plots, runs outlier detection (classical + ML), and analyses the results.

Reproduces the key sections of the research notebook:
  1. DATA STATISTICS
  2. TIME VARIATION PLOTS
  3. OUTLIER DETECTION
  4. OUTLIER DETECTION ANALYSIS (up to "Temporal comparison")

Run from the repository root:

    python examples/quickstart.py
"""

import builtins
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from scipy import stats
from tabulate import tabulate

from airquality.data_cleaning import clean_datasets
from airquality.data_statistics import (
    compute_basic_statistics,
    filter_datasets_by_date,
    get_gap_statistics,
)
from airquality.outlier_detection import (
    build_ml_features,
    calculate_slot_outlier_rate,
    compare_methods_by_station,
    modif_z_score,
    outliers_detection,
    outliers_detection_hampel,
    outliers_detection_iforest,
    outliers_detection_lof,
    outliers_detection_prophet_combined,
    plot_methods_by_station,
)

# display() is IPython-only; provide a fallback for scripts
builtins.display = lambda x: print(
    x.to_string() if hasattr(x, "to_string") else str(x)
)


# ============================================================
# CONFIGURATION — adjust these paths and parameters
# ============================================================

SAMPLE_JSON = Path(__file__).resolve().parents[1] / "data" / "sample" / "station_example.json"

START_DATE = pd.Timestamp("2023-04-05 08:00:00")
END_DATE = None
VALUE_COL = "CO media horaria"


# ============================================================
# DATA LOADING
# ============================================================

def load_station_json(json_path):
    """Load a single station JSON file into a DataFrame."""
    raw = pd.read_json(json_path, typ="series")
    df = pd.DataFrame(raw.rows, columns=raw.cols)
    df["time"] = pd.to_datetime(df["time"], unit="ms")
    df.set_index(df.columns[0], inplace=True)
    df = df.asfreq("h")
    return df


def main() -> None:
    if not SAMPLE_JSON.exists():
        raise SystemExit(
            f"Sample file not found: {SAMPLE_JSON}\n"
            "Place a station JSON at data/sample/station_example.json "
            "(see data/sample/README.md for the expected format)."
        )

    print(f"Loading station data from {SAMPLE_JSON.name}...")
    station_name = SAMPLE_JSON.stem.replace("_", " ")
    proc_ds = [load_station_json(SAMPLE_JSON)]
    estaciones = [station_name]
    print(f"Loaded 1 station: {station_name}")

    # ============================================================
    # DATE FILTERING
    # ============================================================
    proc_ds = filter_datasets_by_date(proc_ds, start_date=START_DATE, end_date=END_DATE)

    # Remove empty datasets after filtering
    col = VALUE_COL
    proc_ds, estaciones = zip(*[
        (df, est)
        for df, est in zip(proc_ds, estaciones)
        if df is not None
        and len(df) > 0
        and (col in df.columns)
        and (df[col].notna().any())
    ])
    proc_ds = list(proc_ds)
    estaciones = list(estaciones)
    print(f"Stations after date filtering: {len(estaciones)}")

    # ============================================================
    # DATA CLEANING
    # ============================================================
    proc_ds_filtered, cleaning_results = clean_datasets(
        proc_ds,
        estaciones,
        col_name=VALUE_COL,
        invalid_threshold=6.0,
        verbose=True,
    )

    print("Cleaning summary:")
    print(tabulate(cleaning_results, headers="keys", tablefmt="grid", showindex=True))

    # Missing data percentage per station
    plt.figure(figsize=(10, 6))
    plt.bar(
        cleaning_results["estacion"],
        cleaning_results["pct_missing_final"],
        color="skyblue",
        edgecolor="black",
    )
    plt.xlabel("Station")
    plt.ylabel("Missing rows (%)")
    plt.title("Percentage of missing rows per station")
    plt.xticks(rotation=90)
    plt.ylim(0, 100)
    plt.tight_layout()
    plt.show()

    # Date range check
    rows = []
    for df, est in zip(proc_ds_filtered, estaciones):
        rows.append({
            "Station": est,
            "Start": df.index.min(),
            "End": df.index.max(),
            "Hours": len(df),
            "NaN": df[VALUE_COL].isna().sum(),
        })
    df_range = pd.DataFrame(rows)
    mode_start = df_range["Start"].mode()[0]
    mode_end = df_range["End"].mode()[0]
    df_range["Same range"] = (df_range["Start"] == mode_start) & (df_range["End"] == mode_end)
    print(f"\nMost common range: {mode_start} -> {mode_end}")
    print(f"Stations with that range: {df_range['Same range'].sum()}/{len(df_range)}\n")
    display(df_range)

    # ================================================================
    #  1. DATA STATISTICS
    # ================================================================

    # ---- Timeline of DataFrames (Gantt chart) ----
    station_segments = {}
    station_percentages = {}

    best_duration = pd.Timedelta(0)
    best_station = None
    best_period = None
    global_start = min(df.index.min() for df in proc_ds if not df.empty)

    for idx, df in enumerate(proc_ds):
        station_name = estaciones[idx]
        valid_df = df[df[VALUE_COL].notna()]

        rows_with_nan = df.isna().any(axis=1).sum()
        df_nanp = 100 * rows_with_nan / df.shape[0]
        station_percentages[station_name] = df_nanp

        if valid_df.empty:
            station_segments[station_name] = []
            continue

        timestamps = sorted(valid_df.index)
        segments = []
        current_start = timestamps[0]
        current_end = timestamps[0]

        for t in timestamps[1:]:
            if (t - current_end).total_seconds() == 3600:
                current_end = t
            else:
                segments.append((current_start, current_end))
                current_start = t
                current_end = t
        segments.append((current_start, current_end))

        station_segments[station_name] = segments

        longest_seg = max(
            segments, key=lambda seg: (seg[1] - seg[0]).total_seconds(), default=None
        )
        if longest_seg is not None:
            duration = longest_seg[1] - longest_seg[0]
            if duration > best_duration:
                best_duration = duration
                best_station = station_name
                best_period = longest_seg

    if best_period is not None:
        print(f"Station with the longest continuous period: {best_station}")
        print(f"Continuous period: from {best_period[0]} to {best_period[1]}")
        print(f"Duration: {best_duration}")
    else:
        print("No continuous period found in the DataFrames.")

    # Gantt chart of continuous segments per station
    fig, ax = plt.subplots(figsize=(12, len(estaciones) * 0.6))

    for i, station in enumerate(estaciones):
        segments = station_segments.get(station, [])
        station_nan_p = station_percentages.get(station)

        for seg in segments:
            start, end = seg
            start_num = mdates.date2num(start)
            end_num = mdates.date2num(end)
            duration_num = end_num - start_num
            ax.broken_barh([(start_num, duration_num)], (i - 0.4, 0.8), facecolors="skyblue")

        ax.text(
            mdates.date2num(pd.Timestamp(global_start)), i,
            f"{len(segments)} seg. {station_nan_p:.1f}% NaN",
            va="center", ha="left", fontsize=8, color="black",
        )

    ax.set_yticks(range(len(estaciones)))
    ax.set_yticklabels(estaciones)
    ax.xaxis_date()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    plt.xlabel("Date")
    plt.title("Continuous periods (Gantt) per station")
    plt.tight_layout()
    plt.show()

    # ---- Gap statistics ----
    print(f"\nComputing statistics for period: {START_DATE} - {END_DATE}")

    gap_stats = get_gap_statistics(
        proc_ds_filtered, estaciones,
        col_name=VALUE_COL,
        start_date=START_DATE, end_date=END_DATE,
    )

    gap_df = pd.DataFrame({
        "Station": estaciones,
        "Total hours": gap_stats["total_hours"],
        "Missing hours": gap_stats["missing_hours"],
        "Gap count": gap_stats["gap_count"],
        "Mean Gap (hours)": gap_stats["mean_gap"],
        "Min Gap (hours)": gap_stats["min_gap"],
        "Max Gap (hours)": gap_stats["max_gap"],
        "Fragmentation (gaps/missing)": gap_stats["fragmentation"],
        "Mean gap spacing (h)": gap_stats["mean_spacing"],
        "Missing %": gap_stats["missing_pct"],
        "Longest share": gap_stats["longest_share"],
        "HHI": gap_stats["hhi"],
        "Score": gap_stats["score"],
    }).set_index("Station")

    print("Gap statistics per station (NaN segments):")
    gap_df_print = gap_df.copy()
    dec_cols_2 = ["Mean Gap (hours)", "Min Gap (hours)", "Max Gap (hours)", "Mean gap spacing (h)"]
    dec_cols_3 = ["Fragmentation (gaps/missing)", "Missing %", "Longest share", "HHI", "Score"]
    for c in dec_cols_2:
        if c in gap_df_print.columns:
            gap_df_print[c] = gap_df_print[c].map(lambda v: f"{v:.2f}")
    for c in dec_cols_3:
        if c in gap_df_print.columns:
            gap_df_print[c] = gap_df_print[c].map(lambda v: f"{v:.3f}")
    print(tabulate(gap_df_print, headers="keys", tablefmt="grid", showindex=True))

    # Bar chart: min / mean / max gap per station
    x = np.arange(len(gap_df))
    width = 0.22

    fig, ax = plt.subplots(figsize=(16, 8))
    ax.bar(x - width, gap_df["Min Gap (hours)"], width, label="Shortest gap")
    ax.bar(x, gap_df["Mean Gap (hours)"], width, label="Mean gap")
    ax.bar(x + width, gap_df["Max Gap (hours)"], width, label="Longest gap")
    ax.set_xlabel("Station")
    ax.set_xticks(x)
    ax.set_xticklabels(gap_df.index, rotation=90)
    ax.set_ylabel("Hours")
    ax.set_title(f"Gap statistics ({START_DATE.strftime('%Y-%m-%d')})")
    ax.legend()

    group_tops = np.maximum.reduce([
        gap_df["Min Gap (hours)"].to_numpy(),
        gap_df["Mean Gap (hours)"].to_numpy(),
        gap_df["Max Gap (hours)"].to_numpy(),
    ])
    y_pad = max(0.5, 0.02 * float(np.nanmax(group_tops) if len(group_tops) else 1.0))

    for i, est in enumerate(gap_df.index):
        frag = gap_df.loc[est, "Fragmentation (gaps/missing)"]
        spacing = gap_df.loc[est, "Mean gap spacing (h)"]
        score_val = gap_df.loc[est, "Score"]
        txt = f"score={score_val:.3f}\nfrag={frag:.3f}\ndist={spacing:.2f}h"
        ax.text(
            x[i], group_tops[i] + y_pad, txt,
            ha="center", va="bottom", rotation=90, rotation_mode="anchor",
            fontsize=8, linespacing=1.0,
        )

    ax.set_ylim(0, float(np.nanmax(group_tops)) + 8 * y_pad)
    plt.tight_layout()
    plt.show()

    # ---- Descriptive statistics per station ----
    basic_stats = compute_basic_statistics(
        proc_ds_filtered, estaciones,
        col_name=VALUE_COL,
        start_date=START_DATE, end_date=END_DATE,
    )

    df_station_stats = cleaning_results[
        ["estacion", "pct_nan_inicial", "invalidos_bajo_umbral", "pct_invalidos",
         "congelados_marcados_nan", "pct_congelados", "nan_final", "pct_missing_final"]
    ].copy()

    df_station_stats = df_station_stats.merge(
        basic_stats.rename(columns={
            "n_samples": "N",
            "mean": "Mean",
            "median": "Median",
            "std": "Std",
            "skewness": "Skewness",
            "kurtosis": "Kurtosis",
        }),
        on="estacion",
        how="left",
    )

    col_order = [
        "estacion", "N", "Mean", "Median", "Std", "min", "max", "Skewness", "Kurtosis",
        "pct_nan_inicial", "invalidos_bajo_umbral", "pct_invalidos",
        "congelados_marcados_nan", "pct_congelados", "nan_final", "pct_missing_final",
    ]
    df_station_stats = df_station_stats[col_order]

    print("Station statistics (descriptive + cleaning):")
    print(tabulate(df_station_stats, headers="keys", tablefmt="grid", showindex=False))

    # ---- Histograms, Q-Q plots, boxplots ----
    def check_normality(df, name="Dataset"):
        data = df[VALUE_COL].dropna().to_numpy()
        mu, sigma = np.mean(data), np.std(data)

        fig, axes = plt.subplots(1, 3, figsize=(12, 4))

        axes[0].hist(data, bins=30, density=True, alpha=0.6, color="skyblue")
        xvals = np.linspace(min(data), max(data), 100)
        axes[0].plot(xvals, stats.norm.pdf(xvals, mu, sigma), "r", lw=2)
        axes[0].set_title("Histogram")

        sm.qqplot(data, line="s", ax=axes[1])
        axes[1].set_title("Q-Q plot")

        axes[2].boxplot(data, vert=False)
        axes[2].set_title("Boxplot")

        fig.suptitle(f"{name}", fontsize=14)
        plt.tight_layout()
        plt.show()

    for data, name in zip(proc_ds_filtered, estaciones):
        check_normality(data, name)

    # ---- All boxplots together ----
    all_data = []
    for df in proc_ds_filtered:
        data = df[VALUE_COL].dropna().values
        all_data.append(data)

    plt.figure(figsize=(12, 8))
    plt.boxplot(
        all_data,
        patch_artist=True,
        showfliers=False,
        boxprops=dict(facecolor="lightblue", color="blue"),
        medianprops=dict(color="red"),
        whiskerprops=dict(color="green"),
        capprops=dict(color="orange"),
    )

    plt.xticks(np.arange(1, len(estaciones) + 1), estaciones, rotation=90, ha="right")
    plt.title("Boxplots — CO hourly mean for all stations")
    plt.ylabel(VALUE_COL)
    plt.grid(axis="y", alpha=0.75)

    for i, data in enumerate(all_data):
        mean_value = np.mean(data)
        plt.scatter(i + 1, mean_value, color="black", marker="D", zorder=3)
        plt.text(
            i + 1, mean_value, f"{mean_value:.1f}",
            horizontalalignment="center", verticalalignment="bottom",
            color="black", fontweight="bold", fontsize=8,
        )

    plt.tight_layout()
    plt.show()

    # ---- Formal normality tests ----
    normality_rows = []

    for df, name in zip(proc_ds_filtered, estaciones):
        data = df[VALUE_COL].dropna().to_numpy()
        n = len(data)

        skew = float(stats.skew(data))
        kurt = float(stats.kurtosis(data))
        cv = np.std(data, ddof=1) / np.mean(data) if np.mean(data) != 0 else 0

        # Shapiro-Wilk (max 5000 samples)
        if n > 5000:
            rng = np.random.default_rng(42)
            sample = rng.choice(data, 5000, replace=False)
        else:
            sample = data
        sw_stat, sw_p = stats.shapiro(sample)

        # D'Agostino-Pearson
        try:
            da_stat, da_p = stats.normaltest(data)
        except Exception:
            da_stat, da_p = np.nan, np.nan

        # Anderson-Darling
        ad_result = stats.anderson(data, dist="norm")
        ad_stat = ad_result.statistic
        ad_cv5 = ad_result.critical_values[2]

        is_normal = "Yes" if (sw_p > 0.05 and da_p > 0.05 and ad_stat < ad_cv5) else "No"

        normality_rows.append({
            "Station": name,
            "N": n,
            "Skewness": round(skew, 3),
            "Kurtosis": round(kurt, 3),
            "CV": round(cv, 3),
            "Shapiro W": round(sw_stat, 5),
            "Shapiro p": f"{sw_p:.2e}",
            "D'Agost K2": round(da_stat, 2),
            "D'Agost p": f"{da_p:.2e}",
            "AD stat": round(ad_stat, 3),
            "AD cv5%": round(ad_cv5, 3),
            "Normal?": is_normal,
        })

    normality_df = pd.DataFrame(normality_rows)
    print("Formal Normality Tests (alpha=0.05):")
    print(tabulate(normality_df, headers="keys", tablefmt="grid", showindex=False))

    n_normal = sum(1 for r in normality_rows if r["Normal?"] == "Yes")
    print(f"Result: {n_normal}/{len(normality_rows)} stations pass all three normality tests.")
    print("All distributions are right-skewed and leptokurtic (heavy-tailed).")
    print("CO concentration data follows a contaminated normal distribution, not a true Gaussian.")

    # ================================================================
    #  2. TIME VARIATION PLOTS
    # ================================================================

    # ---- Hourly, weekday, monthly variation (single-station plots) ----
    for df, estacion in zip(proc_ds_filtered, estaciones):
        df_tv = df.copy()
        df_tv.index = pd.to_datetime(df_tv.index)
        df_tv["hour"] = df_tv.index.hour
        df_tv["weekday"] = df_tv.index.weekday
        df_tv["month"] = df_tv.index.month

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        sns.lineplot(data=df_tv, x="hour", y=VALUE_COL, errorbar="sd", ax=axes[0])
        axes[0].set_title("Mean CO per day hour")
        axes[0].set_xlabel("Hour")
        axes[0].set_ylabel("CO")
        axes[0].set_xticks(np.arange(0, 24, 2))
        axes[0].set_xlim(0, 23)
        axes[0].grid(True, axis="y", linestyle="--", linewidth=0.7, color="gray")

        sns.lineplot(data=df_tv, x="weekday", y=VALUE_COL, errorbar="sd", ax=axes[1])
        axes[1].set_title("Mean CO per weekday")
        axes[1].set_xlabel("Weekday")
        axes[1].set_ylabel("")
        axes[1].set_xticks(np.arange(7))
        axes[1].set_xticklabels(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
        axes[1].grid(True, axis="y", linestyle="--", linewidth=0.7, color="gray")

        sns.lineplot(data=df_tv, x="month", y=VALUE_COL, errorbar="sd", ax=axes[2])
        axes[2].set_title("Mean CO per month")
        axes[2].set_xlabel("Month")
        axes[2].set_ylabel("")
        axes[2].set_xticks(np.arange(1, 13))
        axes[2].set_xlim(1, 12)
        axes[2].set_xticklabels(
            ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]
        )
        axes[2].grid(True, axis="y", linestyle="--", linewidth=0.7, color="gray")

        plt.suptitle(f"Time Variation — {estacion}", fontsize=14)
        plt.tight_layout()
        plt.show()

    # ---- Hourly mean per weekday (compact layout) ----
    df = proc_ds_filtered[0]
    df = df.copy()
    df.index = pd.to_datetime(df.index)
    df["weekday"] = df.index.weekday
    df["hour"] = df.index.hour
    day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

    fig, axes = plt.subplots(1, 7, figsize=(20, 4), sharey=True)
    plt.subplots_adjust(wspace=0, hspace=0, top=0.85)

    for day in range(7):
        df_day = df[df["weekday"] == day]
        hourly_mean = df_day.groupby("hour")[VALUE_COL].mean().reindex(range(24))

        ax = axes[day]
        ax.plot(hourly_mean.index, hourly_mean.values, marker="o", linestyle="-")
        ax.set_title(day_names[day], y=1.0, pad=-14)
        ax.set_xlim(0, 23)
        ax.set_xticks(np.arange(0, 24, 6))

        if day % 2 == 1:
            ax.xaxis.tick_top()
            ax.xaxis.set_label_position("top")
        else:
            ax.xaxis.tick_bottom()
            ax.xaxis.set_label_position("bottom")

    plt.suptitle("Mean CO per hour for each weekday", fontsize=14, y=0.98)
    plt.show()

    # ================================================================
    #  3. OUTLIER DETECTION
    # ================================================================

    # ---- IQR ----
    df_IQR_list = []
    IQR_outliers_index_list = []
    for df, estacion in zip(proc_ds_filtered, estaciones):
        outliers_info, outliers_index = outliers_detection(
            df[VALUE_COL], estacion, method="iqr"
        )
        df_IQR_list.append(outliers_info)
        IQR_outliers_index_list.append(outliers_index)

    df_IQR = pd.concat(df_IQR_list, ignore_index=True)
    df_IQR[list(df_IQR.columns)[2:]] = df_IQR[list(df_IQR.columns)[2:]].round(1)
    display(df_IQR)

    # ---- Modified Z-Score ----
    df_zscore_list = []
    zscore_outliers_index_list = []
    for df, estacion in zip(proc_ds_filtered, estaciones):
        outliers_info, outliers_index = outliers_detection(
            df[VALUE_COL], estacion,
            method="modifiedzscore", modif_z_score=modif_z_score, threshold=3,
        )
        df_zscore_list.append(outliers_info)
        zscore_outliers_index_list.append(outliers_index)

    df_zscore = pd.concat(df_zscore_list, ignore_index=True)
    df_zscore[list(df_zscore.columns)[2:]] = df_zscore[list(df_zscore.columns)[2:]].round(1)
    display(df_zscore)

    # ---- Hampel filter (multiple window sizes) ----
    def run_hampel_detection(datasets, stations, window_size=24):
        """Run Hampel outlier detection keeping full filter details."""
        results = []
        for df, estacion in zip(datasets, stations):
            r = outliers_detection_hampel(
                df[VALUE_COL], estacion, window_size=window_size
            )
            results.append(r)
        return results

    hampel_results6 = run_hampel_detection(proc_ds_filtered, estaciones, 6)
    hampel_results12 = run_hampel_detection(proc_ds_filtered, estaciones, 12)
    hampel_results24 = run_hampel_detection(proc_ds_filtered, estaciones, 24)
    hampel_results48 = run_hampel_detection(proc_ds_filtered, estaciones, 48)
    hampel_results96 = run_hampel_detection(proc_ds_filtered, estaciones, 96)

    hampel_idx6 = [r["outlier_idx"] for r in hampel_results6]
    hampel_idx12 = [r["outlier_idx"] for r in hampel_results12]
    hampel_idx24 = [r["outlier_idx"] for r in hampel_results24]
    hampel_idx48 = [r["outlier_idx"] for r in hampel_results48]
    hampel_idx96 = [r["outlier_idx"] for r in hampel_results96]

    print(f"Hampel W=24 outlier indices: {len(hampel_idx24)}")

    # ---- IsolationForest & LOF: parameter sweep (exploratory) ----
    print("\n=== IsolationForest parameter sweep ===")

    features_list = []
    for df in proc_ds_filtered:
        features_list.append(build_ml_features(df))

    iforest_configs = [
        {"label": "IF cont=0.01", "contamination": 0.01, "use_knee_point": False},
        {"label": "IF cont=0.02", "contamination": 0.02, "use_knee_point": False},
        {"label": "IF cont=0.03", "contamination": 0.03, "use_knee_point": False},
        {"label": "IF cont=0.05", "contamination": 0.05, "use_knee_point": False},
        {"label": "IF knee-point", "contamination": 0.02, "use_knee_point": True},
    ]

    lof_configs = [
        {"label": "LOF k=20 auto", "n_neighbors": 20, "contamination": "auto", "use_knee_point": False},
        {"label": "LOF k=30 auto", "n_neighbors": 30, "contamination": "auto", "use_knee_point": False},
        {"label": "LOF k=50 auto", "n_neighbors": 50, "contamination": "auto", "use_knee_point": False},
        {"label": "LOF k=70 auto", "n_neighbors": 70, "contamination": "auto", "use_knee_point": False},
        {"label": "LOF k=50 c=0.02", "n_neighbors": 50, "contamination": 0.02, "use_knee_point": False},
        {"label": "LOF k=50 knee", "n_neighbors": 50, "contamination": "auto", "use_knee_point": True},
    ]

    def run_sweep(configs, method_fn, feats_list):
        """Run all configs and return a summary DataFrame."""
        rows = []
        for cfg in configs:
            label = cfg["label"]
            total_outliers = 0
            pcts = []
            global_max_val = -np.inf
            global_max_station = ""
            global_max_ts = None

            for i, (df, est) in enumerate(zip(proc_ds_filtered, estaciones)):
                kwargs = {k: v for k, v in cfg.items() if k != "label"}
                summary, idx = method_fn(df, est, features=feats_list[i], **kwargs)
                n = len(df)
                n_out = len(idx)
                total_outliers += n_out
                pcts.append(100 * n_out / n if n > 0 else 0.0)

                co_out = df[VALUE_COL].loc[df[VALUE_COL].index.intersection(idx)]
                if len(co_out) > 0 and co_out.max() > global_max_val:
                    global_max_val = co_out.max()
                    global_max_station = est
                    global_max_ts = co_out.idxmax()

            if global_max_ts is not None:
                iso = global_max_ts.isocalendar()
                ts_str = f"{global_max_ts.strftime('%d-%b %H:%M')} ({iso.year}-W{iso.week:02d})"
            else:
                ts_str = ""

            rows.append({
                "Config": label,
                "Total outliers": total_outliers,
                "Mean %": round(np.mean(pcts), 3),
                "Median %": round(np.median(pcts), 3),
                "Std %": round(np.std(pcts), 3),
                "Min % (est.)": round(np.min(pcts), 3),
                "Max % (est.)": round(np.max(pcts), 3),
                "Max CO detect.": round(global_max_val, 2) if np.isfinite(global_max_val) else np.nan,
                "Station (max)": global_max_station,
                "Timestamp (max)": ts_str,
            })
            print(f"  {label}: {total_outliers} total outliers, "
                  f"mean={np.mean(pcts):.2f}%, "
                  f"max CO={global_max_val:.1f} at {global_max_station}")

        return pd.DataFrame(rows)

    print("=== Evaluating IsolationForest configurations ===")
    df_if_sweep = run_sweep(iforest_configs, outliers_detection_iforest, features_list)

    print("\n=== Evaluating LOF configurations ===")
    df_lof_sweep = run_sweep(lof_configs, outliers_detection_lof, features_list)

    print("\n" + "=" * 70)
    print("ISOLATION FOREST — Configuration comparison")
    print("=" * 70)
    display(df_if_sweep)

    print("\n" + "=" * 70)
    print("LOCAL OUTLIER FACTOR (LOF) — Configuration comparison")
    print("=" * 70)
    display(df_lof_sweep)

    # ---- IF & LOF comparison table with time-slot analysis ----
    configs_comparison = [
        {"label": "IF c=0.02", "method": "if", "contamination": 0.02},
        {"label": "IF c=0.03", "method": "if", "contamination": 0.03},
        {"label": "IF c=0.05", "method": "if", "contamination": 0.05},
        {"label": "LOF k=20 auto", "method": "lof", "n_neighbors": 20, "contamination": "auto"},
        {"label": "LOF k=70 auto", "method": "lof", "n_neighbors": 70, "contamination": "auto"},
        {"label": "LOF k=20 c=0.02", "method": "lof", "n_neighbors": 20, "contamination": 0.02},
    ]

    slots = ["Noche", "Pico_Mañana", "Pico_Tarde", "Resto"]
    slot_labels = ["night_rate", "morning_peak_rate", "evening_peak_rate", "rest_rate"]

    comp_rows = []
    for cfg in configs_comparison:
        label = cfg["label"]
        method = cfg["method"]
        total_outliers = 0
        pcts = []
        slot_accum = {s: [] for s in slots}

        for i, (df, est) in enumerate(zip(proc_ds_filtered, estaciones)):
            if method == "if":
                _, idx = outliers_detection_iforest(
                    df, est, features=features_list[i], contamination=cfg["contamination"],
                )
            else:
                _, idx = outliers_detection_lof(
                    df, est, features=features_list[i],
                    n_neighbors=cfg["n_neighbors"], contamination=cfg["contamination"],
                )
            n = len(df)
            n_out = len(idx)
            total_outliers += n_out
            pcts.append(100 * n_out / n if n > 0 else 0.0)

            rates = calculate_slot_outlier_rate(idx, df[VALUE_COL])
            for s in slots:
                slot_accum[s].append(rates.get(s, 0.0))

        row = {
            "Config": label,
            "total_outliers": total_outliers,
            "Mean %": round(np.mean(pcts), 2),
            "Median %": round(np.median(pcts), 2),
            "Std %": round(np.std(pcts), 2),
        }
        for s, sl in zip(slots, slot_labels):
            row[sl] = round(np.mean(slot_accum[s]), 2)
        comp_rows.append(row)
        print(f"  {label}: {total_outliers} outliers, mean={np.mean(pcts):.2f}%")

    df_comparison = pd.DataFrame(comp_rows)
    display(df_comparison)

    # ---- ML Outlier Detection: IsolationForest + LOF (final parameters) ----
    IFOREST_CONTAMINATION = 0.02
    LOF_N_NEIGHBORS = 20
    LOF_CONTAMINATION = 0.02
    USE_KNEE_POINT = False

    iforest_outliers_index_list = []
    lof_outliers_index_list = []
    iforest_summary_list = []
    lof_summary_list = []

    for i, (df, estacion) in enumerate(zip(proc_ds_filtered, estaciones)):
        features = build_ml_features(df)

        if_summary, if_idx = outliers_detection_iforest(
            df, estacion, features=features,
            contamination=IFOREST_CONTAMINATION, use_knee_point=USE_KNEE_POINT,
        )
        iforest_outliers_index_list.append(if_idx)
        iforest_summary_list.append(if_summary)

        lof_summary, lof_idx = outliers_detection_lof(
            df, estacion, features=features,
            n_neighbors=LOF_N_NEIGHBORS, contamination=LOF_CONTAMINATION,
            use_knee_point=USE_KNEE_POINT,
        )
        lof_outliers_index_list.append(lof_idx)
        lof_summary_list.append(lof_summary)

        print(f"  [{i + 1}/{len(estaciones)}] {estacion}: "
              f"IForest={len(if_idx)} outliers, LOF={len(lof_idx)} outliers")

    df_iforest = pd.concat(iforest_summary_list, ignore_index=True)
    df_lof = pd.concat(lof_summary_list, ignore_index=True)

    print("\n=== IsolationForest — Summary ===")
    display(df_iforest)

    print("\n=== Local Outlier Factor (LOF) — Summary ===")
    display(df_lof)

    # ---- Prophet: confidence interval + IsolationForest on residuals ----
    PROPHET_COVERAGE = 0.95
    PROPHET_SEASONALITY_MODE = "additive"
    RESIDUAL_CONTAMINATION = 0.02

    prophet_ci_outliers_index_list = []
    prophet_iforest_outliers_index_list = []
    prophet_ci_summary_list = []
    prophet_iforest_summary_list = []

    for i, (df, estacion) in enumerate(zip(proc_ds_filtered, estaciones)):
        print(f"Processing station {i + 1}/{len(estaciones)}: {estacion}...", end=" ")
        try:
            result = outliers_detection_prophet_combined(
                df, estacion,
                coverage=PROPHET_COVERAGE,
                seasonality_mode=PROPHET_SEASONALITY_MODE,
                residual_contamination=RESIDUAL_CONTAMINATION,
                use_knee_point=USE_KNEE_POINT,
            )

            ci_summary, ci_idx = result["ci"]
            prophet_ci_outliers_index_list.append(ci_idx)
            prophet_ci_summary_list.append(ci_summary)

            resid_summary, resid_idx = result["iforest"]
            prophet_iforest_outliers_index_list.append(resid_idx)
            prophet_iforest_summary_list.append(resid_summary)

            print(f"OK (CI={len(ci_idx)}, IForest_resid={len(resid_idx)})")

        except Exception as e:
            print(f"ERROR: {e}")
            prophet_ci_outliers_index_list.append(pd.DatetimeIndex([]))
            prophet_iforest_outliers_index_list.append(pd.DatetimeIndex([]))
            prophet_ci_summary_list.append(pd.DataFrame([{
                "Estación": estacion, "N": len(df),
                "Total Outliers prophet_ci": 0, "Outlier % prophet_ci": 0.0,
                "Min outlier prophet_ci": None, "Max outlier prophet_ci": None,
            }]))
            prophet_iforest_summary_list.append(pd.DataFrame([{
                "Estación": estacion, "N": len(df),
                "Total Outliers prophet_iforest": 0, "Outlier % prophet_iforest": 0.0,
                "Min outlier prophet_iforest": None, "Max outlier prophet_iforest": None,
            }]))

    df_prophet_ci = pd.concat(prophet_ci_summary_list, ignore_index=True)
    df_prophet_iforest = pd.concat(prophet_iforest_summary_list, ignore_index=True)

    print("\n=== Prophet — 95% Confidence Interval — Summary ===")
    display(df_prophet_ci)

    print("\n=== Prophet + IsolationForest on residuals — Summary ===")
    display(df_prophet_iforest)

    # ================================================================
    #  4. OUTLIER DETECTION ANALYSIS (up to "Temporal comparison")
    # ================================================================

    # ---- Max CO value per station (reference for evaluating methods) ----
    max_rows = []
    for df, est in zip(proc_ds_filtered, estaciones):
        co = df[VALUE_COL].dropna()
        if len(co) == 0:
            continue
        idx_max = co.idxmax()
        iso = idx_max.isocalendar()
        max_rows.append({
            "Station": est,
            "Max CO": round(co.max(), 2),
            "Timestamp": idx_max.strftime("%d-%b %H:%M"),
            "ISO Week": f"{iso.year}-W{iso.week:02d}",
            "N samples": len(co),
        })

    df_max_co = pd.DataFrame(max_rows)
    print("=== Max CO value per station (clean data) ===")
    display(df_max_co)

    global_max = df_max_co.loc[df_max_co["Max CO"].idxmax()]
    print(f"\nGlobal max: {global_max['Max CO']} at {global_max['Station']}"
          f" ({global_max['Timestamp']}, {global_max['ISO Week']})")

    # ---- Weeks and stations with most/fewest outliers per method ----
    all_methods_analysis = [
        ("IsolationForest", iforest_outliers_index_list),
        ("LOF", lof_outliers_index_list),
    ]

    # Most outliers in a single week
    rows_worst = []
    for method_name, idx_list in all_methods_analysis:
        best_station = None
        best_week_label = "—"
        best_count = 0
        best_monday = None

        for est_i, idx in enumerate(idx_list):
            if len(idx) == 0:
                continue
            iso = idx.isocalendar()
            grouped = iso.groupby(["year", "week"]).size()
            if len(grouped) == 0:
                continue
            max_yw = grouped.idxmax()
            max_count = grouped.max()

            if max_count > best_count:
                best_count = int(max_count)
                best_week_label = f"{max_yw[0]}-W{max_yw[1]:02d}"
                best_monday = pd.Timestamp.fromisocalendar(max_yw[0], max_yw[1], 1)
                best_station = estaciones[est_i]

        rows_worst.append({
            "Method": method_name,
            "Station": best_station or "—",
            "ISO Week": best_week_label,
            "Monday": best_monday.strftime("%Y-%m-%d") if best_station else "—",
            "Outliers": best_count,
        })

    df_worst_week = pd.DataFrame(rows_worst)
    print("=== Week and station with MOST outliers per method ===")
    display(df_worst_week)

    # Fewest outliers in a single week
    rows_best = []
    for method_name, idx_list in all_methods_analysis:
        best_station = None
        best_week_label = "—"
        best_count = 0
        best_monday = None

        for est_i, idx in enumerate(idx_list):
            if len(idx) == 0:
                continue
            iso = idx.isocalendar()
            grouped = iso.groupby(["year", "week"]).size()
            if len(grouped) == 0:
                continue
            min_yw = grouped.idxmin()
            min_count = grouped.min()

            if best_count == 0 or min_count < best_count:
                best_count = int(min_count)
                best_week_label = f"{min_yw[0]}-W{min_yw[1]:02d}"
                best_monday = pd.Timestamp.fromisocalendar(min_yw[0], min_yw[1], 1)
                best_station = estaciones[est_i]

        rows_best.append({
            "Method": method_name,
            "Station": best_station or "—",
            "ISO Week": best_week_label,
            "Monday": best_monday.strftime("%Y-%m-%d") if best_station else "—",
            "Outliers": best_count,
        })

    df_best_week = pd.DataFrame(rows_best)
    print("=== Week and station with FEWEST outliers per method ===")
    display(df_best_week)

    # ---- Weekly plot per method: one station, one ISO week ----
    TARGET_STATION = estaciones[0]
    TARGET_YEAR = 2023
    TARGET_WEEK = 41

    est_idx = 0
    df_est = proc_ds_filtered[est_idx]
    co = df_est[VALUE_COL]

    iso_cal = co.index.isocalendar()
    week_mask = (iso_cal.year == TARGET_YEAR) & (iso_cal.week == TARGET_WEEK)
    co_week = co[week_mask.values].dropna()

    all_methods_plot = [
        ("IsolationForest", iforest_outliers_index_list),
        ("LOF", lof_outliers_index_list),
        ("Prophet CI", prophet_ci_outliers_index_list),
        ("Prophet+IF", prophet_iforest_outliers_index_list),
    ]

    for method_name, idx_list in all_methods_plot:
        outlier_idx = idx_list[est_idx]
        out_in_week = co_week.index.intersection(outlier_idx)

        fig, ax = plt.subplots(figsize=(14, 3.5))

        ax.plot(
            co_week.index, co_week.values,
            color="steelblue", linewidth=0.8, alpha=0.7, label="Avg. Hourly CO",
        )

        if len(out_in_week) > 0:
            ax.scatter(
                out_in_week, co_week.loc[out_in_week],
                color="red", s=24, zorder=5, label=f"Outlier ({len(out_in_week)})",
            )
            for ts in out_in_week:
                ax.annotate(
                    f"{ts.hour:02d}h",
                    xy=(ts, co_week.loc[ts]),
                    textcoords="offset points", xytext=(0, 8),
                    fontsize=6, color="red", ha="center",
                )

        ax.set_title(
            f"{method_name} — {TARGET_STATION} — {TARGET_YEAR}-W{TARGET_WEEK:02d}",
            fontsize=12, fontweight="bold",
        )
        ax.set_ylabel("CO (µg/m³)", fontsize=9)

        ax.xaxis.set_major_locator(mdates.DayLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("\n%a %d"))
        ax.xaxis.set_minor_locator(mdates.HourLocator(interval=3))
        ax.xaxis.set_minor_formatter(mdates.DateFormatter("%Hh"))
        ax.tick_params(axis="x", which="major", rotation=0, labelsize=9, pad=2)
        ax.tick_params(axis="x", which="minor", rotation=0, labelsize=7)

        ax.legend(fontsize=8, loc="upper right")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        plt.show()

    # ---- Outliers per week: one chart per method, one line per station ----
    all_week_year = set()
    for df_est in proc_ds_filtered:
        iso_cal = df_est.index.isocalendar()
        for y, w in zip(iso_cal.year, iso_cal.week):
            all_week_year.add((y, w))
    all_week_year = sorted(all_week_year)

    week_labels = []
    for y, w in all_week_year:
        monday = pd.Timestamp.fromisocalendar(y, w, 1)
        week_labels.append(f"W{w}\n{monday.strftime('%d-%m')}")

    x_weeks = np.arange(len(all_week_year))

    all_methods_weekly = [
        ("IQR", IQR_outliers_index_list),
        ("ZScore", zscore_outliers_index_list),
        ("Hampel W=6", hampel_idx6),
        ("Hampel W=12", hampel_idx12),
        ("Hampel W=24", hampel_idx24),
        ("Hampel W=48", hampel_idx48),
        ("Hampel W=96", hampel_idx96),
        ("IsolationForest", iforest_outliers_index_list),
        ("LOF", lof_outliers_index_list),
        ("Prophet CI", prophet_ci_outliers_index_list),
        ("Prophet+IForest", prophet_iforest_outliers_index_list),
    ]

    for method_name, idx_list in all_methods_weekly:
        fig, ax = plt.subplots(figsize=(16, 4))

        for est_i, (idx, estacion) in enumerate(zip(idx_list, estaciones)):
            counts = np.zeros(len(all_week_year), dtype=int)
            if len(idx) > 0:
                iso_cal = idx.isocalendar()
                grouped = iso_cal.groupby(["year", "week"]).size()
                for j, yw in enumerate(all_week_year):
                    counts[j] = grouped.get(yw, 0)

            ax.plot(x_weeks, counts, linewidth=0.9, alpha=0.7, label=estacion)

        ax.set_title(f"{method_name} — Outliers per week", fontsize=12, fontweight="bold")
        ax.set_ylabel("N outliers", fontsize=9)
        ax.set_xlabel("Week", fontsize=9)
        ax.set_xticks(x_weeks)
        ax.set_xticklabels(week_labels, fontsize=6, ha="center")
        ax.legend(fontsize=6, loc="upper left", ncol=4, framealpha=0.8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        plt.show()

    # ---- Comparative table per station: all methods ----
    all_methods_compare = {
        "IQR": IQR_outliers_index_list,
        "ZScore": zscore_outliers_index_list,
        "Hampel W=6": hampel_idx6,
        "Hampel W=12": hampel_idx12,
        "Hampel W=24": hampel_idx24,
        "Hampel W=48": hampel_idx48,
    }

    outlier_summary = compare_methods_by_station(
        methods=all_methods_compare,
        datasets=proc_ds_filtered,
        estaciones=estaciones,
    )

    summary_rows = []
    for i, (df, est) in enumerate(zip(proc_ds_filtered, estaciones)):
        n = len(df)
        row = {"Station": est}
        for method_name, idx_list in all_methods_compare.items():
            idx = idx_list[i]
            n_out = len(idx)
            row[f"{method_name}_no"] = n_out
        for method_name, idx_list in all_methods_compare.items():
            idx = idx_list[i]
            n_out = len(idx)
            row[f"{method_name}_%"] = round(100 * n_out / n, 2) if n > 0 else 0.0
        summary_rows.append(row)

    outlier_summary = pd.DataFrame(summary_rows)

    # Mean row
    mean_row = {"Station": "MEAN"}
    for method_name in all_methods_compare:
        mean_row[f"{method_name}_no"] = round(outlier_summary[f"{method_name}_no"].mean(), 1)
    for method_name in all_methods_compare:
        mean_row[f"{method_name}_%"] = round(outlier_summary[f"{method_name}_%"].mean(), 2)

    outlier_summary = pd.concat(
        [pd.DataFrame([mean_row]), outlier_summary], ignore_index=True
    )
    display(outlier_summary)

    # ---- Bar charts of outliers per method and station ----
    plot_methods_by_station(outlier_summary)

    print("\n=== Analysis complete ===")


if __name__ == "__main__":
    main()
