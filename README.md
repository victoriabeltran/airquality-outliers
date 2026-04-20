# airquality-outliers

**Outlier detection and data-quality assessment for low-cost air quality sensors.**

This repository provides
a reproducible pipeline to clean sensor time series, detect outliers with
several classical and ML-based methods, and score station data quality.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)

---

## Features

- **Data cleaning**: invalid-value removal, frozen-sensor detection, hourly reindexing.
- **Outlier detection methods**:
  - Modified Z-Score (robust, based on MAD)
  - IQR (Interquartile Range)
  - Hampel filter (rolling-window robust)
  - Isolation Forest (unsupervised ML)
  - Local Outlier Factor (density-based ML)
  - Prophet confidence interval + Isolation Forest on residuals
- **Quality statistics**: completeness, gap analysis, continuous/discontinuous
  segments, Q-factor station quality indicator.

## Installation

```bash
git clone https://github.com/<your-user>/airquality-outliers.git
cd airquality-outliers
pip install -r requirements.txt
pip install -e .   # install the package in editable mode (optional)
```

> **Python 3.10+ is required.** Prophet and sktime may need a C++ build
> toolchain on Windows — see their docs if installation fails.

## Quickstart

```python
from airquality import clean_dataframe, outliers_detection
from airquality.outlier_detection import build_ml_features, outliers_detection_iforest

# 1) Load and clean a station DataFrame (datetime index + "CO media horaria" column)
df_clean, metrics = clean_dataframe(df, col_name="CO media horaria")

# 2) Detect outliers with IQR (classical)
info, idx = outliers_detection(df_clean["CO media horaria"], "my_station", method="iqr")

# 3) Detect outliers with Isolation Forest (ML)
features = build_ml_features(df_clean)
summary, if_idx = outliers_detection_iforest(df_clean, "my_station", features=features, contamination=0.02)

print(f"IQR outliers: {len(idx)}, IsolationForest outliers: {len(if_idx)}")
```

The full pipeline — data statistics, time-variation plots, outlier detection
with all methods (IQR, Z-Score, Hampel, IF, LOF, Prophet), and analysis — is
in [`examples/quickstart.py`](examples/quickstart.py).

## Repository structure

```
airquality-outliers/
├── src/airquality/         Python package (importable modules)
│   ├── outlier_detection.py
│   ├── data_cleaning.py
│   └── data_statistics.py
├── notebooks/              Jupyter notebooks reproducing the paper analysis
├── examples/               Minimal runnable scripts
├── data/sample/            Small sample dataset for quick testing
├── docs/                   Methodology notes and figures
├── requirements.txt        Pinned dependencies
├── CITATION.cff            How to cite this software
└── LICENSE                 MIT License
```

## Data availability

A small anonymised sample (one station, one month of CO measurements) is
provided in `data/sample/` for testing purposes. 

## Methodology

See [`docs/methodology.md`](docs/methodology.md) for a concise description of
the outlier-detection methods, their parameters, and the comparison results
that guided the choice of **Prophet CI + Isolation Forest (c=0.02)** as the
recommended sensor-error detector.



## License

This software is released under the [MIT License](LICENSE). You are free to
use, modify, and redistribute it, including for commercial purposes, provided
that the copyright notice is retained.

## Funding

This work was supported by the grant **PID2023-148104OB-C42**, funded by MICIU/
AEI/10.13039/501100011033 and by ERDF/EU.

## Contact

- Victoria Beltrán — Universidad Politécnica de Cartagena
- Issues and questions: please use the
  [GitHub issue tracker](https://github.com/<your-user>/airquality-outliers/issues).
