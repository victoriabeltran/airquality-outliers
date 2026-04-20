"""
airquality — Outlier detection and quality assessment for air quality sensor data.

Public API re-exports the main functions so users can do::

    from airquality import clean_dataframe, outliers_detection, prophet_ci_if_combined
"""

from .data_cleaning import clean_dataframe
from .data_statistics import _filter_by_date_range
from .outlier_detection import (
    modif_z_score,
    outliers_detection,
)

__version__ = "1.0.0"

__all__ = [
    "clean_dataframe",
    "modif_z_score",
    "outliers_detection",
    "__version__",
]
