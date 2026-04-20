# Notebooks

## `01_demo_analysis.ipynb` (to be added)

A clean, self-contained reproduction of the paper's key results using the
sample data in `data/sample/`. Runs end-to-end in under 2 minutes.

Sections:

1. Load and inspect one station.
2. Clean invalid and frozen sensor values (`clean_dataframe`).
3. Compute data-quality statistics (`data_statistics` module).
4. Detect outliers with the recommended method (Prophet CI + IF, c=0.02).
5. Plot the time series with outliers highlighted.

> **TODO**: export a cleaned version of `polution-data-analysis-v2.3.ipynb`
> (from the parent research workspace) with all absolute paths replaced by
> relative ones to `data/sample/`, all duplicate cells removed, and all
> outputs cleared before commit.
