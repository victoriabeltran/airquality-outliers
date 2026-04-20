# Sample data

This folder contains a **small sample** of the dataset used in the
accompanying publication, intended for quick testing of the pipeline.

## Expected file

- `station_example.json` — one station, serveral months of CO hourly measurements. 

### Schema

| Column              | Type      | Description                                  |
|---------------------|-----------|----------------------------------------------|
| `timestamp`         | datetime  | Hourly timestamp, ISO 8601 (UTC).            |
| `CO media horaria`  | float     | Hourly mean CO concentration (mg/m³).        |

Example:

```csv
timestamp,CO media horaria
2023-04-05 00:00:00,0.32
2023-04-05 01:00:00,0.28
2023-04-05 02:00:00,0.25
...
```

