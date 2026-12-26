from pathlib import Path
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

ref_df = pd.read_parquet("data/processed/reference.parquet")
drift_df = pd.read_parquet("data/processed/drifted.parquet")

Path("reports").mkdir(parents=True, exist_ok=True)
report = Report([DataDriftPreset()])
result = report.run(reference_data=ref_df, current_data=drift_df)
result.save_html("reports/drift_report.html")