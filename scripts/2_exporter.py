import argparse
import json
import time
from pathlib import Path
from prometheus_client import Gauge, start_http_server


def main(metrics_file: str, port: int) -> None:
    f1_gauge = Gauge(
        "model_f1_score",
        "F1-score for class bad",
        ["model_version", "dataset_state"],
    )
    gap_gauge = Gauge(
        "model_f1_gap_sex",
        "Absolute F1 gap between male and female for class bad",
        ["model_version", "dataset_state"],
    )

    start_http_server(port)
    print(f"Prometheus exporter запущен на http://0.0.0.0:{port}/metrics")

    path = Path(metrics_file)
    while True:
        data = json.loads(path.read_text(encoding="utf-8"))
        version = data["model_version"]
        for state in ("reference", "drifted"):
            f1_gauge.labels(model_version=version, dataset_state=state).set(
                data[state]["f1_bad"]
            )
            gap_gauge.labels(model_version=version, dataset_state=state).set(
                data[state]["f1_gap_sex"]
            )
        time.sleep(15)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics-file", default="artifacts/metrics.json")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    main(args.metrics_file, args.port)