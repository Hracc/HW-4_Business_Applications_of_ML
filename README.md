# HW-4: ML Monitoring (Credit Model)

Данный репозиторий является выполнением домашнего задания для учебы

Мониторинг модели `catboost_v1` (German Credit): расчёт метрик качества и fairness (`f1_bad`, `f1_gap_sex`), отчёт Evidently и связка Exporter → Prometheus → Alertmanager в Docker.

## Состав
- `notebooks/ml_monitoring.ipynb` — черновик с анализом датасетов сдвигов и мини-экспериментов;
- `scripts/` — подготовка данных и экспортёр метрик;
- `artifacts/` — модель `catboost_credit.cbm` и сохранённые метрики `metrics.json`;
- `monitoring/` — конфиг Prometheus и правила алертинга;

## Запуск
```bash
docker compose up -d --build
```
## Эндпоинты и UI

- Экспортёр метрик: `http://localhost:8000/metrics`
- Prometheus: `http://localhost:9090` (`/targets`, `/alerts`)
- Alertmanager: `http://localhost:9093`