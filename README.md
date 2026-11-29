# Прогноз обезличенного ряда на 1000 шагов

По 50 000 наблюдениям `t, y` прогнозируем `t = 50001…51000` одним блоком. Модель выбрана по среднему `R = MAE / MAE_naive` на отсечках 45 000–48 000; отсечка 49 000 — отдельная проверка.

| Модель | R, отсечки 1–4 | SD | R, отсечка 5 |
|---|---|---|---|
| **MLP L + kNN L, усиление ×1,6** (итог) | **0,665** | 0,196 | 0,624 |
| MLP L (5 сетей, лаги уровня) | 0,702 | 0,175 | 0,710 |
| kNN L (1000 соседей) | 0,741 | 0,104 | 0,788 |
| Ridge L | 0,806 | 0,130 | 0,986 |
| Holt (лучшая классическая) | 0,972 | 0,142 | 1,128 |
| Naive | 1,000 | 0 | 1,000 |

Модель выбрана во втором раунде поиска, после первого просмотра отсечки 49 000, поэтому для неё пятая отсечка — дополнительная валидация, а не независимый тест.


## Состав

| Путь | Назначение |
|---|---|
| `solution.py` | итоговый прогноз: `--train`, `--output`, `--horizon` |
| `models.py` | все кандидаты: baseline, ETS/ARIMA/Theta, ML, ансамбли, усиление |
| `features.py` | причинные признаки и стратегии multi-output / direct / recursive |
| `validation.py` | пять отсечек expanding window и метрики через `evaluate.py` |
| `research/` | этапы исследования (см. ниже) |
| `selfcheck.py` | проверки раздела 8 задания |
| `predictions.csv` | прогноз `t, y_pred` для `t = 50001…51000` |
| `validation_predictions.csv` | прогнозы всех моделей на отсечках: `model, origin, t, y_true, y_pred` |
| `results/`, `figures/` | таблицы и графики, на которых построен отчёт |
| `evaluate.py`, `baseline_example.py` | файлы курса без изменений |

## Как сравниваются и выбираются модели

Каждый кандидат обучается на `t = 1…cutoff` для отсечек 45 000, 46 000, 47 000, 48 000, 49 000 и прогнозирует следующие 1000 точек одним блоком (`research.backtest`). MAE, RMSE, MASE и R считаются функцией `score` из `evaluate.py`. `research.compare` добавляет ансамбли и варианты усиления приращения для пяти лучших, ранжирует кандидатов по среднему R отсечек 1–4 и записывает выбор в `results/selection.json`; пятая отсечка — отдельная проверка. `solution.py` переобучает выбранную модель на всех 50 000 точках.

## Запуск

Python 3.12, зависимости зафиксированы:

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Итоговый прогноз (около 6 с):

```bash
.venv/bin/python solution.py --train data/train.csv --output predictions.csv --horizon 1000
```

Исследование целиком (около 9 минут на Apple M-серии; seed фиксированы):

```bash
.venv/bin/python -m research.audit                        # этапы 1–2: паспорт и структура
.venv/bin/python -m research.backtest --group baseline    # этапы 3–4: baseline и сглаживание
.venv/bin/python -m research.backtest --group classical   # этап 5: ETS, Holt, Theta, ARIMA
.venv/bin/python -m research.backtest --group ml          # этап 6: ML, стратегии, ablation
.venv/bin/python -m research.diagnostics                  # этап 5: остатки классических моделей
.venv/bin/python -m research.compare                      # ансамбли, выбор, устойчивость
.venv/bin/python -m research.anomalies                    # этапы 7–8: аномалии и режимы
.venv/bin/python -m research.uncertainty                  # этапы 8–9: интервалы
.venv/bin/python selfcheck.py                             # раздел 8: причинность, формат, повтор, evaluate.py
```

