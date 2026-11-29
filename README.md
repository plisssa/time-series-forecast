# Прогноз обезличенного ряда на 1000 шагов

По 50 000 наблюдениям `t, y` прогнозируем `t = 50001…51000` одним блоком. Модель выбрана по среднему `R = MAE / MAE_naive` на отсечках 45 000–48 000; отсечка 49 000 — отдельная проверка.

| Модель | R, отсечки 1–4 | SD | R, отсечка 5 |
|---|---|---|---|
| **MLP L** (итог: 5 сетей, лаги уровня, multi-output) | **0,735** | 0,167 | 0,788 |
| Ridge L | 0,806 | 0,130 | 0,986 |
| Theta (лучшая классическая) | 0,988 | 0,065 | 1,044 |
| Drift | 0,972 | 0,143 | 1,125 |
| Naive | 1,000 | 0 | 1,000 |


## Состав

| Путь | Назначение |
|---|---|
| `solution.py` | итоговый прогноз: `--train`, `--output`, `--horizon` |
| `models.py` | все кандидаты: baseline, ETS/ARIMA/Theta, ML, ансамбли |
| `features.py` | причинные признаки и стратегии multi-output / direct / recursive |
| `validation.py` | пять отсечек expanding window и метрики через `evaluate.py` |
| `research/` | этапы исследования (см. ниже) |
| `selfcheck.py` | проверки раздела 8 задания |
| `predictions.csv` | прогноз `t, y_pred` для `t = 50001…51000` |
| `validation_predictions.csv` | прогнозы всех моделей на отсечках: `model, origin, t, y_true, y_pred` |
| `results/`, `figures/` | таблицы и графики, на которых построен отчёт |
| `evaluate.py`, `baseline_example.py` | файлы курса без изменений |

## Запуск

Python 3.12, зависимости зафиксированы:

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Данные курса в репозиторий не входят: положите `train.csv` варианта 08 в `data/`.

Итоговый прогноз (около 5 с):

```bash
.venv/bin/python solution.py --train data/train.csv --output predictions.csv --horizon 1000
```

Исследование целиком (около 9 минут на Apple M-серии; seed фиксированы):

```bash
.venv/bin/python -m research.audit                        # этапы 1–2: паспорт и структура
.venv/bin/python -m research.backtest --group baseline    # этапы 3–4: baseline и сглаживание
.venv/bin/python -m research.backtest --group classical   # этап 5: ETS, Theta, ARIMA
.venv/bin/python -m research.backtest --group ml          # этап 6: ML и ablation
.venv/bin/python -m research.diagnostics                  # этап 5: остатки классических моделей
.venv/bin/python -m research.compare                      # ансамбли, выбор, устойчивость
.venv/bin/python -m research.anomalies                    # этапы 7–8: аномалии и режимы
.venv/bin/python -m research.uncertainty                  # этапы 8–9: интервалы
.venv/bin/python selfcheck.py                             # раздел 8: формат, повтор, evaluate.py
```

