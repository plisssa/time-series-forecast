# Прогноз временного ряда на 1000 шагов

![python](https://img.shields.io/badge/python-3.12-2f6fa8)
![R](https://img.shields.io/badge/R_(folds_1--4)-0.665-d9772b)
![naive](https://img.shields.io/badge/naive-1.000-8a8f98)
![horizon](https://img.shields.io/badge/horizon-1000_steps-2a9d8f)
![candidates](https://img.shields.io/badge/candidates-35-2f6fa8)

По 50 000 наблюдениям `t, y` прогнозируем следующие 1000 значений одним блоком, без подсмотра фактов внутри блока. Ряд почти как случайное блуждание: ETS и ARIMA на таком горизонте не лучше прогноза последним значением. Но на горизонтах 200–1000 шагов уровень частично возвращается к недавнему среднему, и этот возврат ловит ансамбль нейросети и ближайших соседей.

![Walk-forward бэктест на пяти отсечках](figures/backtest.gif)

*Пять отсечек: модель видит только прошлое (серое), прогнозирует 1000 шагов (оранжевое), затем открывается факт (синее). R в заголовке — ошибка модели относительно naive на уже открытой части.*

## Результат

Метрика — ошибка относительно прогноза последним значением:

$$R = \frac{\mathrm{MAE}}{\mathrm{MAE}_{\text{naive}}}, \qquad \mathrm{MAE}_{\text{naive}} = \frac{1}{H}\sum_{h=1}^{H} \lvert y(T+h) - y(T) \rvert$$

| Модель | R, отсечки 1–4 | SD | R, отсечка 5 |
|---|---|---|---|
| **MLP L + kNN L, усиление ×1,6** (итог) | **0,665** | 0,196 | 0,624 |
| MLP L (5 сетей, лаги уровня) | 0,702 | 0,175 | 0,710 |
| kNN L (1000 соседей) | 0,741 | 0,104 | 0,788 |
| Ridge L | 0,806 | 0,130 | 0,986 |
| Holt (лучшая классическая) | 0,972 | 0,142 | 1,128 |
| Naive | 1,000 | 0 | 1,000 |

Модель выбрана во втором раунде поиска, после первого просмотра отсечки 49 000, поэтому для неё пятая отсечка — дополнительная валидация, а не независимый тест. Полная таблица — `results/summary.csv`, прогнозы всех моделей — `validation_predictions.csv`.

<details>
<summary><b>R всех кандидатов по отсечкам</b></summary>

![R по отсечкам](figures/models_R.png)

</details>

## Как устроено решение

```mermaid
flowchart LR
    A["train.csv<br/>50 000 точек"] --> B["Признаки в точке T<br/>y(T) − y(T − L), L = 1…1000"]
    B --> C["MLP<br/>5 сетей, 17 горизонтов"]
    B --> D["kNN<br/>1000 похожих состояний"]
    C --> E["Среднее приращение ŷ"]
    D --> E
    E --> F["y(T) + 1,6 · (ŷ − y(T))"]
    F --> G["predictions.csv<br/>1000 шагов"]
```

Модели прогнозируют не уровень, а приращение `y(T+h) − y(T)` на сетке из 17 горизонтов; промежуточные шаги — линейная интерполяция. Все модели занижают величину возврата (регуляризация и усреднение сжимают прогноз к нулю), поэтому приращение усиливается в 1,6 раза; коэффициент подобран только по отсечкам 1–4.

### Валидация

```mermaid
gantt
    dateFormat X
    axisFormat %s
    section Отсечка 1
    обучение 1…45 000 :done, 0, 45000
    прогноз          :active, 45000, 46000
    section Отсечка 2
    обучение 1…46 000 :done, 0, 46000
    прогноз          :active, 46000, 47000
    section Отсечка 3
    обучение 1…47 000 :done, 0, 47000
    прогноз          :active, 47000, 48000
    section Отсечка 4
    обучение 1…48 000 :done, 0, 48000
    прогноз          :active, 48000, 49000
    section Отсечка 5
    обучение 1…49 000 :done, 0, 49000
    проверка         :crit, 49000, 50000
    section Финал
    обучение 1…50 000 :done, 0, 50000
    закрытый прогноз :crit, 50000, 51000
```

Каждый кандидат обучается заново на каждой отсечке (`research.backtest`), метрики считаются функцией `score` из `evaluate.py`, выбор — минимальное среднее R отсечек 1–4 (`research.compare`, результат в `results/selection.json`). Признаки строятся только по прошлому; `selfcheck.py` проверяет, что изменение будущего не меняет ни одного признака.

## Что показало исследование

- **Тренда и сезонности нет.** Перебор периодов 2…1000 не нашёл ни одного значимого; ADF и KPSS — единичный корень в уровне.
- **Возврат к уровню на средних горизонтах.** Отношение дисперсий VR = 0,77 при h = 100 и 1,02 при h = 1000. Именно отсюда выигрыш ML: на шагах 201–1000 ошибка ниже naive на 27–45%.
- **Классика ≈ naive.** У SES α = 0,93, ARIMA(2,1,2) сводится к ARIMA(0,1,1), Holt совпадает с drift.
- **Лучшие признаки — только лаги уровня.** Скользящие средние и волатильность добавляют шум у всех пяти семейств.
- **Скачки уровня привязаны к циклу.** 140 скачков, почти все в одной фазе цикла ≈ 374,7 шага, но их знак непредсказуем.

<details>
<summary><b>Ошибка по горизонту</b></summary>

![MAE по горизонту](figures/horizon.png)

</details>

<details>
<summary><b>Ablation признаков</b></summary>

![Ablation](figures/ablation.png)

</details>

<details>
<summary><b>Аномалии и режимы волатильности</b></summary>

![Аномалии](figures/anomalies.png)

</details>

<details>
<summary><b>Итоговый прогноз с интервалами</b></summary>

![Итоговый прогноз](figures/final_forecast.png)

</details>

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

<details>
<summary><b>Исследование целиком (около 9 минут, seed фиксированы)</b></summary>

```bash
.venv/bin/python -m research.audit                        # паспорт данных и структура
.venv/bin/python -m research.backtest --group baseline    # baseline и сглаживание
.venv/bin/python -m research.backtest --group classical   # ETS, Holt, Theta, ARIMA
.venv/bin/python -m research.backtest --group ml          # ML, стратегии, ablation
.venv/bin/python -m research.diagnostics                  # остатки классических моделей
.venv/bin/python -m research.compare                      # ансамбли, калибровка, выбор
.venv/bin/python -m research.anomalies                    # аномалии и режимы
.venv/bin/python -m research.uncertainty                  # интервалы
.venv/bin/python -m research.animation                    # анимация для README
.venv/bin/python selfcheck.py                             # причинность, формат, повтор, evaluate.py
```

Все скрипты принимают `--train` (по умолчанию `data/train.csv`).

</details>

<details>
<summary><b>Состав репозитория</b></summary>

| Путь | Назначение |
|---|---|
| `solution.py` | итоговый прогноз: `--train`, `--output`, `--horizon` |
| `models.py` | все кандидаты: baseline, ETS/ARIMA/Theta, ML, ансамбли, усиление |
| `features.py` | причинные признаки и стратегии multi-output / direct / recursive |
| `validation.py` | пять отсечек expanding window и метрики через `evaluate.py` |
| `research/` | этапы исследования |
| `selfcheck.py` | проверки: причинность признаков, формат, повторяемость, пять отсечек |
| `predictions.csv` | прогноз `t, y_pred` для `t = 50001…51000` |
| `validation_predictions.csv` | прогнозы всех моделей на отсечках: `model, origin, t, y_true, y_pred` |
| `results/`, `figures/` | таблицы и графики исследования |
| `evaluate.py`, `baseline_example.py` | файлы курса без изменений |

</details>
