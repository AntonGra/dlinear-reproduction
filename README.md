# D2: DLinear

Групповой проект по курсу Deep Learning по статье
[Are Transformers Effective for Time Series Forecasting?](https://arxiv.org/abs/2205.13504)
(Zeng et al., AAAI 2023).

Команда: Горбенко Антон Русланович, Рыбалкин Максим Иванович.

На ETTh1 мы сравнили DLinear, FEDformer и Autoformer. В допуск попали 23 из
24 значений MSE и MAE из статьи. При этом DLinear не обошёл оба трансформера
на трёх горизонтах из четырёх с учётом разброса между запусками, как мы ожидали.

Затем мы дали всем моделям одинаковую историю. Для прогноза на месяц по
четырём дням данных средняя MSE у FEDformer составила 0,477, у DLinear 0,526.
С историей за месяц у FEDformer получилось 0,568, у DLinear 0,510.
У DLinear ошибка изменилась меньше, чем у обоих трансформеров.

[Отчёт](report/report.pdf) · [Результаты](RESULTS.md) ·
[Условия проекта](https://github.com/xufana/dl-knad-course/blob/main/project.md) ·
[Пререгистрация](PREREGISTRATION.md) · [Журнал решений](DECISIONS.md)

## Как собрать результаты без обучения

Команды выполняются из корня репозитория в отдельной среде Python 3.12.
Для пересчёта достаточно файлов из GitHub. Доступ к Colab, ClearML и GPU не нужен.

```sh
python -m pip install -r requirements-analysis.txt
python scripts/make_table.py --config configs/core.json
python scripts/check_core.py
python extension/summarize.py
python scripts/make_figures.py
```

| Что проверяем | Скрипт | Результат |
| --- | --- | --- |
| Статья и наши 36 запусков | `make_table.py` | [Сравнение с порогами](results/core_table.md), [отдельные сиды](results/core_runs.csv) |
| Выбор эпохи DLinear | `check_core.py` | [Test Loss в логах](results/epoch_choice.csv) |
| Неполный батч при размере 32, 128 и 512 | `check_core.py` | [MSE и MAE по всем окнам и после отсечения](results/drop_last.csv) |
| Ошибка по часам прогноза | `check_core.py` | [Сводка](results/steps.csv), [кривые по всем часам](results/mse_per_step.png) |
| Одинаковая длина истории | `summarize.py` | [24 комбинации](extension/window_table.csv), [график](extension/figures/windows.png), [кривые обучения и проверки](extension/README.md) |
| Рисунки 1 и 2 отчёта | `make_figures.py` | [Ошибка по часам](results/figures/per_step.pdf), [одинаковая история](results/figures/windows.pdf), то же в PNG |

В проверках ядра берём данные из [сводок 36 запусков](runs/core).
В `steps.csv` столбец `preceding_10` охватывает шаги от T−10 до T−1 включительно.
Последний шаг T вынесен отдельно. В `epoch_choice.csv` сравниваем Test Loss
на эпохе с минимумом валидационной ошибки и минимум за всё обучение.
Оба числа усреднены по батчам, затем по трём сидам. Минимум на тесте используем
только для диагностики. В основной таблице веса выбраны по валидации.

## Расширение

В [плане](extension/jobs.csv) 54 новых запуска. Ещё 18 результатов взяли из
ядра для горизонтов 96 и 720 часов. Итого 72 результата в сравнении окон
и 90 разных запусков во всей работе. [Команды обучения и версии](extension/README.md)
и [проверки на разных устройствах](extension/checks.md) приведены отдельно.
Прогоны № 46–51 считались в Colab через
[отдельный ноутбук](notebooks/extension_46_51_colab.ipynb).

Ядро заняло около 5 часов на T4. Для расширения до начала работы оценивали
время на одной T4 в 6–9 часов для трансформеров и ещё 20 минут для DLinear.
Фактически 34 запуска заняли 4,67 часа на T4, 8 запусков на RTX 4050 заняли
3,08 часа, а 12 на M4 Pro заняли 3,43 часа. Часть запусков шла параллельно.

## Отчёт

[report/report.pdf](report/report.pdf), исходник LaTeX лежит рядом. Собирается командой
`tectonic report.tex` в папке `report/`, рисунки берёт из `results/figures/`.

## Установка для пробного запуска

Пробный запуск проверен на macOS ARM64 с Python 3.9.6 и PyTorch 1.9.0.
`requirements-macos-arm64.lock` содержит версии и хеши пакетов для этой платформы.
Для ядра в Colab использовали [отдельный ноутбук](notebooks/core_colab.ipynb).

Авторский код подключён в `upstream/` как submodule, commit
`0c113668a3b88c4c4ee586b8c5ec3e539c4de5a6`. Исходники не менялись.

```sh
git clone --recurse-submodules https://github.com/AntonGra/dlinear-reproduction.git
cd dlinear-reproduction
python3.9 -m venv .venv
mkdir -p downloads tmp
TMPDIR="$PWD/tmp" .venv/bin/python -m pip --isolated download \
  --index-url https://pypi.org/simple --only-binary=:all: --require-hashes \
  --dest downloads -r requirements-macos-arm64.lock
TMPDIR="$PWD/tmp" .venv/bin/python -m pip --isolated install \
  --no-index --find-links downloads --only-binary=:all: --require-hashes \
  -r requirements-macos-arm64.lock
.venv/bin/python -m pip check
.venv/bin/python scripts/acquire.py data
```

Команды рассчитаны на новую копию проекта с установленным Python 3.9.
Если репозиторий уже скачан без submodule: `git submodule update --init upstream`.

ETTh1 загружается из [репозитория ETT](https://github.com/zhouhaoyi/ETDataset)
по фиксированному коммиту. Скрипт проверяет хеши из
[records/data-source.json](records/data-source.json) и сохраняет лицензию данных.

## Пробный запуск DLinear

```sh
.venv/bin/python -B scripts/run.py etth1-01
.venv/bin/python -B scripts/verify.py etth1-01
```

Для каждого запуска нужно новое имя. В `runs/etth1-01/` сохраняются лог,
команда, версии пакетов, время, checkpoint и прогнозы. `verify.py` пересчитывает
метрики по CSV и проверяет, что checkpoint воспроизводит сохранённые прогнозы.

[Конфигурация](configs/etth1-336-96.json) взята из первой команды авторского
`scripts/EXP-LongForecasting/Linear/etth1.sh`: seed 2021, batch size 32,
learning rate 0.005, максимум 10 эпох, early stopping с patience 3.
Для macOS установлен `num_workers=0` вместо 10. Обучение идёт на CPU
с двумя потоками; лимит процесса 15 минут.

В репозитории оставлены лог, версии окружения и проверка первого запуска.
Веса, прогнозы и датасет создаются локально, поэтому `verify.py` нужно вызывать
для своего запуска, а не для опубликованного `pilot-01`.

## Ядро воспроизведения

Сетка из [configs/core.json](configs/core.json): DLinear (окно 336), FEDformer и
Autoformer (окно 96) на ETTh1, горизонты 96, 192, 336, 720, сиды 2021, 2022, 2023,
всего 36 обучений. Настройки взяты из авторских скриптов, источник указан в конфиге.
Считается в Google Colab на T4: Autoformer в авторском коде вызывает `.cuda()`
напрямую и без GPU не запускается.

```sh
python scripts/acquire.py data
python scripts/run_core.py --config configs/core.json             # все 36 прогонов
python scripts/run_core.py --config configs/core.json --dry-run   # что уже готово
python scripts/make_table.py --config configs/core.json           # таблица в results/
```

Ноутбук для Colab: [notebooks/core_colab.ipynb](notebooks/core_colab.ipynb).
Готовые прогоны пропускаются, поэтому после обрыва сессии команду можно просто
повторить. С ключами ClearML в окружении (`CLEARML_API_ACCESS_KEY`,
`CLEARML_API_SECRET_KEY`) каждый прогон пишется в проект ClearML «D2 DLinear»,
а `make_table.py --clearml` собирает таблицу оттуда.

Авторский код не меняется. `scripts/launch.py` перед запуском возвращает `np.Inf`
(нет в NumPy 2) и подменяет зашитый сид 2021 на нужный, а после обучения ещё раз
прогоняет обученную модель по всему тесту без `drop_last` и сохраняет прогнозы.
В `runs/core/<прогон>/summary.json` лежат метрики авторского теста, метрики по
всем окнам, MSE по шагам горизонта, MSE при `drop_last` для батчей 32, 128, 512,
эпохи, время и версии пакетов.

Время на T4 (из `summary.json`): DLinear в среднем 38 секунд на прогон, FEDformer
14.5 минуты, Autoformer 10 минут, всё ядро из 36 прогонов около 5 часов.

## Использование LLM

Антон использовал OpenAI Codex при настройке пилота, подготовке скриптов
и ноутбука расширения, диагностике MPS, проверке прогнозов, импорте в ClearML,
расчёте метрик, построении графиков и подготовке черновиков выводов.
Архитектуры взяты из LTSF-Linear. Изменения в рабочей копии для запуска
на разных устройствах описаны в [расширении](extension/README.md).

Claude использовался для разбора кода LTSF-Linear и FEDformer, ноутбука для Colab и черновика pre-registration. Подробная декларация: [PREREGISTRATION.md](PREREGISTRATION.md), раздел 8.
