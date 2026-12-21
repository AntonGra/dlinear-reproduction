# D2: DLinear

Групповой проект по курсу Deep Learning по статье
[Are Transformers Effective for Time Series Forecasting?](https://arxiv.org/abs/2205.13504)
(Zeng et al., AAAI 2023).

Команда: Горбенко Антон Русланович, Рыбалкин Максим Иванович.

Воспроизводим строку ETTh1 из Table 2 статьи (DLinear, FEDformer, Autoformer,
горизонты 96, 192, 336, 720, 3 сида), проверяем влияние `drop_last` в тестовом
загрузчике и способа усреднения ошибки, а также длины входного окна.
[Условия проекта](https://github.com/xufana/dl-knad-course/blob/main/project.md).

**Итог.** Числа статьи воспроизвелись в 23 из 24 ячеек (MSE и MAE, порог задан до
запуска), гипотеза «DLinear точнее трансформеров» по нашему правилу не подтвердилась:
Autoformer DLinear обгоняет на 3 горизонтах из 4, FEDformer ни на одном. При одинаковом
окне истории вывод зависит от окна: при окне 96 точнее FEDformer, при окне 720 DLinear.
Подробно в [отчёте](report/report.pdf).

[Отчёт](report/report.pdf) · [Результаты](RESULTS.md) · [Журнал решений](DECISIONS.md) ·
[Pre-registration](PREREGISTRATION.md)

## Какая команда даёт какую таблицу отчёта

Всё, кроме обучения, считается по файлам из репозитория за секунды, без GPU и ClearML.

| Что в отчёте | Команда | Результат |
|---|---|---|
| Таблица ядра и проверка гипотезы | `python scripts/make_table.py --config configs/core.json` | `results/core_table.md`, `results/core_runs.csv` |
| Проверка 4.1 (drop_last), 4.2 (ошибка по шагам), таблица выбора эпохи | `python scripts/checks.py` | `results/checks.md` |
| Рис. 1 и 2 | `python scripts/make_figures.py` | `results/figures/` |
| Расширение: таблица окон, приложение A | `python extension/summarize.py` | `extension/window_table.csv`, `extension/figures/` |
| Сверка устройств, отладка MPS | описание и данные | `extension/checks.md`, `extension/data/device_checks.csv` |

Для этих команд нужны Python 3 с numpy, pandas и matplotlib. Как заново обучить модели,
написано ниже: ядро в разделе «Ядро воспроизведения», расширение в
[extension/README.md](extension/README.md).

## Установка

Установка ниже для пробного запуска: macOS ARM64, Python 3.9.6 и PyTorch 1.9.0.
`requirements-macos-arm64.lock` содержит версии и хеши пакетов для этой платформы.
Ядро и расширение считались в Colab на пакетах из образа Colab, версии каждого
прогона сохранены (`runs/core/*/environment.txt`, `extension/environments.csv`).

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

## Пробный запуск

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

## Проверки 4.1 и 4.2

Обучение не нужно: после каждого прогона ядра `launch.py` сохранил в `summary.json`
MSE по всем окнам, MSE без последнего неполного батча для батчей 32, 128 и 512, MSE на
каждом шаге горизонта и потери по эпохам.

```sh
python scripts/checks.py
```

Скрипт пишет в [results/checks.md](results/checks.md) три таблицы: изменение MSE от
`drop_last` (4.1), MSE на первом шаге, на шагах T−10…T−1 и на последнем шаге (4.2) и
сравнение test loss в эпохе, выбранной по валидации, с минимумом по эпохам у DLinear.
Среднее по сидам считается до сравнения.

## Расширение: одинаковое окно истории

Все три модели с окном 96, 192, 336 и 720 на горизонтах 96 и 720, 3 сида: 54 новых
обучения, ещё 18 точек взяты из ядра. Скрипты, данные, сверка устройств и команды для
повторного обучения в [extension/](extension/README.md). Прогоны № 46–51 считались в
Colab через [notebooks/extension_46_51_colab.ipynb](notebooks/extension_46_51_colab.ipynb).

```sh
python extension/summarize.py      # таблица и графики по приложенным данным, без обучения
```

## Графики и отчёт

```sh
python scripts/make_figures.py     # results/figures/per_step и windows, PDF и PNG
```

Отчёт: [report/report.pdf](report/report.pdf), исходник LaTeX в [report/](report/).
Собирается командой `tectonic report.tex` в папке `report/`, рисунки берёт из
`results/figures/`.

Логи обучения всех 90 прогонов дополнительно лежат в ClearML, проект «D2 DLinear»,
теги `core` (36 задач) и `extension` (54 задачи).

## Использование LLM

Codex использовался для технической подготовки и проверки пробного запуска: настройки окружения, скриптов запуска и оформления результатов. Реализация модели взята из авторского репозитория без изменений.

Claude использовался для разбора кода LTSF-Linear и FEDformer, ноутбука для Colab и черновика pre-registration. Подробная декларация: [PREREGISTRATION.md](PREREGISTRATION.md), раздел 8.
