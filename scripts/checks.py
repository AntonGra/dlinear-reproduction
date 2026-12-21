"""Checks 4.1 and 4.2 and the epoch-selection table, from saved core runs.

    python scripts/checks.py

Reads runs/core/*/summary.json, trains nothing and needs no GPU or ClearML.
Writes results/checks.md. MSE is first averaged over seeds 2021-2023,
relative changes are taken between these means.

4.1  drop_last in the test loader: MSE on all test windows vs MSE without the
     last incomplete batch for batch sizes 32, 128 and 512.
4.2  error along the horizon: MSE on step 1, mean MSE on steps T-10..T-1
     and MSE on the last step T.
Epoch selection (DLinear): test loss at the epoch chosen by validation
     vs the minimum test loss over all epochs. Both come from the training log,
     where batches are weighted equally, so they differ slightly from the core table.
"""
import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ['DLinear', 'FEDformer', 'Autoformer']
HORIZONS = [96, 192, 336, 720]
BATCHES = ['32', '128', '512']


def load(out):
    runs = defaultdict(list)
    for path in sorted(out.glob('*/summary.json')):
        s = json.loads(path.read_text())
        if s.get('status') != 'ok' and s.get('exit_code', 0) != 0:
            continue
        runs[(s['model'], s['pred_len'])].append(s)
    return runs


def mean(xs):
    return statistics.mean(xs)


def pct(x):
    s = '{:+.1f}%'.format(100 * x)
    return '0.0%' if s in ('+0.0%', '-0.0%') else s


def check_drop_last(runs):
    head = '| T | Окон | Выпало при 32 / 128 / 512 | ' + ' | '.join('{} 32 / 128 / 512'.format(m) for m in MODELS) + ' |'
    lines = [head, '|' + '---|' * (3 + len(MODELS))]
    for T in HORIZONS:
        ev = runs[('DLinear', T)][0]['eval']
        cells = [str(T), str(ev['n_windows']), ' / '.join(str(ev['drop_last'][b]['dropped']) for b in BATCHES)]
        for m in MODELS:
            full = mean([r['eval']['mse'] for r in runs[(m, T)]])
            ch = [mean([r['eval']['drop_last'][b]['mse'] for r in runs[(m, T)]]) / full - 1 for b in BATCHES]
            cells.append(' / '.join(pct(c) for c in ch))
        lines.append('| ' + ' | '.join(cells) + ' |')
    return lines


def check_steps(runs):
    lines = ['| T | Модель | Шаг 1 | Шаги T−10…T−1 | Шаг T | Скачок на шаге T к шагу T−1 |', '|---|---|---|---|---|---|']
    for T in HORIZONS:
        for m in MODELS:
            per_step = [r['eval']['mse_per_step'] for r in runs[(m, T)]]
            first = mean([p[0] for p in per_step])
            tail = mean([mean(p[-11:-1]) for p in per_step])
            last = mean([p[-1] for p in per_step])
            jump = last / mean([p[-2] for p in per_step]) - 1
            lines.append('| {} | {} | {:.3f} | {:.3f} | {:.3f} | {} |'.format(T, m, first, tail, last, pct(jump)))
    return lines


def check_epochs(runs):
    lines = ['| T | Test loss в эпохе, выбранной по валидации | Минимум test loss по эпохам | Статья |', '|---|---|---|---|']
    for T in HORIZONS:
        chosen, best = [], []
        for r in runs[('DLinear', T)]:
            epochs = r['epochs']  # [epoch, train loss, vali loss, test loss]
            chosen.append(min(epochs, key=lambda e: e[2])[3])
            best.append(min(e[3] for e in epochs))
        paper = runs[('DLinear', T)][0]['paper'][0]
        lines.append('| {} | {:.3f} | {:.3f} | {:.3f} |'.format(T, mean(chosen), mean(best), paper))
    return lines


def main():
    runs = load(ROOT / 'runs' / 'core')
    missing = [(m, T) for m in MODELS for T in HORIZONS if len(runs[(m, T)]) != 3]
    if missing:
        raise SystemExit('не хватает прогонов: {}'.format(missing))
    text = [
        '# Проверки 4.1 и 4.2',
        '',
        'Собрано `python scripts/checks.py` из `runs/core/*/summary.json`. Среднее по сидам 2021–2023.',
        '',
        '## 4.1. drop_last в тестовом загрузчике',
        '',
        'Изменение средней MSE без последнего неполного батча относительно средней MSE по всем тестовым окнам.',
        '',
        *check_drop_last(runs),
        '',
        '## 4.2. Ошибка по шагам горизонта',
        '',
        'MSE на первом шаге, средняя MSE на десяти шагах перед последним и MSE на последнем шаге.',
        '',
        *check_steps(runs),
        '',
        '## Выбор эпохи у DLinear',
        '',
        'Оба столбца из журнала обучения, где батчи взвешены поровну, поэтому числа чуть отличаются от таблицы ядра.',
        '',
        *check_epochs(runs),
        '',
    ]
    out = ROOT / 'results' / 'checks.md'
    out.write_text('\n'.join(text))
    print('записал', out.relative_to(ROOT))


if __name__ == '__main__':
    main()
