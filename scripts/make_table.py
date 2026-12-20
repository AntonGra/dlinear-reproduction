"""Build the core table "paper vs ours" from run summaries.

    python scripts/make_table.py --config configs/core.json
    python scripts/make_table.py --config configs/core.json --clearml   # download summaries first

Writes results/<name>_table.md and results/<name>_runs.csv.
Main numbers follow the authors' own test protocol (their printed mse/mae,
FEDformer with drop_last=True). Full-test numbers (all windows) are shown next to them.
"""
import argparse
import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = 'D2 DLinear'


def fetch_from_clearml(tag, out):
    from clearml import Task
    tasks = Task.get_tasks(project_name=PROJECT, tags=[tag], task_filter={'status': ['completed']})
    count = 0
    for task in tasks:
        if 'summary' not in task.artifacts:
            continue
        summary = json.loads(Path(task.artifacts['summary'].get_local_copy()).read_text())
        run_dir = out / summary['run_id']
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
        count += 1
    print('скачал из clearml: {}'.format(count))


def load(out):
    runs = []
    for path in sorted(out.glob('*/summary.json')):
        summary = json.loads(path.read_text())
        if summary.get('status') == 'ok' and not summary.get('overrides'):
            runs.append(summary)
    return runs


def stats(values):
    values = [v for v in values if v is not None]
    if not values:
        return None, None
    mean = statistics.mean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return mean, std


def cell(runs, model, horizon, key):
    picked = [r for r in runs if r['model'] == model and r['pred_len'] == horizon]
    if key == 'full_mse':
        values = [r['mse'] for r in picked]
    elif key == 'full_mae':
        values = [r['mae'] for r in picked]
    else:
        values = [r[key] for r in picked]
    mean, std = stats(values)
    return mean, std, len(picked)


def fmt(mean, std):
    if mean is None:
        return '-'
    return '{:.4f} ± {:.4f}'.format(mean, std)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/core.json')
    parser.add_argument('--runs', default=None)
    parser.add_argument('--clearml', action='store_true')
    cli = parser.parse_args()

    cfg = json.loads((ROOT / cli.config).read_text())
    out = Path(cli.runs) if cli.runs else ROOT / 'runs' / cfg['name']
    if cli.clearml:
        fetch_from_clearml(cfg['name'], out)
    runs = load(out)
    models = list(cfg['models'])
    horizons = cfg['horizons']

    lines = ['# {}: статья против нас'.format(cfg['name']), '',
             'Протокол авторов (их собственный тест). Среднее ± стандартное отклонение по сидам.', '',
             '| Модель | T | Сидов | Наша MSE | MSE в статье | Разница | Наша MAE | MAE в статье | Разница | Порог | Воспроизвелось |',
             '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    rows = []
    for model in models:
        for h in horizons:
            mse, mse_sd, n = cell(runs, model, h, 'authors_mse')
            mae, mae_sd, _ = cell(runs, model, h, 'authors_mae')
            paper = cfg['paper'][model][str(h)]
            thr = cfg['thresholds'][model]
            if mse is None:
                lines.append('| {} | {} | 0 | - | {:.3f} | - | - | {:.3f} | - | - | нет данных |'.format(model, h, paper[0], paper[1]))
                continue
            d_mse = (mse - paper[0]) / paper[0]
            d_mae = (mae - paper[1]) / paper[1]
            limit = max(thr, 2 * mse_sd / paper[0])
            ok = abs(d_mse) <= limit
            lines.append('| {} | {} | {} | {} | {:.3f} | {:+.1%} | {} | {:.3f} | {:+.1%} | {:.1%} | {} |'.format(
                model, h, n, fmt(mse, mse_sd), paper[0], d_mse, fmt(mae, mae_sd), paper[1], d_mae, limit,
                'да' if ok else 'нет'))
            rows.append({'model': model, 'pred_len': h, 'seeds': n, 'mse_mean': mse, 'mse_std': mse_sd,
                         'mae_mean': mae, 'mae_std': mae_sd, 'paper_mse': paper[0], 'paper_mae': paper[1],
                         'mse_diff': d_mse, 'mae_diff': d_mae, 'limit': limit, 'reproduced': ok})

    lines += ['', '## Гипотеза: DLinear лучше трансформеров', '',
              'Победа считается, если средняя MSE DLinear ниже и разница больше суммы стандартных отклонений.', '']
    for key, title in (('authors_mse', 'протокол авторов'), ('full_mse', 'все тестовые окна')):
        lines.append('**{}**'.format(title))
        lines.append('')
        for other in [m for m in models if m != 'DLinear']:
            wins = []
            for h in horizons:
                d, d_sd, _ = cell(runs, 'DLinear', h, key)
                o, o_sd, _ = cell(runs, other, h, key)
                if d is None or o is None:
                    wins.append('{}: нет данных'.format(h))
                    continue
                if o - d > d_sd + o_sd:
                    verdict = 'DLinear'
                elif d - o > d_sd + o_sd:
                    verdict = other
                else:
                    verdict = 'ничья'
                wins.append('{}: {} ({:.4f} против {:.4f})'.format(h, verdict, d, o))
            count = sum(1 for w in wins if ': DLinear' in w)
            lines.append('- против {}: DLinear выиграл на {} из {} горизонтов. {}'.format(
                other, count, len(horizons), '; '.join(wins)))
        lines.append('')

    lines += ['## Время', '']
    for model in models:
        times = [r['elapsed_seconds'] for r in runs if r['model'] == model]
        if times:
            lines.append('- {}: {} прогонов, в среднем {:.0f} с, всего {:.1f} мин'.format(
                model, len(times), statistics.mean(times), sum(times) / 60))

    results = ROOT / 'results'
    results.mkdir(exist_ok=True)
    table = results / '{}_table.md'.format(cfg['name'])
    table.write_text('\n'.join(lines) + '\n')
    with open(results / '{}_runs.csv'.format(cfg['name']), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['run_id', 'model', 'pred_len', 'seed', 'authors_mse', 'authors_mae', 'full_mse', 'full_mae',
                         'mse_last_step', 'epochs', 'elapsed_seconds', 'gpu', 'torch'])
        for r in runs:
            writer.writerow([r['run_id'], r['model'], r['pred_len'], r['seed'], r['authors_mse'], r['authors_mae'],
                             r['mse'], r['mae'], r['mse_last_step'], len(r['epochs']), r['elapsed_seconds'],
                             r['environment']['gpu'], r['environment']['torch']])
    print('\n'.join(lines))
    print('\nзаписал {} и {}_runs.csv'.format(table, cfg['name']))


if __name__ == '__main__':
    main()
