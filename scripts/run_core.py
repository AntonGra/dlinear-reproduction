"""Run the core grid (model x horizon x seed) from a config file.

Finished runs are skipped, so after a Colab disconnect the same command
continues where it stopped. With ClearML keys in the environment, every run is
also logged to ClearML and finished runs found there are skipped too.

    python scripts/run_core.py --config configs/core.json
    python scripts/run_core.py --config configs/core.json --models DLinear --seeds 2021
"""
import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = 'D2 DLinear'
EPOCH_RE = re.compile(r'Epoch: (\d+), Steps: \d+ \| Train Loss: ([\d.]+) Vali Loss: ([\d.]+) Test Loss: ([\d.]+)')
METRIC_RE = re.compile(r'mse:([\d.e-]+), mae:([\d.e-]+)')


def run_id(model, seq_len, pred_len, seed):
    return '{}-L{}-T{}-s{}'.format(model, seq_len, pred_len, seed)


def build_args(spec, pred_len, data_dir, overrides):
    args = {}
    for key, value in spec['args'].items():
        args[key] = value.format(pred_len=pred_len) if isinstance(value, str) else value
    args['root_path'] = str(data_dir) + '/'
    if platform.system() == 'Darwin':
        args['num_workers'] = 0
    args.update(overrides)
    argv = []
    for key, value in args.items():
        argv += ['--' + key, str(value)]
    return args, argv


def environment():
    import numpy
    import pandas
    import torch
    info = {
        'python': platform.python_version(),
        'platform': platform.platform(),
        'torch': torch.__version__,
        'numpy': numpy.__version__,
        'pandas': pandas.__version__,
        'cuda': torch.version.cuda,
        'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
    }
    commit = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], capture_output=True, text=True)
    upstream = subprocess.run(['git', '-C', str(ROOT / 'upstream'), 'rev-parse', 'HEAD'], capture_output=True, text=True)
    info['repo_commit'] = commit.stdout.strip()
    info['upstream_commit'] = upstream.stdout.strip()
    return info


def clearml_enabled(flag):
    return flag and bool(os.environ.get('CLEARML_API_ACCESS_KEY')) and bool(os.environ.get('CLEARML_API_SECRET_KEY'))


def done_in_clearml(name, tag, run_dir):
    from clearml import Task
    tasks = Task.get_tasks(project_name=PROJECT, task_name='^' + re.escape(name) + '$', tags=[tag],
                           task_filter={'status': ['completed']})
    for task in tasks:
        if 'summary' in task.artifacts:
            path = task.artifacts['summary'].get_local_copy()
            summary = json.loads(Path(path).read_text())
            if summary.get('status') == 'ok':
                run_dir.mkdir(parents=True, exist_ok=True)
                (run_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
                return True
    return False


def log_clearml(name, tag, summary, run_dir, upload_preds):
    from clearml import Task
    task = Task.init(project_name=PROJECT, task_name=name, tags=[tag, summary['model']],
                     task_type=Task.TaskTypes.training, reuse_last_task_id=False,
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False)
    task.connect(summary['args'], name='args')
    task.connect({'seed': summary['seed'], 'pred_len': summary['pred_len'], 'seq_len': summary['seq_len']}, name='run')
    logger = task.get_logger()
    for epoch, train, vali, test in summary['epochs']:
        logger.report_scalar('loss', 'train', train, iteration=int(epoch))
        logger.report_scalar('loss', 'vali', vali, iteration=int(epoch))
        logger.report_scalar('loss', 'test', test, iteration=int(epoch))
    for key in ('mse', 'mae', 'authors_mse', 'authors_mae', 'mse_last_step'):
        if summary.get(key) is not None:
            logger.report_single_value(key, summary[key])
    for step, value in enumerate(summary['eval']['mse_per_step'], start=1):
        logger.report_scalar('mse per step', 'mse', value, iteration=step)
    task.upload_artifact('summary', artifact_object=str(run_dir / 'summary.json'))
    task.upload_artifact('train_log', artifact_object=str(run_dir / 'train.log'))
    task.upload_artifact('environment', artifact_object=str(run_dir / 'environment.txt'))
    if upload_preds:
        task.upload_artifact('preds', artifact_object=str(run_dir / 'preds.npy'))
    task.flush(wait_for_uploads=True)
    url = task.get_output_log_web_page()
    task.close()
    return url


def run_one(name, model, spec, pred_len, seed, cfg, data_dir, run_dir, overrides, keep_checkpoints):
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    args, argv = build_args(spec, pred_len, data_dir, overrides)
    batches = ','.join(str(b) for b in cfg['drop_last_batches'])
    command = [sys.executable, '-u', str(ROOT / 'scripts/launch.py'), '--seed', str(seed),
               '--entry', str(ROOT / spec['entry']), '--batches', batches, '--'] + argv
    start = time.time()
    with open(run_dir / 'train.log', 'w') as log:
        process = subprocess.Popen(command, cwd=run_dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            log.write(line)
            if 'Epoch:' in line and 'Steps' in line or 'mse:' in line or 'full test' in line or 'Error' in line:
                print('   ' + line.rstrip())
        code = process.wait()
    elapsed = time.time() - start
    subprocess.run(sys.executable + ' -m pip freeze > environment.txt', shell=True, cwd=run_dir)
    text = (run_dir / 'train.log').read_text()
    found = METRIC_RE.findall(text)
    ev = json.loads((run_dir / 'eval.json').read_text()) if (run_dir / 'eval.json').exists() else None
    summary = {
        'run_id': name,
        'status': 'ok' if code == 0 and ev is not None else 'failed',
        'exit_code': code,
        'model': model,
        'dataset': cfg['dataset'],
        'seq_len': spec['seq_len'],
        'pred_len': pred_len,
        'seed': seed,
        'entry': spec['entry'],
        'source': spec['source'],
        'args': args,
        'overrides': overrides,
        'elapsed_seconds': round(elapsed, 1),
        'epochs': [[float(x) for x in m] for m in EPOCH_RE.findall(text)],
        'authors_mse': float(found[-1][0]) if found else None,
        'authors_mae': float(found[-1][1]) if found else None,
        'mse': ev['mse'] if ev else None,
        'mae': ev['mae'] if ev else None,
        'mse_last_step': ev['mse_last_step'] if ev else None,
        'eval': ev,
        'paper': cfg['paper'].get(model, {}).get(str(pred_len)),
        'environment': environment(),
    }
    (run_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
    if not keep_checkpoints:
        for folder in ('checkpoints', 'test_results', 'results'):
            shutil.rmtree(run_dir / folder, ignore_errors=True)
    return summary


def parse_overrides(items):
    out = {}
    for item in items:
        key, value = item.split('=', 1)
        out[key] = value
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/core.json')
    parser.add_argument('--out', default=None)
    parser.add_argument('--data-dir', default=str(ROOT / 'data'))
    parser.add_argument('--models', default=None, help='comma separated, default all from config')
    parser.add_argument('--horizons', default=None)
    parser.add_argument('--seeds', default=None)
    parser.add_argument('--override', nargs='*', default=[], help='key=value, only for smoke tests')
    parser.add_argument('--no-clearml', action='store_true')
    parser.add_argument('--no-upload-preds', action='store_true')
    parser.add_argument('--keep-checkpoints', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    cli = parser.parse_args()

    cfg = json.loads((ROOT / cli.config).read_text())
    out = Path(cli.out) if cli.out else ROOT / 'runs' / cfg['name']
    models = cli.models.split(',') if cli.models else list(cfg['models'])
    horizons = [int(x) for x in cli.horizons.split(',')] if cli.horizons else cfg['horizons']
    seeds = [int(x) for x in cli.seeds.split(',')] if cli.seeds else cfg['seeds']
    overrides = parse_overrides(cli.override)
    tag = cfg['name'] if not overrides else cfg['name'] + '-smoke'
    use_clearml = clearml_enabled(not cli.no_clearml) and not overrides
    data_dir = Path(cli.data_dir).resolve()
    if not (data_dir / 'ETTh1.csv').exists():
        sys.exit('нет данных: сначала python scripts/acquire.py data')

    grid = [(m, h, s) for m in models for h in horizons for s in seeds]
    print('прогонов в сетке: {}, clearml: {}'.format(len(grid), 'да' if use_clearml else 'нет'))
    for i, (model, pred_len, seed) in enumerate(grid, start=1):
        spec = cfg['models'][model]
        name = run_id(model, spec['seq_len'], pred_len, seed)
        run_dir = out / name
        local = run_dir / 'summary.json'
        if local.exists() and json.loads(local.read_text()).get('status') == 'ok':
            print('[{}/{}] {}: уже есть, пропускаю'.format(i, len(grid), name))
            continue
        if use_clearml and done_in_clearml(name, tag, run_dir):
            print('[{}/{}] {}: уже есть в clearml, пропускаю'.format(i, len(grid), name))
            continue
        if cli.dry_run:
            print('[{}/{}] {}: будет запущен'.format(i, len(grid), name))
            continue
        print('[{}/{}] {}: запускаю'.format(i, len(grid), name))
        summary = run_one(name, model, spec, pred_len, seed, cfg, data_dir, run_dir, overrides, cli.keep_checkpoints)
        print('   статус {}, mse {}, время {} с'.format(summary['status'], summary['mse'], summary['elapsed_seconds']))
        if use_clearml and summary['status'] == 'ok':
            try:
                url = log_clearml(name, tag, summary, run_dir, not cli.no_upload_preds)
                print('   clearml: ' + url)
            except Exception as error:
                print('   clearml не записал прогон, он есть только локально: {}'.format(error))


if __name__ == '__main__':
    main()
