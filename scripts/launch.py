"""Run an authors' entry point unchanged, with our seed, then re-evaluate the full test set.

The authors' code is not modified. Before it starts we
- add np.Inf back (removed in NumPy 2, used by the authors' EarlyStopping);
- replace the hard-coded seed 2021 with --seed when the authors call the seeding functions.
After training and the authors' own test, we take the trained model from the
script's globals and run the test set once more with drop_last=False, saving
all predictions and targets so that metrics can be recomputed without retraining.
"""
import argparse
import json
import os
import random
import runpy
import sys

import numpy as np

if not hasattr(np, 'Inf'):
    np.Inf = np.inf

import torch
from torch.utils.data import DataLoader

AUTHORS_SEED = 2021


def patch_seed(seed):
    originals = {'random': random.seed, 'numpy': np.random.seed, 'torch': torch.manual_seed}

    def swap(value):
        return seed if value == AUTHORS_SEED else value

    random.seed = lambda value=None, *a, **k: originals['random'](swap(value), *a, **k)
    np.random.seed = lambda value=None: originals['numpy'](swap(value))
    torch.manual_seed = lambda value: originals['torch'](swap(value))
    return originals


def restore_seed(originals):
    random.seed = originals['random']
    np.random.seed = originals['numpy']
    torch.manual_seed = originals['torch']


def full_test(exp):
    args = exp.args
    data, _ = exp._get_data(flag='test')
    loader = DataLoader(data, batch_size=args.batch_size, shuffle=False, drop_last=False, num_workers=0)
    model = exp.model
    model.eval()
    preds = []
    trues = []
    with torch.no_grad():
        for batch_x, batch_y, batch_x_mark, batch_y_mark in loader:
            batch_x = batch_x.float().to(exp.device)
            batch_y = batch_y.float().to(exp.device)
            batch_x_mark = batch_x_mark.float().to(exp.device)
            batch_y_mark = batch_y_mark.float().to(exp.device)
            dec_inp = torch.zeros_like(batch_y[:, -args.pred_len:, :]).float()
            dec_inp = torch.cat([batch_y[:, :args.label_len, :], dec_inp], dim=1).float().to(exp.device)
            if 'Linear' in args.model:
                outputs = model(batch_x)
            else:
                outputs = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                if getattr(args, 'output_attention', False):
                    outputs = outputs[0]
            f_dim = -1 if args.features == 'MS' else 0
            outputs = outputs[:, -args.pred_len:, f_dim:]
            batch_y = batch_y[:, -args.pred_len:, f_dim:]
            preds.append(outputs.detach().cpu().numpy())
            trues.append(batch_y.detach().cpu().numpy())
    return np.concatenate(preds, axis=0), np.concatenate(trues, axis=0)


def find_authors_preds(run_dir):
    for root, _, files in os.walk(os.path.join(run_dir, 'results')):
        if 'pred.npy' in files:
            return np.load(os.path.join(root, 'pred.npy'))
    return None


def evaluate(preds, trues, batches, authors_preds):
    err = preds - trues
    n = len(preds)
    out = {
        'n_windows': int(n),
        'mse': float(np.mean(err ** 2)),
        'mae': float(np.mean(np.abs(err))),
        'mse_per_step': np.mean(err ** 2, axis=(0, 2)).tolist(),
        'mae_per_step': np.mean(np.abs(err), axis=(0, 2)).tolist(),
        'mse_last_step': float(np.mean(err[:, -1, :] ** 2)),
        'drop_last': {},
    }
    for b in batches:
        k = n - n % b
        out['drop_last'][str(b)] = {
            'n_windows': int(k),
            'dropped': int(n - k),
            'mse': float(np.mean(err[:k] ** 2)),
            'mae': float(np.mean(np.abs(err[:k]))),
        }
    if authors_preds is not None:
        k = len(authors_preds)
        out['authors_n_windows'] = int(k)
        out['max_abs_diff_vs_authors_preds'] = float(np.max(np.abs(authors_preds - preds[:k])))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--entry', required=True)
    parser.add_argument('--batches', default='32,128,512')
    parser.add_argument('rest', nargs=argparse.REMAINDER)
    cli = parser.parse_args()
    rest = cli.rest[1:] if cli.rest and cli.rest[0] == '--' else cli.rest

    entry = os.path.abspath(cli.entry)
    sys.path.insert(0, os.path.dirname(entry))
    sys.argv = [entry] + rest
    originals = patch_seed(cli.seed)
    scope = runpy.run_path(entry, run_name='__main__')
    restore_seed(originals)

    exp = scope['exp']
    preds, trues = full_test(exp)
    np.save('preds.npy', preds.astype(np.float32))
    np.save('trues.npy', trues.astype(np.float32))
    batches = [int(b) for b in cli.batches.split(',')]
    result = evaluate(preds, trues, batches, find_authors_preds(os.getcwd()))
    result['seed'] = cli.seed
    result['device'] = str(exp.device)
    with open('eval.json', 'w') as f:
        json.dump(result, f, indent=2)
    print('full test: mse {:.6f}, mae {:.6f}, windows {}'.format(result['mse'], result['mae'], result['n_windows']))


if __name__ == '__main__':
    main()
