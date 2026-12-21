"""ETTh1 look-back experiment. Run one job per process to isolate the authors' imports."""
import argparse
import contextlib
import csv
import hashlib
import inspect
import io
import json
import math
import os
import platform
import random
import re
import subprocess
import sys
import tarfile
import tempfile
import time
from datetime import datetime, timezone
from importlib.metadata import version
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from urllib.request import urlopen

CODE = "0c113668a3b88c4c4ee586b8c5ec3e539c4de5a6"
ETT = "1d16c8f4f943005d613b5bc962e9eeb06058cf07"
DATA_SHA = "f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066"
SOURCE = "https://github.com/cure-lab/LTSF-Linear.git"
DATA_URL = f"https://raw.githubusercontent.com/zhouhaoyi/ETDataset/{ETT}/ETT-small/ETTh1.csv"

# ETTh1 uses 12 months for training, then 4 each for validation and test.
MONTH = 30 * 24
TRAIN_END = 12 * MONTH
TEST_START = TRAIN_END + 4 * MONTH
TEST_END = TEST_START + 4 * MONTH
BATCH_SIZE = 32

# Leave out the histories already used in the paper replication.
EXTRA = {
    "DLinear": (96, 192, 720),
    "FEDformer": (192, 336, 720),
    "Autoformer": (192, 336, 720),
}
HORIZONS = (96, 720)
SEEDS = (2021, 2022, 2023)
JOBS = [
    (model, history, horizon, seed)
    for model, histories in EXTRA.items()
    for history, horizon, seed in product(histories, HORIZONS, SEEDS)
]
FILES = ("config.json", "train.log", "fourier.json", "best/checkpoint.pth",
         "pred.npy", "true.npy", "test_start.csv", "versions.json")


def run_id(m, length, h, s):
    return f"ETTh1-M_{m}_L{length}_H{h}_s{s}"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    text = json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False)
    path.write_text(text + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def inputs(root):
    """Reuse the local pilot or fetch a separate pinned copy on Colab."""
    repo = root / "upstream"
    data = root / "data" / "ETTh1.csv"
    if not repo.exists():
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            new = Path(tmp) / "upstream"
            subprocess.run(["git", "init", "-q", str(new)], check=True)
            subprocess.run(["git", "-C", str(new), "fetch", "-q", "--depth=1", SOURCE, CODE],
                           check=True)
            subprocess.run(["git", "-C", str(new), "checkout", "-q", "--detach", CODE],
                           check=True)
            new.rename(repo)
    if not data.exists():
        data.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(DATA_URL, timeout=60) as response:
            blob = response.read(4_000_000)
        if hashlib.sha256(blob).hexdigest() != DATA_SHA:
            raise ValueError("Unexpected ETTh1 download")
        with data.open("xb") as f:
            f.write(blob)
    if digest(data) != DATA_SHA:
        raise ValueError("Wrong ETTh1 file. Use the pinned version.")
    return repo, data


def prepare_source(repo, target, fed, device=None):
    """Extract tracked Python at CODE. Leave the local checkout untouched."""
    tree = CODE + (":FEDformer" if fed else "")
    blob = subprocess.check_output(["git", "-C", str(repo), "archive", tree,
                                    "models", "exp", "layers", "utils", "data_provider"])
    with tarfile.open(fileobj=io.BytesIO(blob)) as archive:
        for member in archive:
            if not member.isfile() or not member.name.endswith(".py"):
                continue
            path = target / member.name
            if target.resolve() not in path.resolve().parents:
                raise ValueError("Unexpected source path")
            text = archive.extractfile(member).read().decode("utf-8")
            text = _adapt_source(member.name, text, fed)
            if device == "mps" and member.name == "layers/Autoformer_EncDec.py":
                # On MPS the backward pass of AvgPool1d can misread this transposed input.
                old = "self.avg(x.permute(0, 2, 1))"
                if text.count(old) != 1:
                    raise RuntimeError("Check moving_avg in Autoformer_EncDec.py")
                text = text.replace(old, "self.avg(x.permute(0, 2, 1).contiguous())")
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_text(text, encoding="utf-8")
    sys.path.insert(0, str(target))


def _adapt_source(name, text, fed):
    if name == "models/FEDformer.py":
        # Fourier is the only variant we run. The wavelet import pulls in extra packages.
        text = re.sub(r"^from layers\.MultiWaveletCorrelation import .*$", "", text, flags=re.M)
        return text.replace("]).to(device)  # cuda()", "]).to(x_enc.device)")
    if name == "layers/AutoCorrelation.py":
        return text.replace(".cuda()", ".to(values.device)")
    if name == "utils/tools.py":
        return text.replace("np.Inf", "np.inf")
    if fed and name == "data_provider/data_factory.py":
        # Keep training and validation unchanged. Only the test set needs its last batch.
        old = "if flag == 'test':\n        shuffle_flag = False\n        drop_last = True"
        if text.count(old) != 1:
            raise RuntimeError("Unexpected FEDformer loader")
        return text.replace(old, old.replace("True", "False"))
    return text


def config(job):
    model, history, horizon, seed = job
    return dict(
        model=model, seq_len=history, label_len=48, pred_len=horizon, seed=seed,
        data="ETTh1", data_path="ETTh1.csv", features="M", target="OT", freq="h",
        enc_in=7, dec_in=7, c_out=7, individual=False, batch_size=BATCH_SIZE, num_workers=0,
        learning_rate=0.005 if model == "DLinear" else 0.0001,
        loss="mse", lradj="type1", train_epochs=10, patience=3,
        train_only=False, use_amp=False, use_multi_gpu=False,
        d_model=512, n_heads=8, e_layers=2, d_layers=1, d_ff=2048, factor=3,
        embed="timeF", embed_type=0, activation="gelu", dropout=0.05,
        moving_avg=[24] if model == "FEDformer" else 25, output_attention=False,
        version="Fourier", mode_select="random", modes=64,
    )


def indices(model):
    # FEDformer keeps its random frequency indices outside state_dict.
    modes = {}
    for name, layer in model.named_modules():
        for key in ("index", "index_q", "index_kv"):
            values = getattr(layer, key, None)
            if isinstance(values, list):
                modes[f"{name}.{key}"] = [int(i) for i in values]
    return modes


def restore(model, weights, modes, device):
    import torch

    if set(indices(model)) != set(modes):
        raise ValueError("Unexpected Fourier blocks")
    layers = dict(model.named_modules())
    for name, values in modes.items():
        path, key = name.rsplit(".", 1)
        setattr(layers[path], key, values)
    options = dict(map_location=device)
    if "weights_only" in inspect.signature(torch.load).parameters:
        options["weights_only"] = True
    model.load_state_dict(torch.load(weights, **options))
    model.eval()


def forward(model, batch, args, device):
    import torch

    x, y, x_mark, y_mark = (v.float().to(device) for v in batch)
    truth = y[:, -args.pred_len:]
    if args.model == "DLinear":
        forecast = model(x)
    else:
        decoder = torch.cat((y[:, :args.label_len], torch.zeros_like(truth)), dim=1)
        forecast = model(x, x_mark, decoder, y_mark)
    if forecast.shape != truth.shape or not torch.isfinite(forecast).all():
        raise ValueError("Invalid prediction shape or non-finite forecast")
    return forecast, truth


def full_test(exp):
    import numpy as np
    import torch

    dataset, loader = exp._get_data("test")
    if loader.drop_last or not isinstance(loader.sampler, torch.utils.data.SequentialSampler):
        raise ValueError("Test requires all windows in chronological order")
    expected = TEST_END - TEST_START - exp.args.pred_len + 1
    if len(dataset) != expected:
        raise ValueError("Unexpected ETTh1 split")
    exp.model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for batch in loader:
            pred, true = forward(exp.model, batch, exp.args, exp.device)
            preds.append(pred.cpu().numpy())
            trues.append(true.cpu().numpy())
    return np.concatenate(preds), np.concatenate(trues)


def score(data, pred, true, h):
    """Rebuild the targets directly from CSV, independently of the authors' loader."""
    import numpy as np

    n_windows = TEST_END - TEST_START - h + 1
    if pred.shape != (n_windows, h, 7) or true.shape != pred.shape:
        raise ValueError("Wrong number of windows, hours or channels")
    with data.open(encoding="utf-8") as f:
        header, *rows = csv.reader(f)
    if len(rows) != 17420 or header[1:] != "HUFL HULL MUFL MULL LUFL LULL OT".split():
        raise ValueError("Unexpected ETTh1 columns")
    values = np.asarray([row[1:] for row in rows], dtype=np.float64)
    train = values[:TRAIN_END]
    test = (values[TEST_START:TEST_END] - train.mean(axis=0)) / train.std(axis=0)
    targets = np.lib.stride_tricks.sliding_window_view(test, h, axis=0).swapaxes(1, 2)
    np.testing.assert_allclose(true, targets, atol=1e-6, rtol=1e-6)
    delta = pred.astype(np.float64) - true
    mse = np.mean(delta ** 2)
    mae = np.mean(np.abs(delta))
    if not np.isfinite([mse, mae]).all():
        raise ValueError("Invalid metrics")
    starts = [row[0] for row in rows[TEST_START:TEST_START + n_windows]]
    metrics = dict(
        mse=float(mse), mae=float(mae), shape=list(pred.shape),
        last_batch=len(pred) % BATCH_SIZE or BATCH_SIZE,
        first_start=starts[0], last_start=starts[-1], targets_checked=True,
    )
    return metrics, starts


def probe(exp):
    """Check one optimizer step and replay the incomplete test batch."""
    import torch
    from torch.utils.data import DataLoader, Subset

    args = exp.args
    _, train = exp._get_data("train")
    dataset, test = exp._get_data("test")
    assert train.drop_last and not test.drop_last
    opt = exp._select_optimizer()
    exp.model.train()
    pred, truth = forward(exp.model, next(iter(train)), args, exp.device)
    loss = exp._select_criterion()(pred, truth)
    loss.backward()
    opt.step()

    tail = len(dataset) % args.batch_size
    last_windows = Subset(dataset, range(len(dataset) - tail, len(dataset)))
    batch = next(iter(DataLoader(last_windows, batch_size=BATCH_SIZE)))
    modes = indices(exp.model)
    exp.model.eval()
    with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
        path = Path(tmp) / "weights.pth"
        torch.save(exp.model.state_dict(), path)
        expected = forward(exp.model, batch, args, exp.device)[0]
        fresh = type(exp)(args)
        restore(fresh.model, path, modes, exp.device)
        actual = forward(fresh.model, batch, args, exp.device)[0]
        if not torch.allclose(actual, expected, rtol=1e-5, atol=1e-6):
            raise ValueError("Checkpoint did not restore predictions")
        print("PASS", args.model, "one batch, last test batch", tuple(actual.shape),
              "Fourier lists", len(modes), "replay max difference",
              (actual - expected).abs().max().item())


def train_one(exp, data, folder):
    import numpy as np

    args = exp.args
    modes = indices(exp.model)
    if args.model == "FEDformer" and not modes:
        raise ValueError("Missing Fourier indices")
    write_json(folder / "fourier.json", modes)
    exp.train("best")  # author loop reloads the weights chosen on validation
    pred, true = full_test(exp)
    metrics, starts = score(data, pred, true, args.pred_len)
    np.save(folder / "pred.npy", pred)
    np.save(folder / "true.npy", true)
    (folder / "test_start.csv").write_text("first_forecast_hour\n" + "\n".join(starts) + "\n")
    # EarlyStopping saves the later checkpoint on a tie.
    best = min(range(len(exp.validation)), key=lambda i: (exp.validation[i], -i))
    metrics.update(best_epoch=best + 1, epochs=len(exp.validation), validation=exp.validation)
    return metrics


def read_metrics(folder, job, device="auto"):
    saved = read_json(folder / "metrics.json")
    if device != "auto" and saved["device"] != device:
        raise ValueError(f"{folder.name}: saved on {saved['device']}, requested {device}")
    if saved["device"] == "mps" and job[0] in ("Autoformer", "FEDformer") and not saved.get("contiguous_pool"):
        raise ValueError(f"{folder.name}: old MPS pooling, keep for diagnostics only")
    if (saved["run_id"] != run_id(*job) or read_json(folder / "config.json") != config(job)
            or saved["code"] != CODE or saved["data_sha256"] != DATA_SHA):
        raise ValueError("Saved configuration does not match request")
    return saved


def epoch_losses(folder, metrics):
    log = (folder / "train.log").read_text(encoding="utf-8")
    losses = re.findall(r"Epoch:\s*(\d+), Steps:\s*\d+ \| Train Loss:\s*(\S+) Vali Loss:\s*(\S+)", log)
    if len(losses) != metrics["epochs"]:
        raise ValueError("Epoch count does not match train.log")
    return [(int(epoch), float(train), float(val)) for epoch, train, val in losses]


def validate_cache(folder, job, device="auto"):
    saved = read_metrics(folder, job, device)
    if saved["device"] == "mps":
        losses = epoch_losses(folder, saved)
        # Stop the queue for inspection. Keep the run and its original weights.
        for epoch, train, val in losses:
            if (not math.isfinite(train) or not math.isfinite(val)
                    or train > 100 * losses[0][1] or val > 100 * losses[0][2]):
                raise ValueError(f"Check MPS losses in {folder}/train.log at epoch {epoch}")
    for name in FILES:
        if digest(folder / name) != saved["sha256"][name]:
            raise ValueError(f"Changed artifact: {name}")
    return saved


def _verify_run(exp, folder, data, saved):
    import numpy as np

    modes = read_json(folder / "fourier.json")
    restore(exp.model, folder / "best/checkpoint.pth", modes, exp.device)
    pred, true = full_test(exp)
    metrics, _ = score(data, pred, true, exp.args.pred_len)

    previous = np.load(folder / "pred.npy", allow_pickle=False)
    np.testing.assert_array_equal(true, np.load(folder / "true.npy", allow_pickle=False))
    np.testing.assert_allclose(pred, previous, rtol=1e-5, atol=1e-6)
    for key in ("mse", "mae"):
        np.testing.assert_allclose(metrics[key], saved[key], rtol=1e-5, atol=1e-7)
    print("PASS | max prediction difference", float(np.max(np.abs(pred - previous))))


def _versions(device):
    import torch

    packages = ("torch", "numpy", "pandas", "scikit-learn", "scipy", "matplotlib")
    return dict(
        python=platform.python_version(), system=platform.system(), machine=platform.machine(),
        packages={name: version(name) for name in packages},
        device=device, cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0) if device == "cuda" else None,
    )


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("inputs"))
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--job", type=int, choices=range(1, len(JOBS) + 1), default=1)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps", "auto"], default="auto")
    parser.add_argument("--list", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--probe", action="store_true")
    return parser.parse_args()


def main():
    opts = _parse_args()
    if opts.list:
        for index, job in enumerate(JOBS, 1):
            print(index, run_id(*job))
        return
    job = JOBS[opts.job - 1]
    ident = run_id(*job)
    folder = opts.out.resolve() / ident
    if not opts.probe and folder.exists():
        saved = validate_cache(folder, job, "auto" if opts.verify else opts.device)
        if not opts.verify:
            print("Already saved", ident, "MSE", saved["mse"])
            return
    elif opts.verify:
        raise FileNotFoundError(folder)

    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
    import numpy as np
    import torch

    device = opts.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)
    repo, data = inputs(opts.root.resolve())
    params = config(job)
    args = SimpleNamespace(
        **params, use_gpu=(device == "cuda"), gpu=0,
        root_path=str(data.parent), checkpoints=str(folder),
    )
    started = time.monotonic()
    print(ident, device, flush=True)

    # The two upstream projects both have packages named exp and models.
    with tempfile.TemporaryDirectory() as tmp:
        prepare_source(repo, Path(tmp), args.model == "FEDformer", device)
        from exp.exp_main import Exp_Main

        class Experiment(Exp_Main):
            def _acquire_device(self):
                return torch.device(device)

            def vali(self, dataset, loader, criterion):
                loss = float(super().vali(dataset, loader, criterion))
                if dataset.set_type == 1:  # upstream calls vali() on both validation and test
                    if not np.isfinite(loss):
                        raise ValueError("Non-finite validation loss")
                    self.validation.append(loss)
                    print(f"Epoch {len(self.validation)} | validation MSE {loss:.6f}",
                          file=sys.stderr, flush=True)
                return loss

        random.seed(args.seed)
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        if opts.probe:
            probe(Experiment(args))
            return
        if opts.verify:
            _verify_run(Experiment(args), folder, data, saved)
            return

        # A run is complete only once we have its weights, predictions and metrics.
        folder.parent.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
            stage = Path(tmp)
            args.checkpoints = str(stage)
            write_json(stage / "config.json", params)
            write_json(stage / "versions.json", _versions(device))
            log_path = stage / "train.log"
            try:
                with log_path.open("w", encoding="utf-8", buffering=1) as log, contextlib.redirect_stdout(log):
                    exp = Experiment(args)
                    exp.validation = []
                    metrics = train_one(exp, data, stage)
            except Exception:
                if log_path.exists():
                    log_path.replace(folder.parent / f"{ident}.failed.log")
                raise

            metrics.update(
                run_id=ident, code=CODE, data_sha256=DATA_SHA,
                contiguous_pool=device == "mps" and args.model in ("Autoformer", "FEDformer"),
                runner_sha256=digest(Path(__file__)), device=device,
                seconds=round(time.monotonic() - started, 3),
                finished_utc=datetime.now(timezone.utc).isoformat(),
                sha256={name: digest(stage / name) for name in FILES},
            )
            write_json(stage / "metrics.json", metrics)
            stage.rename(folder)
            print(f"PASS | MSE {metrics['mse']:.7f} | MAE {metrics['mae']:.7f} | {metrics['shape']}")


if __name__ == "__main__":
    main()
