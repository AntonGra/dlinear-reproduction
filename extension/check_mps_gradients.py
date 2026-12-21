"""Compare Autoformer on CPU and MPS without taking an optimizer step."""
import argparse
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

from window_experiment import JOBS, config, forward, inputs, prepare_source


def compute(model, batch, args, device):
    model.to(device).train()
    # Keep training-time autocorrelation, disable only the random masks.
    for layer in model.modules():
        if isinstance(layer, torch.nn.Dropout):
            layer.eval()
    model.zero_grad(set_to_none=True)
    forecast, target = forward(model, batch, args, device)
    torch.nn.functional.mse_loss(forecast, target).backward()
    grads = [p.grad.detach().cpu().flatten() for p in model.parameters() if p.grad is not None]
    return forecast.detach().cpu(), torch.cat(grads)


def compare(number, data):
    from data_provider.data_factory import data_provider
    from models.Autoformer import Model

    args = SimpleNamespace(**config(JOBS[number - 1]), root_path=str(data.parent))
    torch.manual_seed(args.seed)
    model = Model(args).float()
    batch = next(iter(data_provider(args, "train")[1]))
    cpu = compute(model, batch, args, "cpu")
    mps = compute(model, batch, args, "mps")
    for name, reference, actual in zip(("forecast", "gradient"), cpu, mps):
        error = ((actual - reference).norm() / reference.norm()).item()
        print(f"Job {number} ({args.seq_len} -> {args.pred_len}), batch {len(batch[0])}, "
              f"{name} relative L2 error {error:.8g}")
        if not error < 1e-4:
            raise ValueError(f"Check {name} on MPS before training")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("d2_inputs"))
    opts = parser.parse_args()
    torch.set_num_threads(4)
    repo, data = inputs(opts.root.resolve())
    with tempfile.TemporaryDirectory() as tmp:
        prepare_source(repo, Path(tmp), fed=False, device="mps")
        for number in (38, 52):
            compare(number, data)
            torch.mps.empty_cache()
