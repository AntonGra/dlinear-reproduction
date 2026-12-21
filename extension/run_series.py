"""Run a small ETTh1 series. Only complete, checked results count towards the summary."""
import argparse
import csv
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from window_experiment import (JOBS, SEEDS, TEST_END, TEST_START, digest, epoch_losses,
                               read_json, read_metrics, run_id, validate_cache)

SCRIPT = Path(__file__).with_name("window_experiment.py")
GRID = SCRIPT.with_name("jobs.csv")


def read_plan():
    with GRID.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    jobs = {}
    for row in rows:
        number = int(row["job"])
        jobs[number] = (row["model"], int(row["history"]), int(row["horizon"]), int(row["seed"]))
    if len(rows) != len(JOBS) or jobs != dict(enumerate(JOBS, 1)):
        raise ValueError("Check jobs.csv against the registered grid")
    return jobs


def write_csv(path, columns, rows):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8",
                                     newline="", delete=False) as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(rows)
    Path(f.name).replace(path)


def verified(folder):
    marker = folder / "verified.txt"
    return marker.exists() and marker.read_text() == digest(folder / "metrics.json")


def summary(out, jobs):
    # Rebuild from individual runs, even if the previous session stopped before writing CSV.
    rows, groups = [], {}
    for i, job in jobs.items():
        folder = out / run_id(*job)
        if not folder.exists():
            continue
        model, history, horizon, seed = job
        m = read_metrics(folder, job)
        if not m["targets_checked"] or m["shape"] != [TEST_END - TEST_START - horizon + 1, horizon, 7]:
            raise ValueError(f"Check saved run {folder.name}")
        checked = verified(folder)
        rows.append([i, *job, m["mse"], m["mae"], m["best_epoch"], m["seconds"],
                     m["device"], folder.name, checked, (folder / "clearml.zip").is_file()])
        if checked:
            groups.setdefault((model, history, horizon), {})[seed] = m
    write_csv(out / "all_results.csv",
              "job model history horizon seed mse mae best_epoch seconds device run_id verified clearml_saved".split(), rows)

    averages = []
    for key, runs in groups.items():
        if set(runs) == set(SEEDS):
            row = [*key, len(runs)]
            for metric in ("mse", "mae"):
                values = [runs[s][metric] for s in SEEDS]
                row.extend([statistics.mean(values), statistics.stdev(values)])
            averages.append(row)
    write_csv(out / "by_window.csv",
              "model history horizon seeds mse_mean mse_sd mae_mean mae_sd".split(), averages)
    print(f"Сохранено обучений {len(rows)} из {len(jobs)}. Полных троек по сидам — {len(averages)}.", flush=True)


def save_log(folder, metrics):
    """Export the authors' epoch log after saving the model. No account is needed."""
    from clearml import Task

    archive = folder / "clearml.zip"
    if archive.exists():
        with zipfile.ZipFile(archive) as z:
            if z.testzip() is not None or "metrics.jsonl" not in z.namelist():
                raise ValueError(f"Check {archive}")
        return
    losses = epoch_losses(folder, metrics)

    Task.set_offline(True)
    task = Task.init(project_name="D2 DLinear", task_name=folder.name, reuse_last_task_id=False,
                     auto_connect_arg_parser=False, auto_connect_frameworks=False,
                     auto_resource_monitoring=False, auto_connect_streams=False)
    try:
        task.connect(read_json(folder / "config.json"), name="config")
        task.connect(read_json(folder / "versions.json"), name="versions")
        logger = task.get_logger()
        for epoch, train, val in losses:
            logger.report_scalar("MSE", "train", train, iteration=epoch)
            logger.report_scalar("MSE", "validation", val, iteration=epoch)
        for key in ("mse", "mae", "best_epoch", "seconds"):
            logger.report_single_value(key, metrics[key])
        session = Path(task.get_offline_mode_folder()).with_suffix(".zip")
    finally:
        task.close()
    partial = archive.with_suffix(".part")
    shutil.copyfile(session, partial)
    if digest(session) != digest(partial):
        raise IOError("ClearML export is incomplete")
    with zipfile.ZipFile(partial) as z:
        if z.testzip() is not None or "metrics.jsonl" not in z.namelist():
            raise ValueError("Missing ClearML metrics")
    partial.replace(archive)


def require_drive(out):
    mount = Path("/content/drive")
    if not mount.is_mount() or not (mount / "MyDrive").is_dir() or mount not in out.parents:
        raise RuntimeError("Google Drive отключён. Повтори подключение и запуск.")


def run_series(args):
    jobs = read_plan()
    out = args.out.resolve()
    if args.drive:
        require_drive(out)
    out.mkdir(parents=True, exist_ok=True)
    if args.summary:
        for job in jobs.values():
            folder = out / run_id(*job)
            if folder.exists():
                validate_cache(folder, job)
        summary(out, jobs)
        return
    if args.clearml:
        os.environ["CLEARML_OFFLINE_MODE"] = "1"
        import clearml  # fail before training if the SDK is missing

    for number in args.jobs:
        if args.drive:
            require_drive(out)
        job = jobs[number]
        folder = out / run_id(*job)
        cmd = [sys.executable, "-B", "-u", str(SCRIPT), "--root", str(args.root),
               "--job", str(number), "--device", args.device]
        if folder.exists():
            metrics = validate_cache(folder, job, args.device)
            print(f"№ {number} уже сохранён. Пропускаем обучение.", flush=True)
        else:
            print(f"№ {number} · {folder.name}", flush=True)
            # Do not train against the mounted drive. Keep the local copy until the copy passes.
            work = args.work.resolve()
            if work == out:
                raise ValueError("Choose different directories for --work and --out")
            subprocess.run(cmd + ["--out", str(work)], check=True)
            local = work / folder.name
            validate_cache(local, job, args.device)
            if args.drive:
                require_drive(out)
            with tempfile.TemporaryDirectory(dir=out, prefix=".copy-") as tmp:
                stage = Path(tmp)
                shutil.copytree(local, stage, dirs_exist_ok=True)
                metrics = validate_cache(stage, job)
                stage.rename(folder)
            print(f"№ {number} сохранён.", flush=True)
        if metrics["runner_sha256"] != digest(SCRIPT):
            print(f"№ {number} получен другой версией window_experiment.py.", flush=True)
        try:
            if args.clearml:
                save_log(folder, metrics)
            if args.verify and not verified(folder):
                subprocess.run(cmd + ["--out", str(out), "--verify"], check=True)
                (folder / "verified.txt").write_text(digest(folder / "metrics.json"))
        finally:
            # The trained model is already safe even if log export or replay failed.
            summary(out, jobs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("d2_inputs"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument("--device", choices=["cpu", "cuda", "mps", "auto"], default="auto")
    parser.add_argument("--drive", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--clearml", action="store_true", help="Save ClearML sessions offline")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--jobs", type=int, nargs="+", choices=range(1, len(JOBS) + 1))
    action.add_argument("--summary", action="store_true")
    run_series(parser.parse_args())

