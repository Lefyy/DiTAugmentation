"""Run an augmentation experiment with a pause file and resumable training."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from experiment_control import PAUSED_EXIT

ROOT = Path(__file__).resolve().parent


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest="action", required=True)
    for name in ("run", "resume", "pause", "status"):
        action = actions.add_parser(name)
        action.add_argument("--output", type=Path, required=True)
        if name in ("run", "resume"):
            action.add_argument("--cpu-threads", type=int, default=2)
            action.add_argument("--vram-mib", type=int, default=5120)
            action.add_argument("--gpu-duty", type=float, default=35)
    start = actions.choices["run"]
    start.add_argument("--dataset", type=Path, required=True, help="ImageFolder source with class folders")
    start.add_argument("--generators", nargs="+", choices=("dit", "biggan", "ddpm"), default=["dit"])
    start.add_argument("--mix-percent", type=float, default=25)
    start.add_argument("--images-per-class", type=int, default=500)
    start.add_argument("--epochs", type=int, default=150)
    start.add_argument("--train-batch-size", type=int, default=8)
    start.add_argument("--generation-batch-size", type=int, default=1)
    start.add_argument("--inference-steps", type=int, default=15)
    start.add_argument("--seed", type=int, default=42)
    start.add_argument("--device", default="cuda")
    return cli


def stages(output: Path, config: dict, device: str):
    subset = output / "subset"
    seed = str(config["seed"])
    yield "split", [
        "subset_dataset.py", "--dataset-root", config["dataset"], "--output-root", str(subset),
        "--images-per-class", str(config["images_per_class"]), "--train-ratio", "0.7",
        "--val-ratio", "0.15", "--test-ratio", "0.15", "--seed", seed,
    ]

    train_options = [
        "--batch-size", str(config["train_batch_size"]), "--epochs", str(config["epochs"]),
        "--device", device, "--num-workers", "0", "--seed", seed,
    ]
    yield "train_baseline", [
        "train.py", "--dataset-root", str(subset), "--results-dir", str(output / "baseline"),
        *train_options,
    ]
    for generator in config["generators"]:
        generated = output / f"generated_{generator}"
        mixed = output / f"mixed_{generator}"
        yield f"generate_{generator}", [
            "-m", "augmentation.main", "--dataset", str(subset / "train"),
            "--output-root", str(generated), "--generator", generator, "--device", device,
            "--classifier-batch-size", "4", "--generation-batch-size", str(config["generation_batch_size"]),
            "--num-inference-steps", str(config["inference_steps"]), "--seed", seed, "--skip-existing",
        ]
        yield f"mix_{generator}", [
            "mix_datasets.py", "--primary-dataset-root", str(subset),
            "--secondary-dataset-root", str(generated), "--output-root", str(mixed),
            "--mix-percent", str(config["mix_percent"]), "--seed", seed,
        ]
        yield f"train_{generator}", [
            "train.py", "--dataset-root", str(mixed), "--results-dir", str(output / generator),
            *train_options,
        ]


def run(output: Path, args: argparse.Namespace) -> int:
    from filelock import FileLock, Timeout

    config_path = output / "config.json"
    state_path = output / "status.json"
    pause = output / "pause.request"
    output.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(str(output / "run.lock"), timeout=0):
            if args.action == "run":
                if config_path.exists():
                    raise ValueError("This run already exists. Use resume or choose a new output directory.")
                dataset = args.dataset.resolve()
                if not dataset.is_dir():
                    raise ValueError(f"Dataset directory does not exist: {dataset}")
                if not 0 <= args.mix_percent <= 100:
                    raise ValueError("--mix-percent must be between 0 and 100")
                positive_settings = ("images_per_class", "epochs", "train_batch_size",
                                     "generation_batch_size", "inference_steps")
                if any(getattr(args, name) <= 0 for name in positive_settings):
                    raise ValueError("Dataset size, epochs, batch sizes and inference steps must be positive.")
                config = {
                    "dataset": str(dataset),
                    "generators": list(dict.fromkeys(args.generators)),
                    "mix_percent": args.mix_percent,
                    "seed": args.seed,
                    "device": args.device,
                    **{name: getattr(args, name) for name in positive_settings},
                }
                write_json(config_path, config)
                state = {"status": "ready", "stage": None, "completed": []}
                write_json(state_path, state)
            else:
                config = read_json(config_path)
                state = read_json(state_path) if state_path.exists() else {"completed": []}

            pause.unlink(missing_ok=True)
            env = os.environ.copy()
            env.update({
                "DIT_EXPERIMENT_PAUSE": str(pause),
                "DIT_EXPERIMENT_CPU_THREADS": str(args.cpu_threads),
                "DIT_EXPERIMENT_VRAM_MIB": str(args.vram_mib),
                "DIT_EXPERIMENT_GPU_DUTY": str(args.gpu_duty),
                "OMP_NUM_THREADS": str(args.cpu_threads),
                "MKL_NUM_THREADS": str(args.cpu_threads),
                "OPENBLAS_NUM_THREADS": str(args.cpu_threads),
            })
            flags = subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 0
            for name, command in stages(output, config, config["device"]):
                if name in state["completed"]:
                    continue
                state.update(status="running", stage=name)
                write_json(state_path, state)
                if pause.exists():
                    code = PAUSED_EXIT
                else:
                    print(f"[{name}] Starting", flush=True)
                    code = subprocess.run(
                        [sys.executable, "-u", *command], cwd=ROOT, env=env, creationflags=flags,
                    ).returncode
                if code == PAUSED_EXIT:
                    state["status"] = "paused"
                    write_json(state_path, state)
                    print(f"Paused at {name}. Run resume with the same --output.", flush=True)
                    return 0
                if code != 0:
                    state["status"] = "failed"
                    write_json(state_path, state)
                    print(f"{name} exited with code {code}. Resume will retry this stage.", file=sys.stderr)
                    return 1
                state["completed"].append(name)
                write_json(state_path, state)

            state.update(status="finished", stage=None)
            write_json(state_path, state)
            print("Experiment finished.", flush=True)
            return 0
    except Timeout as exc:
        raise ValueError("This experiment is already running.") from exc


def main() -> int:
    cli = parser()
    args = cli.parse_args()
    output = args.output.resolve()
    try:
        if args.action == "pause":
            if not (output / "config.json").exists():
                raise ValueError("Experiment not found.")
            (output / "pause.request").touch()
            print("Pause requested. The current unit of work will finish first.")
        elif args.action == "status":
            print(json.dumps(read_json(output / "status.json"), indent=2))
        else:
            if args.cpu_threads < 1 or args.vram_mib < 1 or not 0 < args.gpu_duty <= 100:
                raise ValueError("CPU threads and VRAM must be positive, and GPU duty must be in (0, 100].")
            return run(output, args)
    except (OSError, ValueError) as exc:
        cli.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
