from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from sklearn.metrics import classification_report
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.transforms import v2
from torchvision.datasets import ImageFolder
from torchvision.models import resnet18

from experiment_control import ExperimentPaused, PAUSED_EXIT, Runtime


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ResNet18 on a subset_dataset output")
    parser.add_argument("--dataset-root", required=True, help="Path with train/val/test folders")
    parser.add_argument("--results-dir", default="results", help="Where to save weights, plots and reports")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--randaugment", action="store_true", help="Enable RandAugment for train transforms")
    parser.add_argument("--mixup-alpha", type=float, default=0.0, help="MixUp alpha. 0 disables MixUp")
    parser.add_argument("--cutmix-alpha", type=float, default=0.0, help="CutMix alpha. 0 disables CutMix")
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=15,
        help="Stop if val_loss does not improve for N epochs. 0 disables early stopping",
    )
    parser.add_argument(
        "--early-stopping-min-delta",
        type=float,
        default=0.0,
        help="Minimum val_loss decrease to count as an improvement",
    )
    return parser.parse_args()


def build_datasets(dataset_root: Path, use_randaugment: bool):
    imagenet_mean = (0.485, 0.456, 0.406)
    imagenet_std = (0.229, 0.224, 0.225)
    train_tfm_list = [transforms.Resize((160, 160)), transforms.RandomHorizontalFlip()]
    if use_randaugment:
        train_tfm_list.append(transforms.RandAugment())
    train_tfm_list.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
        ]
    )
    train_tfms = transforms.Compose(train_tfm_list)
    eval_tfms = transforms.Compose(
        [
            transforms.Resize((160, 160)),
            transforms.ToTensor(),
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
        ]
    )

    train_ds = ImageFolder(root=dataset_root / "train", transform=train_tfms)
    val_ds = ImageFolder(root=dataset_root / "val", transform=eval_tfms)
    test_ds = ImageFolder(root=dataset_root / "test", transform=eval_tfms)
    return train_ds, val_ds, test_ds


def run_epoch(model, loader, criterion, optimizer, device: torch.device, batch_augment=None,
              runtime=None, progress=None):
    model.train()
    if progress is None:
        progress = {"loss": 0.0, "correct": 0, "samples": 0}

    for images, labels in loader:
        started = time.monotonic()
        images = images.to(device)
        labels = labels.to(device)
        if batch_augment is not None:
            labels = nn.functional.one_hot(labels, num_classes=model.fc.out_features).float()
            images, labels = batch_augment(images, labels)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        progress["loss"] += loss.item() * labels.size(0)
        target_labels = labels.argmax(dim=1) if labels.ndim == 2 else labels
        progress["correct"] += (logits.argmax(dim=1) == target_labels).sum().item()
        progress["samples"] += labels.size(0)
        if runtime is not None:
            runtime.yield_gpu(started)
            runtime.check_pause()

    return progress["loss"] / progress["samples"], progress["correct"] / progress["samples"]


def managed_train_loader(dataset, batch_size: int, seed: int, epoch: int, samples_seen: int):
    sample_rng = torch.Generator().manual_seed(seed + epoch)
    order = torch.randperm(len(dataset), generator=sample_rng).tolist()
    # DataLoader also draws a worker base seed, even with zero workers.
    # Give it a separate generator so that resuming preserves augmentation RNG.
    remaining = Subset(dataset, order[samples_seen:])
    return DataLoader(remaining, batch_size=batch_size, num_workers=0, generator=sample_rng)


def atomic_save(payload, path: Path) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


@torch.no_grad()
def evaluate(model, loader, criterion, device: torch.device, runtime=None):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    all_preds: list[int] = []
    all_labels: list[int] = []

    for images, labels in loader:
        if runtime is not None:
            runtime.check_pause()
        started = time.monotonic()
        images = images.to(device)
        labels = labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)

        preds = logits.argmax(dim=1)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

        total_loss += loss.item() * labels.size(0)
        total_correct += (preds == labels).sum().item()
        total_samples += labels.size(0)
        if runtime is not None:
            runtime.yield_gpu(started)
            runtime.check_pause()

    return total_loss / total_samples, total_correct / total_samples, all_labels, all_preds


def save_plot(values_train: list[float], values_val: list[float], ylabel: str, path: Path) -> None:
    plt.figure(figsize=(8, 5))
    epochs = list(range(1, len(values_train) + 1))
    plt.plot(epochs, values_train, label=f"train_{ylabel.lower()}")
    plt.plot(epochs, values_val, label=f"val_{ylabel.lower()}")
    plt.xlabel("epoch")
    plt.ylabel(ylabel.lower())
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def save_classification_table(y_true: list[int], y_pred: list[int], class_names: list[str], path: Path) -> None:
    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)
    rows = ["precision", "recall", "f1-score", "support"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["class"] + rows)
        for class_name in class_names:
            class_row = report[class_name]
            writer.writerow([class_name] + [class_row[r] for r in rows])
        for summary_key in ("accuracy", "macro avg", "weighted avg"):
            summary_row = report[summary_key]
            if summary_key == "accuracy":
                writer.writerow([summary_key, summary_row, summary_row, summary_row, report["weighted avg"]["support"]])
            else:
                writer.writerow([summary_key] + [summary_row[r] for r in rows])


def main() -> None:
    args = parse_args()
    runtime = Runtime()
    runtime.check_pause()
    device = torch.device(args.device)
    runtime.configure(torch, device)
    if args.seed is not None:
        torch.manual_seed(args.seed)
    dataset_root = Path(args.dataset_root)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds, test_ds = build_datasets(dataset_root, args.randaugment)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    eval_generator = torch.Generator().manual_seed(0) if runtime.managed else None
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, generator=eval_generator,
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, generator=eval_generator,
    )

    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(train_ds.classes))
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    batch_augment = None
    mix_transforms = []
    if args.mixup_alpha > 0:
        mix_transforms.append(v2.MixUp(num_classes=len(train_ds.classes), alpha=args.mixup_alpha))
    if args.cutmix_alpha > 0:
        mix_transforms.append(v2.CutMix(num_classes=len(train_ds.classes), alpha=args.cutmix_alpha))
    if mix_transforms:
        batch_augment = v2.RandomChoice(mix_transforms)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_model_path = results_dir / "best_resnet18.pt"
    resume_path = results_dir / "training_state.pt"
    state = {"epoch": 1, "best_val_loss": float("inf"), "epochs_without_improvement": 0,
             "progress": {"loss": 0.0, "correct": 0, "samples": 0}}
    if runtime.managed and resume_path.exists():
        saved = torch.load(resume_path, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        history = saved["history"]
        state = saved["state"]
        torch.set_rng_state(saved["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(saved["cuda_rng"], device)
        print(f"Resuming epoch {state['epoch']} after {state['progress']['samples']} samples.")

    def save_training_state():
        atomic_save({
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "state": state,
            "history": history,
            "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        }, resume_path)

    def reached_patience():
        return (args.early_stopping_patience > 0
                and state["epochs_without_improvement"] >= args.early_stopping_patience)

    try:
        while state["epoch"] <= args.epochs and not reached_patience():
            runtime.check_pause()
            epoch = state["epoch"]
            progress = state["progress"]
            if runtime.managed:
                train_loader = managed_train_loader(
                    train_ds, args.batch_size, args.seed if args.seed is not None else 42,
                    epoch, progress["samples"],
                )
            train_loss, train_acc = run_epoch(
                model, train_loader, criterion, optimizer, device,
                batch_augment=batch_augment, runtime=runtime if runtime.managed else None, progress=progress,
            )
            val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device, runtime=runtime)

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["train_acc"].append(train_acc)
            history["val_acc"].append(val_acc)

            print(
                f"Epoch {epoch}/{args.epochs} | "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
            )

            if val_loss < state["best_val_loss"] - args.early_stopping_min_delta:
                state["best_val_loss"] = val_loss
                state["epochs_without_improvement"] = 0
                if runtime.managed:
                    atomic_save(model.state_dict(), best_model_path)
                else:
                    torch.save(model.state_dict(), best_model_path)
                print(f"Saved best model with val_loss={val_loss:.4f} to {best_model_path}")
            else:
                state["epochs_without_improvement"] += 1

            state["epoch"] += 1
            state["progress"] = {"loss": 0.0, "correct": 0, "samples": 0}
            if runtime.managed:
                save_training_state()
            if reached_patience():
                print(
                    f"Early stopping at epoch {epoch}: no val_loss improvement "
                    f"for {args.early_stopping_patience} epoch(s)"
                )

    except ExperimentPaused:
        save_training_state()
        raise

    runtime.check_pause()
    model.load_state_dict(torch.load(best_model_path, map_location=device, weights_only=True))
    _, _, y_true, y_pred = evaluate(model, test_loader, criterion, device, runtime=runtime)

    save_plot(history["train_acc"], history["val_acc"], "Accuracy", results_dir / "accuracy_curve.png")
    save_plot(history["train_loss"], history["val_loss"], "Loss", results_dir / "loss_curve.png")
    save_classification_table(y_true, y_pred, train_ds.classes, results_dir / "classification_report.csv")


if __name__ == "__main__":
    try:
        main()
    except ExperimentPaused:
        raise SystemExit(PAUSED_EXIT) from None
