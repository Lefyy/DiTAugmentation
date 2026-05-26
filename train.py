from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from sklearn.metrics import classification_report
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torchvision.models import ResNet18_Weights, resnet18


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ResNet18 on a subset_dataset output")
    parser.add_argument("--dataset-root", required=True, help="Path with train/val/test folders")
    parser.add_argument("--results-dir", default="results", help="Where to save weights, plots and reports")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def build_datasets(dataset_root: Path):
    imagenet_mean = (0.485, 0.456, 0.406)
    imagenet_std = (0.229, 0.224, 0.225)
    train_tfms = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
        ]
    )
    eval_tfms = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
        ]
    )

    train_ds = ImageFolder(root=dataset_root / "train", transform=train_tfms)
    val_ds = ImageFolder(root=dataset_root / "val", transform=eval_tfms)
    test_ds = ImageFolder(root=dataset_root / "test", transform=eval_tfms)
    return train_ds, val_ds, test_ds


def run_epoch(model, loader, criterion, optimizer, device: torch.device):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_samples += labels.size(0)

    return total_loss / total_samples, total_correct / total_samples


@torch.no_grad()
def evaluate(model, loader, criterion, device: torch.device):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    all_preds: list[int] = []
    all_labels: list[int] = []

    for images, labels in loader:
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
    dataset_root = Path(args.dataset_root)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds, test_ds = build_datasets(dataset_root)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    device = torch.device(args.device)
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, len(train_ds.classes))
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    train_losses: list[float] = []
    val_losses: list[float] = []
    train_accs: list[float] = []
    val_accs: list[float] = []
    best_val_loss = float("inf")
    best_model_path = results_dir / "best_resnet18.pt"

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_model_path)
            print(f"Saved best model with val_loss={val_loss:.4f} to {best_model_path}")

    model.load_state_dict(torch.load(best_model_path, map_location=device))
    _, _, y_true, y_pred = evaluate(model, test_loader, criterion, device)

    save_plot(train_accs, val_accs, "Accuracy", results_dir / "accuracy_curve.png")
    save_plot(train_losses, val_losses, "Loss", results_dir / "loss_curve.png")
    save_classification_table(y_true, y_pred, train_ds.classes, results_dir / "classification_report.csv")


if __name__ == "__main__":
    main()
