"""Train a Vision Transformer on MNIST, Fashion-MNIST, or AT&T Faces."""

import argparse
import math
import os
import time

import yaml
import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR

from model import VisionTransformer
from data import get_loaders, ATT_FACES_IMG_SIZE, ATT_FACES_NUM_CLASSES
from hardware import simulate_device_states, quantize_to_device, get_confusion_matrix_data
from qat import convert_to_qat
from plotting import (
    plot_history,
    plot_hardware_results,
    generate_notebook_end_plots,
    generate_publication_style_plots,
)

CONFIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs")


# ── Training / Evaluation ─────────────────────────────────────────────────────


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    running_loss = 0.0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        logits = model(imgs)
        running_loss += F.cross_entropy(logits, labels, reduction="sum").item()
        correct += (logits.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return running_loss / total, correct / total


def train_one_epoch(model, loader, optimizer, scheduler, device, epoch, label_smoothing=0.0):
    model.train()
    running_loss = 0.0
    correct = total = 0
    t0 = time.perf_counter()

    for batch_idx, (imgs, labels) in enumerate(loader):
        imgs, labels = imgs.to(device), labels.to(device)
        logits = model(imgs)
        loss = F.cross_entropy(logits, labels, label_smoothing=label_smoothing)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()

        running_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(1) == labels).sum().item()
        total += labels.size(0)

    dt = time.perf_counter() - t0
    return running_loss / total, correct / total, dt


DATASET_META = {
    "mnist":     dict(img_size=28, num_classes=10),
    "fashion":   dict(img_size=28, num_classes=10),
    "att_faces": dict(img_size=ATT_FACES_IMG_SIZE, num_classes=ATT_FACES_NUM_CLASSES),
}


def select_device():
    """Prefer CUDA, then Apple Silicon MPS, with CPU as a fallback."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_config(dataset_name):
    """Load dataset config from configs/<dataset>.yaml."""
    cfg_path = os.path.join(CONFIG_DIR, f"{dataset_name}.yaml")
    with open(cfg_path) as f:
        return yaml.safe_load(f)


# ── Main ──────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Train ViT on MNIST / Fashion-MNIST / AT&T Faces")
    parser.add_argument("--dataset", choices=["mnist", "fashion", "att_faces"], default="mnist")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--warmup-epochs", type=int, default=None)
    parser.add_argument("--label-smoothing", type=float, default=None)
    parser.add_argument("--patch-size", type=int, default=None)
    parser.add_argument("--embed-dim", type=int, default=None)
    parser.add_argument("--depth", type=int, default=None)
    parser.add_argument("--num-heads", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--qat", action="store_true", help="Enable Quantization-Aware Training with Straight-Through Estimator")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints", help="Directory for saving model checkpoints")
    parser.add_argument("--plot-dir", type=str, default="plots", help="Directory to save training plots")
    args = parser.parse_args()

    cfg = load_config(args.dataset)
    for key, val in cfg.items():
        arg_key = key.replace("-", "_")
        if getattr(args, arg_key, None) is None:
            setattr(args, arg_key, val)

    meta = DATASET_META[args.dataset]
    img_size = meta["img_size"]
    num_classes = meta["num_classes"]

    device = select_device()
    torch.set_float32_matmul_precision("high")
    mode_tag = "QAT" if args.qat else "Standard"
    print(f"Device: {device} | Dataset: {args.dataset.upper()} | Mode: {mode_tag}")
    print(f"Config: depth={args.depth}, embed_dim={args.embed_dim}, patch_size={args.patch_size}, "
          f"batch_size={args.batch_size}, lr={args.lr}, dropout={args.dropout}")

    train_loader, test_loader = get_loaders(
        args.dataset,
        args.batch_size,
        args.num_workers,
        pin_memory=device.type == "cuda",
    )

    G_pot, G_dep, hw_states = simulate_device_states(num_pulses=30)

    model = VisionTransformer(
        img_size=img_size,
        patch_size=args.patch_size,
        in_channels=1,
        num_classes=num_classes,
        embed_dim=args.embed_dim,
        depth=args.depth,
        num_heads=args.num_heads,
        dropout=args.dropout,
    )

    if args.qat:
        print(f"Converting model to QAT with {len(hw_states)} hardware states (STE)")
        convert_to_qat(model, hw_states)

    model = model.to(device)

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model params: {num_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.epochs * len(train_loader)
    warmup_steps = args.warmup_epochs * len(train_loader)

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = LambdaLR(optimizer, lr_lambda)

    history = {
        "train_loss": [], "train_acc": [],
        "val_loss": [], "val_acc": [], "hardware_acc": [], "lr": [],
    }

    best_acc = 0.0
    best_state = None
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc, dt = train_one_epoch(
            model, train_loader, optimizer, scheduler, device, epoch,
            label_smoothing=args.label_smoothing,
        )
        val_loss, val_acc = evaluate(model, test_loader, device)
        if args.qat:
            # QAT evaluates with device-state weights in every forward pass.
            hardware_acc = val_acc
        else:
            epoch_quantized = quantize_to_device(model, hw_states)
            _, hardware_acc = evaluate(epoch_quantized, test_loader, device)
            del epoch_quantized

        is_best = val_acc > best_acc
        if is_best:
            best_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        lr_now = scheduler.get_last_lr()[0]
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["hardware_acc"].append(hardware_acc)
        history["lr"].append(lr_now)

        print(
            f"Epoch {epoch:>3}/{args.epochs} | "
            f"train loss {train_loss:.4f}  acc {train_acc:.4f} | "
            f"val loss {val_loss:.4f}  acc {val_acc:.4f} | "
            f"hardware acc {hardware_acc:.4f} {'*' if is_best else ' '} | "
            f"lr {lr_now:.2e} | {dt:.1f}s"
        )

    print(f"\nBest val accuracy: {best_acc:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)

    suffix = "_qat" if args.qat else ""
    plot_dir = os.path.join(args.plot_dir, args.dataset + suffix)
    os.makedirs(plot_dir, exist_ok=True)

    plot_history(history, args.dataset + (" (QAT)" if args.qat else ""), plot_dir)

    if args.qat:
        # ── QAT mode: the trained model already uses quantized weights ──
        print("\n--- QAT Hardware Evaluation ---")
        _, qat_acc = evaluate(model, test_loader, device)
        print(f"QAT Model Accuracy (Hardware-equivalent): {qat_acc*100:.2f}%")

        # Verify by post-hoc quantizing the shadow weights (should match)
        print("Verifying: post-hoc quantizing shadow weights...")
        quantized_vit = quantize_to_device(model, hw_states)
        _, posthoc_acc = evaluate(quantized_vit, test_loader, device)
        print(f"Shadow Weights Post-hoc Quantized:        {posthoc_acc*100:.2f}%")
        print(f"QAT vs Post-hoc difference:               {abs(qat_acc - posthoc_acc)*100:.2f}%")

        conf_matrix = get_confusion_matrix_data(model, test_loader, device)
        plot_hardware_results(
            G_pot, G_dep, hw_states, qat_acc, posthoc_acc, conf_matrix, plot_dir,
            acc_labels=["QAT Trained\n(Hardware-in-Loop)", "Shadow Weights\nPost-hoc Quantized"],
        )
        generate_notebook_end_plots(model, test_loader, device, plot_dir)
        generate_publication_style_plots(
            model, test_loader, device, history, plot_dir, trajectory_mode="qat"
        )
    else:
        # ── Standard mode: post-hoc quantization ──
        print("\n--- Simulating Hardware Deployment ---")
        print(f"Using {len(hw_states)} discrete conductance states from device curves.")

        print("Quantizing ViT weights to physical device states...")
        quantized_vit = quantize_to_device(model, hw_states)

        print("Evaluating physical hardware model...")
        _, quant_acc = evaluate(quantized_vit, test_loader, device)
        print(f"Ideal FP32 Accuracy:  {best_acc*100:.2f}%")
        print(f"Quantized Accuracy:   {quant_acc*100:.2f}%")
        print(f"Accuracy Drop:        {(best_acc - quant_acc)*100:.2f}%")

        conf_matrix = get_confusion_matrix_data(quantized_vit, test_loader, device)
        plot_hardware_results(G_pot, G_dep, hw_states, best_acc, quant_acc, conf_matrix, plot_dir)

        generate_notebook_end_plots(model, test_loader, device, plot_dir)
        generate_publication_style_plots(
            quantized_vit, test_loader, device, history, plot_dir,
            trajectory_mode="standard",
        )

    # ── Save checkpoint ──────────────────────────────────────────────────────
    mode_str = "qat" if args.qat else "standard"
    ckpt_dir = args.checkpoint_dir
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, f"{args.dataset}_{mode_str}.pt")

    checkpoint = {
        "model_state_dict": best_state,
        "config": {
            "img_size": img_size,
            "patch_size": args.patch_size,
            "embed_dim": args.embed_dim,
            "depth": args.depth,
            "num_heads": args.num_heads,
            "num_classes": num_classes,
            "dropout": args.dropout,
        },
        "qat": args.qat,
        "hw_states": hw_states,
        "best_val_acc": best_acc,
        "history": history,
        "dataset": args.dataset,
    }
    torch.save(checkpoint, ckpt_path)
    print(f"\nCheckpoint saved to {ckpt_path}")


if __name__ == "__main__":
    main()
