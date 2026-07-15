"""Train both Standard and QAT models on the same dataset and generate comparison plots."""

import argparse
import math
import os
import time

import torch
from torch.optim.lr_scheduler import LambdaLR

from model import VisionTransformer
from data import get_loaders, ATT_FACES_IMG_SIZE, ATT_FACES_NUM_CLASSES
from hardware import simulate_device_states, quantize_to_device, get_confusion_matrix_data
from qat import convert_to_qat
from train_vit import (
    DATASET_META,
    evaluate,
    load_config,
    select_device,
    train_one_epoch,
)
from plotting import (
    plot_history,
    plot_hardware_results,
    generate_notebook_end_plots,
    generate_publication_style_plots,
    plot_qat_comparison,
)


def build_model(args, img_size, num_classes):
    return VisionTransformer(
        img_size=img_size,
        patch_size=args.patch_size,
        in_channels=1,
        num_classes=num_classes,
        embed_dim=args.embed_dim,
        depth=args.depth,
        num_heads=args.num_heads,
        dropout=args.dropout,
    )


def train_model(
    model,
    train_loader,
    test_loader,
    args,
    device,
    hw_states,
    qat=False,
    tag="",
):
    """Returns (history, best_acc, best_state_dict)."""
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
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
        if qat:
            hardware_acc = val_acc
        else:
            epoch_quantized = quantize_to_device(model, hw_states)
            _, hardware_acc = evaluate(epoch_quantized, test_loader, device)
            del epoch_quantized

        is_best = val_acc > best_acc
        if is_best:
            best_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["hardware_acc"].append(hardware_acc)
        history["lr"].append(scheduler.get_last_lr()[0])

        print(
            f"  [{tag:>3s}] Epoch {epoch:>3}/{args.epochs} | "
            f"train {train_acc:.4f} | val {val_acc:.4f} | "
            f"hardware {hardware_acc:.4f} "
            f"{'*' if is_best else ' '} | {dt:.1f}s"
        )

    return history, best_acc, best_state


def main():
    parser = argparse.ArgumentParser(
        description="Compare Standard vs QAT training on the same dataset"
    )
    parser.add_argument("--dataset", choices=["mnist", "fashion", "att_faces"],
                        default="mnist")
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
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints",
                        help="Directory for saving model checkpoints")
    parser.add_argument("--plot-dir", type=str, default="plots")
    parser.add_argument("--seed", type=int, default=42)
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
    print(f"Device: {device} | Dataset: {args.dataset.upper()}")
    print(f"Config: depth={args.depth}, embed_dim={args.embed_dim}, "
          f"patch_size={args.patch_size}, epochs={args.epochs}\n")

    train_loader, test_loader = get_loaders(
        args.dataset,
        args.batch_size,
        args.num_workers,
        pin_memory=device.type == "cuda",
    )
    G_pot, G_dep, hw_states = simulate_device_states(num_pulses=30)
    print(f"Hardware: {len(hw_states)} discrete conductance states\n")

    # ── Phase 1: Standard FP32 Training ──────────────────────────────────────
    print("=" * 60)
    print("  PHASE 1 — Standard FP32 Training")
    print("=" * 60)
    torch.manual_seed(args.seed)
    std_model = build_model(args, img_size, num_classes).to(device)
    std_history, std_best, std_best_state = train_model(
        std_model, train_loader, test_loader, args, device, hw_states,
        qat=False, tag="STD",
    )

    if std_best_state is not None:
        std_model.load_state_dict(std_best_state)

    std_quantized = quantize_to_device(std_model, hw_states)
    _, std_quant_acc = evaluate(std_quantized, test_loader, device)
    print(f"\n  Standard FP32 best:       {std_best * 100:.2f}%")
    print(f"  Standard post-hoc quant:  {std_quant_acc * 100:.2f}%")
    print(f"  Accuracy drop:            {(std_best - std_quant_acc) * 100:.2f}%\n")

    std_plot_dir = os.path.join(args.plot_dir, args.dataset)
    os.makedirs(std_plot_dir, exist_ok=True)
    plot_history(std_history, args.dataset, std_plot_dir)
    std_conf = get_confusion_matrix_data(std_quantized, test_loader, device)
    plot_hardware_results(G_pot, G_dep, hw_states, std_best, std_quant_acc,
                          std_conf, std_plot_dir)
    generate_notebook_end_plots(std_model, test_loader, device, std_plot_dir)
    generate_publication_style_plots(
        std_quantized, test_loader, device, std_history, std_plot_dir,
        trajectory_mode="standard",
    )

    # ── Phase 2: Quantization-Aware Training ─────────────────────────────────
    print("=" * 60)
    print("  PHASE 2 — Quantization-Aware Training (QAT)")
    print("=" * 60)
    torch.manual_seed(args.seed)
    qat_model = build_model(args, img_size, num_classes)
    convert_to_qat(qat_model, hw_states)
    qat_model = qat_model.to(device)
    qat_history, qat_best, qat_best_state = train_model(
        qat_model, train_loader, test_loader, args, device, hw_states,
        qat=True, tag="QAT",
    )

    if qat_best_state is not None:
        qat_model.load_state_dict(qat_best_state)

    _, qat_hw_acc = evaluate(qat_model, test_loader, device)
    print(f"\n  QAT best val:             {qat_best * 100:.2f}%")
    print(f"  QAT hardware accuracy:    {qat_hw_acc * 100:.2f}%")
    print(f"  QAT accuracy drop:        {abs(qat_best - qat_hw_acc) * 100:.2f}%\n")

    qat_plot_dir = os.path.join(args.plot_dir, args.dataset + "_qat")
    os.makedirs(qat_plot_dir, exist_ok=True)
    plot_history(qat_history, args.dataset + " (QAT)", qat_plot_dir)
    qat_conf = get_confusion_matrix_data(qat_model, test_loader, device)
    plot_hardware_results(
        G_pot, G_dep, hw_states, qat_hw_acc, qat_hw_acc, qat_conf, qat_plot_dir,
        acc_labels=["QAT Trained\n(Hardware-in-Loop)", "Shadow Weights\nPost-hoc Quantized"],
    )
    generate_notebook_end_plots(qat_model, test_loader, device, qat_plot_dir)
    generate_publication_style_plots(
        qat_model, test_loader, device, qat_history, qat_plot_dir,
        trajectory_mode="qat",
    )

    # ── Summary ──────────────────────────────────────────────────────────────
    print("=" * 60)
    print("  RESULTS SUMMARY")
    print("=" * 60)
    print(f"  {'Model':<30s} {'Accuracy':>10s}")
    print(f"  {'-' * 42}")
    print(f"  {'Standard FP32 (software)':<30s} {std_best * 100:>9.2f}%")
    print(f"  {'Standard post-hoc (hardware)':<30s} {std_quant_acc * 100:>9.2f}%")
    print(f"  {'QAT (hardware-equivalent)':<30s} {qat_hw_acc * 100:>9.2f}%")
    print(f"  {'-' * 42}")
    print(f"  {'Post-hoc accuracy drop':<30s} {(std_best - std_quant_acc) * 100:>9.2f}%")
    print(f"  {'QAT accuracy drop':<30s} {abs(qat_best - qat_hw_acc) * 100:>9.2f}%")
    print()

    # ── Generate comparison plots ────────────────────────────────────────────
    plot_dir = os.path.join(args.plot_dir, args.dataset + "_comparison")

    plot_qat_comparison(
        std_history, qat_history,
        std_best, std_quant_acc, qat_hw_acc,
        std_model, qat_model, hw_states,
        std_conf, qat_conf,
        args.dataset, plot_dir,
    )

    # ── Save checkpoints ─────────────────────────────────────────────────────
    ckpt_dir = args.checkpoint_dir
    os.makedirs(ckpt_dir, exist_ok=True)

    model_config = {
        "img_size": img_size,
        "patch_size": args.patch_size,
        "embed_dim": args.embed_dim,
        "depth": args.depth,
        "num_heads": args.num_heads,
        "num_classes": num_classes,
        "dropout": args.dropout,
    }

    std_ckpt_path = os.path.join(ckpt_dir, f"{args.dataset}_standard.pt")
    torch.save({
        "model_state_dict": std_best_state,
        "config": model_config,
        "qat": False,
        "hw_states": hw_states,
        "best_val_acc": std_best,
        "history": std_history,
        "dataset": args.dataset,
    }, std_ckpt_path)

    qat_ckpt_path = os.path.join(ckpt_dir, f"{args.dataset}_qat.pt")
    torch.save({
        "model_state_dict": qat_best_state,
        "config": model_config,
        "qat": True,
        "hw_states": hw_states,
        "best_val_acc": qat_best,
        "history": qat_history,
        "dataset": args.dataset,
    }, qat_ckpt_path)

    print(f"Checkpoints saved to {std_ckpt_path}")
    print(f"                     {qat_ckpt_path}")


if __name__ == "__main__":
    main()
