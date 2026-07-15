"""All visualisation helpers: training curves, hardware results, and analysis plots."""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec
import numpy as np
import seaborn as sns
import torch
from scipy.stats import gaussian_kde
from sklearn.metrics import confusion_matrix

from hardware import simulate_device_states


# ── Training curves ──────────────────────────────────────────────────────────


def plot_history(history: dict, dataset_name: str, plot_dir: str):
    os.makedirs(plot_dir, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)
    tag = dataset_name.upper()

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    ax = axes[0]
    ax.plot(epochs, history["train_loss"], "o-", label="Train", linewidth=2, markersize=4)
    ax.plot(epochs, history["val_loss"], "s-", label="Test", linewidth=2, markersize=4)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(f"{tag} — Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.plot(epochs, [a * 100 for a in history["train_acc"]], "o-", label="Train", linewidth=2, markersize=4)
    ax.plot(epochs, [a * 100 for a in history["val_acc"]], "s-", label="Test", linewidth=2, markersize=4)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(f"{tag} — Accuracy")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[2]
    ax.plot(epochs, history["lr"], "d-", color="tab:green", linewidth=2, markersize=4)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Learning Rate")
    ax.set_title(f"{tag} — Learning Rate Schedule")
    ax.ticklabel_format(style="sci", axis="y", scilimits=(0, 0))
    ax.grid(True, alpha=0.3)

    fig.suptitle(f"ViT Training on {tag}", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    path = os.path.join(plot_dir, f"vit_{dataset_name}_curves.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Plots saved to {path}")


# ── Hardware results ─────────────────────────────────────────────────────────


def plot_hardware_results(G_pot, G_dep, states, fp32_acc, quant_acc, conf_matrix, plot_dir="plots",
                          acc_labels=None):
    """Generates the 3-panel summary plot shown at the end of the notebook."""
    os.makedirs(plot_dir, exist_ok=True)
    fig = plt.figure(figsize=(18, 5))

    ax1 = plt.subplot(1, 3, 1)
    pulses = np.arange(1, len(G_pot) + 1)
    ax1.plot(pulses, G_pot * 1e6, 'bo-', label='Potentiation')
    ax1.plot(pulses, G_dep * 1e6, 'ro-', label='Depression')
    ax1.set_xlabel("Pulse Number")
    ax1.set_ylabel("Conductance (μS)")
    ax1.set_title(f"Device Conductance ({len(states)} States)")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2 = plt.subplot(1, 3, 2)
    if acc_labels is None:
        acc_labels = ['Ideal (FP32)', 'Quantized (Hardware)']
    labels = acc_labels
    accuracies = [fp32_acc * 100, quant_acc * 100]
    colors = ['#4C72B0', '#C44E52']
    bars = ax2.bar(labels, accuracies, color=colors, width=0.5)
    ax2.set_ylabel("Test Accuracy (%)")
    ax2.set_title("Software vs. Hardware Performance")
    ax2.set_ylim(0, 105)
    for bar in bars:
        yval = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, yval + 1, f"{yval:.2f}%", ha='center', va='bottom', fontweight='bold')

    ax3 = plt.subplot(1, 3, 3)
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax3)
    ax3.set_xlabel("Predicted Label")
    ax3.set_ylabel("True Label")
    ax3.set_title("Quantized Model Confusion Matrix")

    fig.tight_layout()
    path = os.path.join(plot_dir, "hardware_simulation_summary.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nHardware simulation plots saved to {path}")


# ── Analysis / notebook-ending plots ─────────────────────────────────────────


def plot_misclassified_examples(model, test_loader, device, num_examples=5, plot_dir="plots"):
    """Saves images of examples where the model guessed incorrectly."""
    model.eval()
    misclassified_count = 0
    os.makedirs(plot_dir, exist_ok=True)

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = output.argmax(dim=1)
            misclassified_indices = (pred != target).nonzero(as_tuple=True)[0]

            for idx in misclassified_indices:
                if misclassified_count < num_examples:
                    fig, ax = plt.subplots()
                    img = data[idx].cpu().squeeze()
                    ax.imshow(img, cmap='gray')
                    ax.set_title(f'True: {target[idx].item()} | Predicted: {pred[idx].item()}')
                    ax.axis('off')

                    path = os.path.join(plot_dir, f"misclassified_{misclassified_count}.png")
                    fig.savefig(path, bbox_inches='tight')
                    plt.close(fig)
                    misclassified_count += 1
                else:
                    print(f"Saved {num_examples} misclassified examples to {plot_dir}/")
                    return


def draw_vit_schematic_with_quantization(plot_dir="plots"):
    """Draws a schematic of the ViT Architecture showing where weights are quantized."""
    fig, ax = plt.subplots(figsize=(16, 7))

    layer_height = 2.5
    layer_width = 1.8
    spacing = 1.5

    layers = [
        ("Input\n(28x28x1)", 'lightblue', False),
        ("Patch\nEmbed", 'lightgreen', True),
        ("Transformer\nBlock 1", 'salmon', True),
        ("Transformer\nBlock 2-N", 'salmon', True),
        ("MLP\nHead", 'gold', True),
        ("Output\n(10)", 'orange', False)
    ]

    x_curr, y_curr = 0, 2
    layer_centers = []

    for name, color, quantized in layers:
        ax.add_patch(patches.Rectangle((x_curr, y_curr), layer_width, layer_height, edgecolor='black', facecolor=color))
        ax.text(x_curr + layer_width/2, y_curr + layer_height/2, name, ha='center', va='center', fontsize=10, fontweight='bold')
        if quantized:
            ax.text(x_curr + layer_width/2, y_curr - 0.5, 'Quantized\nWeights', ha='center', va='center', fontsize=9, color='red')

        layer_centers.append(x_curr + layer_width)
        x_curr += layer_width + spacing

    arrow_props = dict(facecolor='black', arrowstyle='->', lw=2)
    for i in range(len(layer_centers)-1):
        ax.annotate("",
                    xy=(layer_centers[i] + spacing, y_curr + layer_height/2),
                    xytext=(layer_centers[i], y_curr + layer_height/2),
                    arrowprops=arrow_props)

    ax.set_xlim(-1, x_curr)
    ax.set_ylim(0, 6)
    ax.set_aspect('equal', adjustable='box')
    ax.axis('off')
    plt.title('ViT Architecture with Conductance Model Quantization', fontsize=16)

    path = os.path.join(plot_dir, "vit_quantization_schematic.png")
    fig.savefig(path, bbox_inches='tight', dpi=150)
    plt.close(fig)
    print(f"Saved ViT Architecture Schematic to {path}")


def plot_heatmap(G, deltaG, title, colormap, plot_dir="plots", xmin=None, xmax=None):
    """Generates the Conductance vs. DeltaG density heatmap."""
    data = np.vstack([G, deltaG])
    kde = gaussian_kde(data)

    g_min = xmin if xmin is not None else G.min()
    g_max = xmax if xmax is not None else G.max()
    dg_min, dg_max = deltaG.min(), deltaG.max()

    G_grid, deltaG_grid = np.mgrid[g_min:g_max:100j, dg_min:dg_max:100j]
    positions = np.vstack([G_grid.ravel(), deltaG_grid.ravel()])
    density = kde(positions).T.reshape(G_grid.shape)
    density_norm = (density - density.min()) / (density.max() - density.min())

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(density_norm.T, origin='lower', extent=[g_min, g_max, dg_min, dg_max], cmap=colormap, aspect='auto')
    ax.set_xlabel('Conductance (µS)')
    ax.set_ylabel('ΔG (µS)')
    ax.set_title(title)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label('Normalized Density')

    safe_title = title.split(':')[0].replace(' ', '_').lower()
    path = os.path.join(plot_dir, f"heatmap_{safe_title}.png")
    fig.savefig(path, bbox_inches='tight', dpi=150)
    plt.close(fig)
    print(f"Saved Heatmap to {path}")


def generate_notebook_end_plots(model, test_loader, device, plot_dir="plots"):
    print("\n--- Generating Final Notebook Plots ---")

    plot_misclassified_examples(model, test_loader, device, num_examples=5, plot_dir=plot_dir)

    draw_vit_schematic_with_quantization(plot_dir=plot_dir)

    G_pot = [0.00262, 0.00385, 0.0047, 0.00531, 0.00593, 0.00642, 0.00691, 0.00733, 0.00776, 0.00801,
             0.00807, 0.00954, 0.00972, 0.00978, 0.01003, 0.01033, 0.01064, 0.01082, 0.01101, 0.01125,
             0.01149, 0.01174, 0.01198, 0.01205, 0.01241, 0.01254, 0.0126, 0.01284, 0.01309, 0.01315]
    G_dep = [0.01113, 0.0099, 0.00899, 0.00831, 0.00776, 0.00635, 0.00629, 0.00599, 0.00568, 0.00531,
             0.00501, 0.00476, 0.00446, 0.00421, 0.00391, 0.00366, 0.00305, 0.00281, 0.00244, 0.00232,
             0.00219, 0.00189, 0.0017, 0.00146, 0.00134, 0.00109, 0.000908, 0.0025]

    G_pot_values = np.array(G_pot)
    deltaG_pot = np.diff(G_pot_values, prepend=G_pot_values[0])

    G_dep_values = np.array(G_dep)
    deltaG_dep = np.diff(G_dep_values, prepend=G_dep_values[0])

    plot_heatmap(G_pot_values * 1e6, deltaG_pot * 1e6, 'Potentiation: Change in Conductance vs. Conductance', 'RdBu_r', plot_dir=plot_dir, xmin=100, xmax=500)
    plot_heatmap(G_dep_values * 1e6, deltaG_dep * 1e6, 'Depression: Change in Conductance vs. Conductance', 'RdBu', plot_dir=plot_dir, xmin=100, xmax=500)


# ── Publication-style figure ─────────────────────────────────────────────────


def generate_publication_style_plots(
    model,
    test_loader,
    device,
    history,
    plot_dir="plots",
    trajectory_mode="standard",
):
    """
    Generates a publication-grade multi-panel figure:
    (a) Hardware Conductance vs. Pulse
    (b) Potentiation ΔG vs. G
    (c) Depression ΔG vs. G
    (d) Measured network test-accuracy trajectory
    (e) Hardware Model Confusion Matrix
    """
    os.makedirs(plot_dir, exist_ok=True)
    print("\n--- Generating Publication-Style Literature Plot ---")

    G_pot, G_dep, _ = simulate_device_states(num_pulses=30)
    G_pot_values = G_pot * 1e6
    deltaG_pot = np.diff(G_pot_values, prepend=G_pot_values[0])
    G_dep_values = G_dep * 1e6
    deltaG_dep = np.diff(G_dep_values, prepend=G_dep_values[0])

    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs = imgs.to(device)
            logits = model(imgs)
            all_preds.extend(logits.argmax(1).cpu().numpy())
            all_labels.extend(labels.numpy())
    conf_matrix = confusion_matrix(all_labels, all_preds)

    prev_rc = plt.rcParams.copy()
    plt.rcParams.update({
        'font.family': 'serif',
        'font.size': 12,
        'axes.linewidth': 1.5,
        'xtick.major.width': 1.5,
        'ytick.major.width': 1.5,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
    })

    fig = plt.figure(figsize=(16, 10))
    gs = GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.3)

    # (a) Conductance vs Pulse
    ax1 = fig.add_subplot(gs[0, 0])
    pulses_p = np.arange(1, len(G_pot_values) + 1)
    pulses_d = np.arange(1, len(G_dep_values) + 1)
    ax1.plot(pulses_p, G_pot_values, 'o-', color='#1f77b4', markersize=6, mfc='white', mew=1.5, label='Potentiation')
    ax1.plot(pulses_d, G_dep_values, 's-', color='#d62728', markersize=6, mfc='white', mew=1.5, label='Depression')
    ax1.set_xlabel('Pulse Number', fontweight='bold')
    ax1.set_ylabel(r'Conductance ($\mu$S)', fontweight='bold')
    ax1.legend(frameon=False)
    ax1.text(-0.15, 1.05, '(a)', transform=ax1.transAxes, size=16, weight='bold')

    # (b) ΔG vs G (Potentiation)
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.scatter(G_pot_values, deltaG_pot, c=deltaG_pot, cmap='Blues', edgecolor='k', s=60, alpha=0.9)
    ax2.set_xlabel(r'Conductance G ($\mu$S)', fontweight='bold')
    ax2.set_ylabel(r'$\Delta$G ($\mu$S)', fontweight='bold')
    ax2.text(-0.15, 1.05, '(b)', transform=ax2.transAxes, size=16, weight='bold')

    # (c) ΔG vs G (Depression)
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.scatter(G_dep_values, deltaG_dep, c=deltaG_dep, cmap='Reds_r', edgecolor='k', s=60, alpha=0.9)
    ax3.set_xlabel(r'Conductance G ($\mu$S)', fontweight='bold')
    ax3.set_ylabel(r'$\Delta$G ($\mu$S)', fontweight='bold')
    ax3.text(-0.15, 1.05, '(c)', transform=ax3.transAxes, size=16, weight='bold')

    # (d) Accuracy Trajectory
    ax4 = fig.add_subplot(gs[1, 0:2])
    epochs_arr = np.arange(1, len(history["val_acc"]) + 1)
    measured_acc = np.array(history["val_acc"]) * 100

    if trajectory_mode == "standard":
        hardware_acc = history.get("hardware_acc")
        if hardware_acc is None:
            raise ValueError(
                "Standard publication plots require measured hardware_acc history."
            )
        ax4.plot(
            epochs_arr, measured_acc, linewidth=2.5, color="black",
            label="Standard FP32 ViT",
        )
        ax4.plot(
            epochs_arr, np.array(hardware_acc) * 100, linewidth=2.5,
            linestyle="--", color="#d62728", label="Post-hoc Quantized ViT",
        )
    elif trajectory_mode == "qat":
        ax4.plot(
            epochs_arr, measured_acc, linewidth=2.5, color="#2ca02c",
            label="QAT Hardware-Equivalent ViT",
        )
    else:
        raise ValueError(f"Unknown trajectory_mode: {trajectory_mode}")
    ax4.set_xlabel('Epochs', fontweight='bold')
    ax4.set_ylabel('Test Accuracy (%)', fontweight='bold')
    ax4.legend(loc='lower right', frameon=False)
    ax4.grid(True, linestyle=':', alpha=0.6)
    ax4.text(-0.08, 1.05, '(d)', transform=ax4.transAxes, size=16, weight='bold')

    # (e) Confusion Matrix
    ax5 = fig.add_subplot(gs[1, 2])
    sns.heatmap(conf_matrix, annot=False, cmap='crest', cbar=True, ax=ax5,
                cbar_kws={'label': 'Instances'}, square=True)
    ax5.set_xlabel('Predicted Label', fontweight='bold')
    ax5.set_ylabel('True Label', fontweight='bold')
    ax5.text(-0.15, 1.05, '(e)', transform=ax5.transAxes, size=16, weight='bold')

    path = os.path.join(plot_dir, "Figure1_Hardware_Performance.png")
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    plt.rcParams.update(prev_rc)
    print(f"Publication Figure saved to {path}")


# ── QAT vs Standard comparison ──────────────────────────────────────────────


def _quantizable_weights(model):
    """Yield only weights targeted by standard quantization and QAT."""
    for module in model.modules():
        is_qat_layer = hasattr(module, "device_states")
        if not isinstance(module, (torch.nn.Linear, torch.nn.Conv2d)) and not is_qat_layer:
            continue
        weight = getattr(module, "weight", None)
        if weight is not None:
            yield weight


def _collect_normalized_weights(model):
    """Normalize every weight tensor to [-1, 1] (per-layer) and concatenate."""
    parts = []
    for weight in _quantizable_weights(model):
        w = weight.detach().cpu().float()
        w_min, w_max = w.min(), w.max()
        if w_max - w_min < 1e-8:
            continue
        parts.append(((2 * (w - w_min) / (w_max - w_min) - 1).numpy().ravel()))
    return np.concatenate(parts)


def _quantization_errors(model, hw_states):
    """Per-weight distance to nearest device state in normalized [-1, 1] space."""
    states = torch.tensor(hw_states, dtype=torch.float32)
    parts = []
    for weight in _quantizable_weights(model):
        w = weight.detach().cpu().float()
        w_min, w_max = w.min(), w.max()
        if w_max - w_min < 1e-8:
            continue
        normalized = 2 * (w - w_min) / (w_max - w_min) - 1
        dists = torch.abs(normalized.unsqueeze(-1) - states)
        parts.append(dists.min(dim=-1).values.numpy().ravel())
    return np.concatenate(parts)


def plot_qat_comparison(
    std_history, qat_history,
    fp32_acc, posthoc_acc, qat_acc,
    std_model, qat_model, hw_states,
    std_conf_matrix, qat_conf_matrix,
    dataset_name, plot_dir,
):
    """
    Six-panel comparison figure — Standard FP32 vs Quantization-Aware Training:
        (a) Val accuracy trajectories during training
        (b) Deployment accuracy bar chart (FP32 / Post-hoc / QAT)
        (c) Normalised weight distributions overlaid with device states
        (d) Per-weight quantization error histograms
        (e) Post-hoc quantized confusion matrix
        (f) QAT confusion matrix
    """
    os.makedirs(plot_dir, exist_ok=True)
    tag = dataset_name.upper()
    num_classes = std_conf_matrix.shape[0]
    annot = num_classes <= 15

    prev_rc = plt.rcParams.copy()
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 11,
        "axes.linewidth": 1.2,
        "xtick.major.width": 1.2,
        "ytick.major.width": 1.2,
        "xtick.direction": "in",
        "ytick.direction": "in",
    })

    fig = plt.figure(figsize=(14, 17))
    gs = GridSpec(3, 2, figure=fig, hspace=0.32, wspace=0.30)

    # ── (a) Val accuracy trajectories ────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 0])
    ep_std = np.arange(1, len(std_history["val_acc"]) + 1)
    ep_qat = np.arange(1, len(qat_history["val_acc"]) + 1)
    ax.plot(ep_std, np.array(std_history["val_acc"]) * 100,
            linewidth=2, color="#1f77b4", label="Standard FP32")
    if "hardware_acc" in std_history:
        ax.plot(ep_std, np.array(std_history["hardware_acc"]) * 100,
                linewidth=2, color="#d62728", linestyle=":",
                label="Standard Post-hoc Quantized")
    ax.plot(ep_qat, np.array(qat_history["val_acc"]) * 100,
            linewidth=2, color="#2ca02c", linestyle="--", label="QAT (STE)")
    ax.set_xlabel("Epoch", fontweight="bold")
    ax.set_ylabel("Test Accuracy (%)", fontweight="bold")
    ax.legend(frameon=False)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.text(-0.14, 1.05, "(a)", transform=ax.transAxes, size=15, weight="bold")

    # ── (b) Deployment accuracy bars ─────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 1])
    bar_labels = ["FP32\nSoftware", "Post-hoc\nQuantized", "QAT\nHardware"]
    bar_vals = [fp32_acc * 100, posthoc_acc * 100, qat_acc * 100]
    bar_colors = ["#4C72B0", "#C44E52", "#55A868"]
    bars = ax.bar(bar_labels, bar_vals, color=bar_colors, width=0.55,
                  edgecolor="black", linewidth=0.6)
    ax.set_ylabel("Test Accuracy (%)", fontweight="bold")
    y_floor = max(0, min(bar_vals) - 10)
    ax.set_ylim(y_floor, max(bar_vals) + 8)
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.8,
                f"{h:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=10)

    drop = fp32_acc * 100 - posthoc_acc * 100
    if drop > 0.05:
        x0 = bars[0].get_x() + bars[0].get_width() / 2
        x1 = bars[1].get_x() + bars[1].get_width() / 2
        mid_x = (x0 + x1) / 2
        mid_y = (bar_vals[0] + bar_vals[1]) / 2
        ax.annotate("", xy=(x1, bar_vals[1]), xytext=(x0, bar_vals[0]),
                    arrowprops=dict(arrowstyle="<->", color="#C44E52", lw=1.8))
        ax.text(mid_x, mid_y, f"\u0394 {drop:.1f}%", ha="center", va="center",
                color="#C44E52", fontweight="bold", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#C44E52", alpha=0.9))

    ax.text(-0.14, 1.05, "(b)", transform=ax.transAxes, size=15, weight="bold")

    # ── (c) Weight distributions vs device states ────────────────────────────
    ax = fig.add_subplot(gs[1, 0])
    std_w = _collect_normalized_weights(std_model)
    qat_w = _collect_normalized_weights(qat_model)
    ax.hist(std_w, bins=100, alpha=0.55, color="#4C72B0", density=True,
            label="Standard FP32")
    ax.hist(qat_w, bins=100, alpha=0.55, color="#55A868", density=True,
            label="QAT Shadow")
    for i, s in enumerate(hw_states):
        ax.axvline(s, color="#C44E52", alpha=0.35, linewidth=0.7, linestyle="--",
                   label="Device States" if i == 0 else None)
    ax.set_xlabel("Normalised Weight Value", fontweight="bold")
    ax.set_ylabel("Density", fontweight="bold")
    ax.set_xlim(-1.05, 1.05)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.text(-0.14, 1.05, "(c)", transform=ax.transAxes, size=15, weight="bold")

    # ── (d) Quantization error histograms ────────────────────────────────────
    ax = fig.add_subplot(gs[1, 1])
    std_err = _quantization_errors(std_model, hw_states)
    qat_err = _quantization_errors(qat_model, hw_states)
    ax.hist(std_err, bins=80, alpha=0.55, color="#4C72B0", density=True,
            label=f"Standard  (mean {std_err.mean():.4f})")
    ax.hist(qat_err, bins=80, alpha=0.55, color="#55A868", density=True,
            label=f"QAT  (mean {qat_err.mean():.4f})")
    ax.set_xlabel("Distance to Nearest Device State", fontweight="bold")
    ax.set_ylabel("Density", fontweight="bold")
    ax.legend(frameon=False, fontsize=9)
    ax.text(-0.14, 1.05, "(d)", transform=ax.transAxes, size=15, weight="bold")

    # ── (e) Post-hoc quantized confusion matrix ─────────────────────────────
    ax = fig.add_subplot(gs[2, 0])
    sns.heatmap(std_conf_matrix, annot=annot, fmt="d" if annot else "",
                cmap="Blues", cbar=True, ax=ax, square=True,
                cbar_kws={"label": "Instances", "shrink": 0.8})
    ax.set_xlabel("Predicted", fontweight="bold")
    ax.set_ylabel("True", fontweight="bold")
    ax.set_title("Post-hoc Quantized", fontsize=11, fontweight="bold")
    ax.text(-0.14, 1.10, "(e)", transform=ax.transAxes, size=15, weight="bold")

    # ── (f) QAT confusion matrix ────────────────────────────────────────────
    ax = fig.add_subplot(gs[2, 1])
    sns.heatmap(qat_conf_matrix, annot=annot, fmt="d" if annot else "",
                cmap="Greens", cbar=True, ax=ax, square=True,
                cbar_kws={"label": "Instances", "shrink": 0.8})
    ax.set_xlabel("Predicted", fontweight="bold")
    ax.set_ylabel("True", fontweight="bold")
    ax.set_title("QAT Hardware-Aware", fontsize=11, fontweight="bold")
    ax.text(-0.14, 1.10, "(f)", transform=ax.transAxes, size=15, weight="bold")

    fig.suptitle(f"Standard vs. QAT Training — {tag}",
                 fontsize=16, fontweight="bold", y=0.995)

    path = os.path.join(plot_dir, f"qat_comparison_{dataset_name}.png")
    fig.savefig(path, dpi=250, bbox_inches="tight")
    plt.close(fig)
    plt.rcParams.update(prev_rc)
    print(f"\nComparison figure saved to {path}")
