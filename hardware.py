"""Hardware simulation: synaptic device modelling and weight quantization."""

import copy

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix as _confusion_matrix


def simulate_device_states(num_pulses=30):
    """
    Simulates the non-linear Potentiation (G_pot) and Depression (G_dep)
    conductance curves of a synaptic transistor.
    """
    pulses = np.arange(1, num_pulses + 1)

    G_min, G_max = 1e-6, 100e-6
    alpha_p, alpha_d = 2.5, -2.5

    G_pot = G_min + (G_max - G_min) * (1 - np.exp(-pulses / alpha_p)) / (1 - np.exp(-num_pulses / alpha_p))
    G_dep = G_max - (G_max - G_min) * (1 - np.exp(-pulses / abs(alpha_d))) / (1 - np.exp(-num_pulses / abs(alpha_d)))

    all_states = np.unique(np.concatenate([G_pot, G_dep]))
    all_states.sort()

    normalized_states = 2 * (all_states - np.min(all_states)) / (np.max(all_states) - np.min(all_states)) - 1

    return G_pot, G_dep, normalized_states


def quantize_to_device(model, available_states):
    """
    Deep-copy a model and map quantizable layer weights to device states.

    This deliberately targets the same Conv2d/Linear layers as QAT; LayerNorm
    and other parameters remain in floating point.
    """
    quantized_model = copy.deepcopy(model)
    device = next(quantized_model.parameters()).device
    states_tensor = torch.as_tensor(
        available_states, dtype=torch.float32, device=device
    )

    with torch.no_grad():
        for module in quantized_model.modules():
            is_qat_layer = hasattr(module, "device_states")
            if not isinstance(module, (nn.Linear, nn.Conv2d)) and not is_qat_layer:
                continue

            weight = getattr(module, "weight", None)
            if weight is None:
                continue

            w_min, w_max = weight.min(), weight.max()
            span = w_max - w_min
            if span < 1e-8:
                continue

            normalized = 2 * (weight - w_min) / span - 1
            distances = torch.abs(normalized.unsqueeze(-1) - states_tensor)
            nearest_idx = torch.argmin(distances, dim=-1)
            quantized = states_tensor[nearest_idx]
            weight.copy_((quantized + 1) / 2 * span + w_min)

    return quantized_model


def get_confusion_matrix_data(model, loader, device):
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            logits = model(imgs)
            preds = logits.argmax(1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
    return _confusion_matrix(all_labels, all_preds)
