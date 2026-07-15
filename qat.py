"""Quantization-Aware Training (QAT) with Straight-Through Estimator for synaptic hardware."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class QuantizeToDeviceStates(torch.autograd.Function):
    """STE bridge: snaps weights to nearest hardware state forward, passes gradients unchanged backward."""

    @staticmethod
    def forward(ctx, weight, device_states):
        w_min, w_max = weight.min(), weight.max()
        span = w_max - w_min
        if span < 1e-8:
            return weight

        normalized = 2 * (weight - w_min) / span - 1

        distances = torch.abs(normalized.unsqueeze(-1) - device_states)
        nearest_idx = torch.argmin(distances, dim=-1)
        quantized_normalized = device_states[nearest_idx]

        return (quantized_normalized + 1) / 2 * span + w_min

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None


class HardwareAwareLinear(nn.Module):
    """Drop-in replacement for nn.Linear that quantizes weights to physical device states each forward pass."""

    def __init__(self, linear, device_states):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.weight = nn.Parameter(linear.weight.data.clone())
        if linear.bias is not None:
            self.bias = nn.Parameter(linear.bias.data.clone())
        else:
            self.register_parameter("bias", None)
        self.register_buffer("device_states", device_states.clone())

    def forward(self, x):
        qw = QuantizeToDeviceStates.apply(self.weight, self.device_states)
        return F.linear(x, qw, self.bias)


class HardwareAwareConv2d(nn.Module):
    """Drop-in replacement for nn.Conv2d that quantizes weights to physical device states each forward pass."""

    def __init__(self, conv, device_states):
        super().__init__()
        self.weight = nn.Parameter(conv.weight.data.clone())
        if conv.bias is not None:
            self.bias = nn.Parameter(conv.bias.data.clone())
        else:
            self.register_parameter("bias", None)
        self.stride = conv.stride
        self.padding = conv.padding
        self.dilation = conv.dilation
        self.groups = conv.groups
        self.register_buffer("device_states", device_states.clone())

    def forward(self, x):
        qw = QuantizeToDeviceStates.apply(self.weight, self.device_states)
        return F.conv2d(x, qw, self.bias, self.stride, self.padding, self.dilation, self.groups)


def convert_to_qat(model, device_states_np):
    """
    Recursively replaces all nn.Linear and nn.Conv2d layers in the model with
    hardware-aware QAT equivalents that use the Straight-Through Estimator.

    The continuous FP32 'shadow' weights are preserved and updated by the optimiser,
    while the forward pass snaps them to the nearest physical device state.
    """
    states_tensor = torch.tensor(device_states_np, dtype=torch.float32)

    def _replace(module):
        for name, child in module.named_children():
            if isinstance(child, nn.Linear):
                setattr(module, name, HardwareAwareLinear(child, states_tensor))
            elif isinstance(child, nn.Conv2d):
                setattr(module, name, HardwareAwareConv2d(child, states_tensor))
            else:
                _replace(child)

    _replace(model)
    return model
