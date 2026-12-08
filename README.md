# neuromorphic-work
 
**Can a Vision Transformer keep its accuracy when every weight has to fit on a real analog synapse? This repo trains ViTs with hardware-aware quantization-aware training (QAT), snapping weights to the discrete conductance states of a simulated synaptic transistor, and compares the result with the usual approach of training in FP32 and quantizing afterwards.**
 
<!-- Add the comparison plot here -->
<!-- ![Standard vs QAT](plots/comparison_mnist.png) -->
 
## The problem
 
In analog in-memory computing, a weight is stored as a device conductance. A synaptic transistor can't hold any float. It holds only the states reachable by its potentiation and depression pulse curves, which are **non-linear and unevenly spaced**. A model trained in FP32 and then quantized onto those states usually loses accuracy.
 
## Approach
 
1. **Device model** (`hardware.py`): simulate the non-linear potentiation and depression conductance curves over 30 pulses (G between 1 µS and 100 µS). Their union gives the set of discrete states, normalized to [-1, 1].
2. **QAT with a straight-through estimator** (`qat.py`): `HardwareAwareLinear` and its conv counterpart are drop-in replacements that snap weights to the nearest device state on every forward pass. Gradients pass through unchanged on the backward pass.
3. **Comparison** (`compare_qat.py`), with the same seed and config for both arms:
   - **Phase 1:** train in standard FP32, then quantize to device states after training.
   - **Phase 2:** train with hardware-aware QAT.
   - Report FP32 accuracy, accuracy after quantization, and confusion matrices for each.
 
LayerNorm and other non-matmul parameters stay in floating point in both arms.
 
## Results
 
<!-- Fill in from a run -->
| Dataset | FP32 | FP32 → device (post-training) | Hardware-aware QAT |
|---|---|---|---|
| MNIST | _TODO_ | _TODO_ | _TODO_ |
| Fashion-MNIST | _TODO_ | _TODO_ | _TODO_ |
| AT&T Faces (40 classes, 64×64) | _TODO_ | _TODO_ | _TODO_ |
 
## Run
 
```bash
pip install torch torchvision numpy scikit-learn matplotlib pyyaml   # TODO: add requirements.txt
 
# Baseline ViT only
python train_vit.py --dataset mnist
 
# Standard vs QAT comparison (plots go to plots/, checkpoints to checkpoints/)
python compare_qat.py --dataset fashion
python compare_qat.py --dataset att_faces --epochs 50
```
 
Each dataset's defaults are in `configs/<dataset>.yaml` (small ViT: patch 4, dim 64, depth 4, 4 heads). Any key can be overridden from the command line. The scripts run on CUDA, Apple MPS or CPU.
 
## Files
 
| File | Purpose |
|---|---|
| `model.py` | Compact Vision Transformer |
| `data.py` | MNIST, Fashion-MNIST, AT&T/Olivetti Faces loaders |
| `hardware.py` | Device conductance simulation, post-training quantization, confusion matrices |
| `qat.py` | STE quantizer and hardware-aware layers, `convert_to_qat` |
| `train_vit.py` | Training loop, warmup schedule, label smoothing |
| `compare_qat.py` | Standard vs QAT experiment |
| `plotting.py` | Device curves, training curves, confusion matrices |
 
## Next steps
- Device-to-device variation and read noise
- Calibrating the device model to measured transistor data
 
