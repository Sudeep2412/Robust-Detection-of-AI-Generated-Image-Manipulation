# Instructions for Running the Pipeline

This document explains how to perform the pre-training initialization, training (Phase 2), and post-training evaluation (Phase 3) for the Robust Detection of AI-Generated Image Manipulation network.

### 1. Requirements
Ensure you have PyTorch, `timm`, `PyWavelets`, `scikit-learn`, `tqdm`, and `pandas` installed:
```bash
pip install torch torchvision timm PyWavelets scikit-learn tqdm pandas
```

### 2. Phase 2: Heavy-Duty Training (GenImage Engine)
To train the model across the GenImage dataset (assuming it is located at `/path/to/GenImage`), run the following command. The model architecture uses pre-trained weights from ImageNet (via `timm` for the Spatial Branch) as standard practice before this heavy-duty fine-tuning:

```bash
python train.py --data_dir /path/to/GenImage \
                --save_dir ./checkpoints \
                --epochs 20 \
                --batch_size 32 \
                --lr 1e-4 \
                --spatial_backbone vit_base_patch16_224
```
*Note: This automatically initializes the Dual-Branch network. The Data Degradation Pipeline (Random JPEG compression and Gaussian Blur) is built into the DataLoader (`datasets/transforms.py`) to ensure resilience to social-media-like artifacts.*

### 3. Phase 3: The Ultimate Benchmark (Forensics-Bench) Evaluation
Ensure Forensics-Bench is downloaded and its index file (`ForensicsBench.tsv`) is available in the root folder. You will point `--data_dir` to the root of the dataset where all 22 models reside.

To run standard stress testing evaluation across the 112 unique forgery detection scenarios:
```bash
python eval.py --data_dir . \
               --tsv_file ForensicsBench.tsv \
               --checkpoint ./checkpoints/best_model.pth \
               --batch_size 64
```

### 4. Ablation Studies
To isolate and mathematically prove the specific optimizations of the Frequency Branch, you can run the ablation study which disables the Random Masking Layer. This proves the performance gain obtained by forcing the network to look past obvious generator artifacts:
```bash
python eval.py --data_dir . \
               --checkpoint ./checkpoints/best_model.pth \
               --ablate_masking
```
