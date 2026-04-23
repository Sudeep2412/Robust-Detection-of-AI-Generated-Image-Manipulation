"""
Model Export Utility
Exports the trained model for deployment:
  1. Clean state_dict (inference-only, no optimizer state)
  2. TorchScript traced model
  3. ONNX export
  4. Model parameter summary
"""
import os
import sys
import argparse
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from models import DualBranchDeepfakeDetector


def count_parameters(model):
    """Count total and trainable parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable
    return total, trainable, frozen


def export_clean_checkpoint(model, output_path):
    """Export a clean inference-only checkpoint (no optimizer, no scheduler state)."""
    state = {
        'model_state_dict': model.state_dict(),
        'architecture': 'DualBranchDeepfakeDetector',
        'spatial_backbone': 'vit_base_patch16_224',
        'input_size': (3, 224, 224),
    }
    torch.save(state, output_path)
    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"✓ Clean checkpoint saved: {output_path} ({size_mb:.1f} MB)")


def export_torchscript(model, output_path, device):
    """Export to TorchScript for production deployment."""
    model.eval()
    dummy_input = torch.randn(1, 3, 224, 224).to(device)
    
    try:
        traced_model = torch.jit.trace(model, dummy_input)
        traced_model.save(output_path)
        size_mb = os.path.getsize(output_path) / (1024 * 1024)
        print(f"✓ TorchScript model saved: {output_path} ({size_mb:.1f} MB)")
    except Exception as e:
        print(f"⚠ TorchScript export failed: {e}")
        print("  This may be due to dynamic control flow in the model. Skipping.")


def export_onnx(model, output_path, device):
    """Export to ONNX format for cross-framework deployment."""
    model.eval()
    dummy_input = torch.randn(1, 3, 224, 224).to(device)
    
    try:
        torch.onnx.export(
            model,
            dummy_input,
            output_path,
            export_params=True,
            opset_version=14,
            do_constant_folding=True,
            input_names=['input_image'],
            output_names=['prediction'],
            dynamic_axes={
                'input_image': {0: 'batch_size'},
                'prediction': {0: 'batch_size'}
            }
        )
        size_mb = os.path.getsize(output_path) / (1024 * 1024)
        print(f"✓ ONNX model saved: {output_path} ({size_mb:.1f} MB)")
    except Exception as e:
        print(f"⚠ ONNX export failed: {e}")
        print("  Install onnx package or check model compatibility. Skipping.")


def generate_model_report(model, output_path):
    """Generate a text report of model architecture and parameters."""
    total, trainable, frozen = count_parameters(model)
    
    with open(output_path, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("  DUAL-BRANCH DEEPFAKE DETECTOR — MODEL REPORT\n")
        f.write("=" * 60 + "\n\n")
        
        f.write(f"Total Parameters    : {total:>12,}\n")
        f.write(f"Trainable Parameters: {trainable:>12,}\n")
        f.write(f"Frozen Parameters   : {frozen:>12,}\n")
        f.write(f"Model Size (est.)   : {total * 4 / (1024**2):>10.1f} MB (FP32)\n")
        f.write(f"                      {total * 2 / (1024**2):>10.1f} MB (FP16)\n\n")
        
        f.write("─" * 60 + "\n")
        f.write("  LAYER BREAKDOWN\n")
        f.write("─" * 60 + "\n\n")
        
        # Per-component parameter counts
        components = {
            'Spatial Branch (ViT)': sum(p.numel() for p in model.spatial_branch.parameters()),
            'Frequency Branch (DWT+Debias)': sum(p.numel() for p in model.frequency_branch.parameters()),
            'Cross-Attention Fusion': sum(p.numel() for p in model.fusion.parameters()),
            'Classification Head': sum(p.numel() for p in model.classifier.parameters()),
        }
        
        for name, count in components.items():
            pct = count / total * 100
            f.write(f"  {name:<35s}: {count:>10,} ({pct:>5.1f}%)\n")
        
        f.write("\n\n")
        f.write("─" * 60 + "\n")
        f.write("  FULL ARCHITECTURE\n")
        f.write("─" * 60 + "\n\n")
        f.write(str(model))
        f.write("\n")
    
    print(f"✓ Model report saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Export Trained Model")
    parser.add_argument('--checkpoint', type=str, default='./checkpoints/best_model.pth')
    parser.add_argument('--output_dir', type=str, default='./exports')
    parser.add_argument('--skip_onnx', action='store_true', help="Skip ONNX export")
    parser.add_argument('--skip_torchscript', action='store_true', help="Skip TorchScript export")
    
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load model
    model = DualBranchDeepfakeDetector(pretrained_spatial='vit_base_patch16_224', mask_prob=0.3)
    if os.path.exists(args.checkpoint):
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(ckpt['model_state_dict'])
        print(f"✓ Loaded checkpoint: {args.checkpoint}")
    else:
        print(f"✗ Checkpoint not found: {args.checkpoint}")
        return
    
    model.to(device)
    model.eval()
    
    # Parameter summary
    total, trainable, frozen = count_parameters(model)
    print(f"\nParameters: {total:,} total | {trainable:,} trainable | {frozen:,} frozen")
    
    # 1. Clean checkpoint
    export_clean_checkpoint(model, os.path.join(args.output_dir, 'model_inference.pth'))
    
    # 2. TorchScript
    if not args.skip_torchscript:
        export_torchscript(model, os.path.join(args.output_dir, 'model_scripted.pt'), device)
    
    # 3. ONNX
    if not args.skip_onnx:
        export_onnx(model, os.path.join(args.output_dir, 'model.onnx'), device)
    
    # 4. Model report
    generate_model_report(model, os.path.join(args.output_dir, 'model_report.txt'))
    
    print(f"\n✓ All exports complete. Output directory: {args.output_dir}")


if __name__ == '__main__':
    main()
