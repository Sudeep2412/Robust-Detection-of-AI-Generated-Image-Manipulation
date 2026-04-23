"""
Grad-CAM Attention Visualization for the Dual-Branch Detector
Generates spatial attention heatmaps overlaid on input images to show
WHERE the model is looking when making Real/Fake decisions.

This is crucial for the "Explainability" section of the paper.
"""
import os
import sys
import argparse
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from models import DualBranchDeepfakeDetector
from datasets import get_val_transforms


class GradCAMViT:
    """
    Grad-CAM adapted for Vision Transformers.
    Hooks into the final transformer block's output to compute
    gradient-weighted attention maps.
    """
    def __init__(self, model, target_layer_name='spatial_branch.backbone.blocks.11'):
        self.model = model
        self.model.eval()
        self.gradients = None
        self.activations = None
        self.hook_handles = []
        
        # Register hooks on the target layer
        for name, module in self.model.named_modules():
            if name == target_layer_name:
                self.hook_handles.append(
                    module.register_forward_hook(self._save_activation)
                )
                self.hook_handles.append(
                    module.register_full_backward_hook(self._save_gradient)
                )
                print(f"✓ Hooked into layer: {name}")
                break
        else:
            print(f"⚠ Layer '{target_layer_name}' not found. Available layers:")
            for name, _ in self.model.named_modules():
                if 'blocks' in name and name.count('.') == 3:
                    print(f"  - {name}")
    
    def _save_activation(self, module, input, output):
        self.activations = output.detach()
    
    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()
    
    def generate(self, input_tensor):
        """Generate Grad-CAM heatmap for the input."""
        self.model.zero_grad()
        
        # Forward pass
        output = self.model(input_tensor)
        
        # Backward pass from the output logit
        output.backward(retain_graph=True)
        
        if self.gradients is None or self.activations is None:
            print("⚠ No gradients/activations captured. Check hook target layer.")
            return None, output.item()
        
        # For ViT: activations shape is (B, N+1, D) where N+1 includes CLS token
        # We remove the CLS token and reshape to 2D
        grads = self.gradients[:, 1:, :]  # Remove CLS token
        acts = self.activations[:, 1:, :]  # Remove CLS token
        
        # Global average pool gradients over feature dimension
        weights = grads.mean(dim=-1, keepdim=True)  # (B, N, 1)
        
        # Weighted sum of activations
        cam = (weights * acts).sum(dim=-1)  # (B, N)
        cam = F.relu(cam)  # Only positive contributions
        
        # Reshape to spatial grid (14x14 for ViT-B/16 with 224 input)
        num_patches = cam.shape[1]
        grid_size = int(np.sqrt(num_patches))
        cam = cam.view(1, grid_size, grid_size)
        
        # Normalize
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()
        
        return cam.cpu().numpy()[0], torch.sigmoid(output).item()
    
    def cleanup(self):
        for h in self.hook_handles:
            h.remove()


def overlay_heatmap(image_pil, heatmap, alpha=0.5):
    """Overlay Grad-CAM heatmap on original image."""
    # Resize heatmap to image size
    heatmap_resized = np.array(Image.fromarray((heatmap * 255).astype(np.uint8)).resize(
        image_pil.size, Image.BILINEAR
    )) / 255.0
    
    # Apply colormap
    colormap = cm.jet(heatmap_resized)[:, :, :3]  # RGB only
    colormap = (colormap * 255).astype(np.uint8)
    
    # Blend
    img_array = np.array(image_pil)
    blended = (alpha * colormap + (1 - alpha) * img_array).astype(np.uint8)
    
    return Image.fromarray(blended)


def generate_gradcam_grid(model, image_paths, transform, device, output_dir):
    """Generate a grid of Grad-CAM visualizations."""
    gradcam = GradCAMViT(model)
    
    n = len(image_paths)
    if n == 0:
        print("⚠ No images provided for Grad-CAM visualization.")
        return
    
    fig, axes = plt.subplots(n, 3, figsize=(12, 4 * n))
    if n == 1:
        axes = axes.reshape(1, -1)
    
    for i, img_path in enumerate(image_paths):
        try:
            img = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"⚠ Failed to load {img_path}: {e}")
            continue
        
        # Prepare input
        input_tensor = transform(img).unsqueeze(0).to(device)
        input_tensor.requires_grad_(True)
        
        # Generate Grad-CAM
        heatmap, pred_prob = gradcam.generate(input_tensor)
        
        if heatmap is None:
            continue
        
        # Overlay
        overlay = overlay_heatmap(img.resize((224, 224)), heatmap, alpha=0.5)
        
        label = "FAKE" if pred_prob > 0.5 else "REAL"
        color = '#EF4444' if pred_prob > 0.5 else '#10B981'
        
        # Original image
        axes[i, 0].imshow(img.resize((224, 224)))
        axes[i, 0].set_title(f'Input Image', fontsize=10)
        axes[i, 0].axis('off')
        
        # Heatmap
        axes[i, 1].imshow(heatmap, cmap='jet', interpolation='bilinear')
        axes[i, 1].set_title('Attention Map', fontsize=10)
        axes[i, 1].axis('off')
        
        # Overlay
        axes[i, 2].imshow(overlay)
        axes[i, 2].set_title(f'Prediction: {label} ({pred_prob:.3f})', fontsize=10, color=color, fontweight='bold')
        axes[i, 2].axis('off')
    
    fig.suptitle('Grad-CAM: Spatial Attention of Dual-Branch Detector', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    path = os.path.join(output_dir, 'gradcam_visualization.png')
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"✓ Grad-CAM grid saved to {path}")
    
    gradcam.cleanup()


def auto_select_images(root_dir, num_per_class=3):
    """Automatically select sample images from the dataset for visualization."""
    import glob
    
    REAL_DATASETS = {'imagenet', 'coco', 'celebahq', 'afhq', 'ffhq', 'lsun', 'landscape', 'metfaces', 'sfhq', 'face_synthetics'}
    IGNORED = {'.git', 'venv', 'checkpoints', 'models', 'datasets', '__pycache__', 'postprocess', 'results'}
    
    real_images = []
    fake_images = []
    
    for folder in os.listdir(root_dir):
        folder_path = os.path.join(root_dir, folder)
        if not os.path.isdir(folder_path) or folder in IGNORED:
            continue
        
        images = []
        for ext in ('*.jpg', '*.jpeg', '*.png'):
            images.extend(glob.glob(os.path.join(folder_path, '**', ext), recursive=True)[:5])
        
        if folder.lower() in REAL_DATASETS:
            real_images.extend(images[:num_per_class])
        else:
            fake_images.extend(images[:num_per_class])
    
    # Take balanced selection
    selected = real_images[:num_per_class] + fake_images[:num_per_class]
    print(f"Auto-selected {len(selected)} images ({len(real_images[:num_per_class])} real, {len(fake_images[:num_per_class])} fake)")
    return selected


def main():
    parser = argparse.ArgumentParser(description="Grad-CAM Attention Visualization")
    parser.add_argument('--checkpoint', type=str, default='./checkpoints/best_model.pth')
    parser.add_argument('--data_dir', type=str, default='.', help="Root dir to auto-select images from")
    parser.add_argument('--images', nargs='*', default=None, help="Specific image paths to visualize")
    parser.add_argument('--output_dir', type=str, default='./results/figures')
    parser.add_argument('--image_size', type=int, default=224)
    parser.add_argument('--num_samples', type=int, default=3, help="Number of samples per class for auto-selection")
    
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load model
    model = DualBranchDeepfakeDetector(pretrained_spatial='vit_base_patch16_224', mask_prob=0.3)
    if os.path.exists(args.checkpoint):
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(ckpt['model_state_dict'])
        print(f"✓ Loaded checkpoint: {args.checkpoint}")
    model.to(device)
    
    transform = get_val_transforms(image_size=args.image_size)
    
    # Get images
    if args.images:
        image_paths = args.images
    else:
        image_paths = auto_select_images(args.data_dir, num_per_class=args.num_samples)
    
    if not image_paths:
        print("✗ No images found for visualization.")
        return
    
    generate_gradcam_grid(model, image_paths, transform, device, args.output_dir)


if __name__ == '__main__':
    main()
