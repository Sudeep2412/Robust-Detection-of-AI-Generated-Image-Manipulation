import os
import sys
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from sklearn.metrics import (
    average_precision_score, 
    roc_auc_score, 
    accuracy_score, 
    roc_curve, 
    precision_recall_curve,
    confusion_matrix
)
from collections import defaultdict

# Add the parent directory to sys.path so we can import 'models' and 'datasets'
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from models.dual_branch_net import DualBranchDeepfakeDetector
from datasets.forensics_bench import ForensicsBenchDataset
from datasets.transforms import get_val_transforms

# Set seaborn plotting style for research-grade outputs
sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)

def plot_roc_curve(y_true, y_score, save_dir):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    auc = roc_auc_score(y_true, y_score)
    
    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, color='#ff7f0e', lw=2.5, label=f'ROC curve (AUC = {auc:.4f})')
    plt.plot([0, 1], [0, 1], color='#1f77b4', lw=2, linestyle='--')
    plt.xlim([-0.02, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontweight='bold')
    plt.ylabel('True Positive Rate', fontweight='bold')
    plt.title('Global Receiver Operating Characteristic (ROC)', fontweight='bold')
    plt.legend(loc="lower right", frameon=True, shadow=True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'global_roc_curve.pdf'))
    plt.savefig(os.path.join(save_dir, 'global_roc_curve.png'), dpi=300)
    plt.close()

def plot_pr_curve(y_true, y_score, save_dir):
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    ap = average_precision_score(y_true, y_score)
    
    plt.figure(figsize=(7, 6))
    plt.plot(recall, precision, color='#9467bd', lw=2.5, label=f'PR curve (AP = {ap:.4f})')
    plt.xlim([-0.02, 1.05])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall', fontweight='bold')
    plt.ylabel('Precision', fontweight='bold')
    plt.title('Global Precision-Recall Curve', fontweight='bold')
    plt.legend(loc="lower left", frameon=True, shadow=True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'global_pr_curve.pdf'))
    plt.savefig(os.path.join(save_dir, 'global_pr_curve.png'), dpi=300)
    plt.close()

def plot_confusion_matrix(y_true, y_pred, save_dir):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Real (0)', 'Fake (1)'], 
                yticklabels=['Real (0)', 'Fake (1)'],
                annot_kws={"size": 14, "weight": "bold"})
    plt.xlabel('Predicted Label', fontweight='bold')
    plt.ylabel('True Label', fontweight='bold')
    plt.title('Global Confusion Matrix', fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'global_confusion_matrix.pdf'))
    plt.savefig(os.path.join(save_dir, 'global_confusion_matrix.png'), dpi=300)
    plt.close()

def plot_per_generator_metrics(metrics_dict, save_dir, metric_name='Accuracy'):
    # Known real datasets from Forensics-Bench
    REAL_DATASETS = {'imagenet', 'coco', 'celebahq', 'afhq', 'ffhq', 'lsun', 'landscape', 'metfaces', 'sfhq', 'face_synthetics'}
    
    generators = []
    values = []
    
    for gen, metrics in metrics_dict.items():
        if gen.lower() not in REAL_DATASETS:
            generators.append(gen)
            values.append(metrics[metric_name])
            
    if not generators:
        print("No generative models detected for generalization plot.")
        return
        
    # Sort by value descending
    sorted_indices = np.argsort(values)[::-1]
    generators = [generators[i] for i in sorted_indices]
    values = [values[i] for i in sorted_indices]
    
    plt.figure(figsize=(12, 10))
    # Use seaborn barplot with error bars removed for cleaner view
    ax = sns.barplot(x=values, y=generators, palette='mako')
    plt.xlabel(metric_name, fontweight='bold', fontsize=12)
    plt.ylabel('Generative Model', fontweight='bold', fontsize=12)
    plt.title(f'{metric_name} per Generative Model (Generalization Test)', fontweight='bold', fontsize=14)
    plt.xlim([0, 1.0])
    
    # Add data labels inside the bars
    for i, v in enumerate(values):
        ax.text(v + 0.01, i, f"{v:.4f}", color='black', va='center', fontweight='bold', fontsize=10)
        
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'per_generator_{metric_name.lower()}.pdf'))
    plt.savefig(os.path.join(save_dir, f'per_generator_{metric_name.lower()}.png'), dpi=300)
    plt.close()

def evaluate_and_graph(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Executing Deepfake Generalization Analysis on {device}...")
    
    os.makedirs(args.save_dir, exist_ok=True)

    val_transform = get_val_transforms(image_size=args.image_size)
    
    # We pass the parent directory (data_dir) since evaluate_full might be run from subfolder
    dataset = ForensicsBenchDataset(root_dir=args.data_dir, tsv_file='', transform=val_transform)
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    model = DualBranchDeepfakeDetector(pretrained_spatial=args.spatial_backbone, mask_prob=args.mask_prob)
    
    if os.path.exists(args.checkpoint):
        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded checkpoint for evaluation: {args.checkpoint}")
    else:
        print(f"CRITICAL ERROR: Checkpoint {args.checkpoint} not found. Please verify the path.")
        return
        
    model.to(device)
    model.eval()

    all_preds = []
    all_labels = []
    forgery_type_preds = defaultdict(list)
    forgery_type_labels = defaultdict(list)

    print(f"\nScanning Forensics-Bench dataloader... Warning: This will analyze exactly {len(dataset)} images.")
    with torch.no_grad():
        for images, labels, forgery_types in tqdm(loader, desc="Extracting Feature Tensors", unit="batch"):
            images = images.to(device, non_blocking=True)
            labels_np = labels.numpy()
            
            with torch.amp.autocast('cuda'):
                logits = model(images)
                
            probs = torch.sigmoid(logits).cpu().numpy()
            
            all_preds.extend(probs)
            all_labels.extend(labels_np)
            
            for p, l, t in zip(probs, labels_np, forgery_types):
                forgery_type_preds[t].append(p)
                forgery_type_labels[t].append(l)

    print("\n--- Generating IEEE Research Graphs ---")
    y_true = np.array(all_labels)
    y_score = np.array(all_preds)
    y_pred = (y_score > 0.5).astype(int)

    # 1. Plot Global ROC and PR
    try:
        plot_roc_curve(y_true, y_score, args.save_dir)
        print("-> Saved global_roc_curve.png/pdf")
        plot_pr_curve(y_true, y_score, args.save_dir)
        print("-> Saved global_pr_curve.png/pdf")
    except Exception as e:
        print(f"Error drawing ROC/PR: {e} (Does the dataset contain only 1 class?)")
        
    # 2. Plot Confusion Matrix
    try:
        plot_confusion_matrix(y_true, y_pred, args.save_dir)
        print("-> Saved global_confusion_matrix.png/pdf")
    except Exception as e:
        print(f"Error drawing Confusion Matrix: {e}")
    
    # Global Metrics Calculation
    global_acc = accuracy_score(y_true, y_pred)
    try:
        global_auc = roc_auc_score(y_true, y_score)
        global_ap = average_precision_score(y_true, y_score)
    except:
        global_auc, global_ap = float('nan'), float('nan')
        
    print(f"\nFinal Global Metrics = AUC: {global_auc:.4f} | AP: {global_ap:.4f} | Accuracy: {global_acc:.4f}")

    # 3. Calculate metrics per generative model exclusively
    per_gen_metrics = {}
    for t in forgery_type_preds.keys():
        t_labels = np.array(forgery_type_labels[t])
        t_preds = np.array(forgery_type_preds[t])
        t_classes = (t_preds > 0.5).astype(int)
        
        t_acc = accuracy_score(t_labels, t_classes)
        per_gen_metrics[t] = {'Accuracy': t_acc}

    # Plot Generalization Bar Chart
    plot_per_generator_metrics(per_gen_metrics, args.save_dir, metric_name='Accuracy')
    print(f"-> Saved per_generator_accuracy.png/pdf")
    
    print(f"\nSuccess! All research-grade graphics have been exported to '{os.path.abspath(args.save_dir)}'")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Evaluate Model and Generate IEEE Research Graphs")
    parser.add_argument('--data_dir', type=str, default='.', help="Directory containing ForensicsBench data")
    parser.add_argument('--checkpoint', type=str, required=True, help="Path to best_model.pth")
    parser.add_argument('--save_dir', type=str, default='./results', help="Directory to save output graphs")
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--image_size', type=int, default=224)
    parser.add_argument('--spatial_backbone', type=str, default='vit_base_patch16_224')
    parser.add_argument('--mask_prob', type=float, default=0.3) 
    
    args = parser.parse_args()
    evaluate_and_graph(args)
