import os
import argparse
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import average_precision_score, roc_auc_score, accuracy_score
from collections import defaultdict

from models import DualBranchDeepfakeDetector
from datasets import ForensicsBenchDataset, get_val_transforms

def evaluate(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Evaluating on {device}")

    val_transform = get_val_transforms(image_size=args.image_size)
    dataset = ForensicsBenchDataset(root_dir=args.data_dir, tsv_file=args.tsv_file, transform=val_transform)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    # Initialize Model with optional ablation arguments
    model = DualBranchDeepfakeDetector(pretrained_spatial=args.spatial_backbone, mask_prob=args.mask_prob if not args.ablate_masking else 0.0)
    
    if os.path.exists(args.checkpoint):
        checkpoint = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded checkpoint from {args.checkpoint}")
    else:
        print(f"Warning: Checkpoint {args.checkpoint} not found. Evaluating randomly initialized weights.")
        
    model.to(device)
    model.eval()

    all_preds, all_labels = [], []
    forgery_type_preds = defaultdict(list)
    forgery_type_labels = defaultdict(list)

    with torch.no_grad():
        for images, labels, forgery_types in tqdm(loader, desc="Evaluating"):
            images = images.to(device, non_blocking=True)
            labels_np = labels.numpy()
            
            logits = model(images)
            probs = torch.sigmoid(logits).cpu().numpy()
            
            all_preds.extend(probs)
            all_labels.extend(labels_np)
            
            for p, l, t in zip(probs, labels_np, forgery_types):
                forgery_type_preds[t].append(p)
                forgery_type_labels[t].append(l)

    # Aggregate Metrics
    try:
        auc = roc_auc_score(all_labels, all_preds)
        ap = average_precision_score(all_labels, all_preds)
    except ValueError:
        auc, ap = 0.0, 0.0 # Occurs if only one class exists in test set
    acc = accuracy_score(all_labels, [1 if p > 0.5 else 0 for p in all_preds])

    print("\n=== Overall Forensics-Bench Results ===")
    print(f"AUC: {auc:.4f} | AP: {ap:.4f} | Accuracy: {acc:.4f}\n")

    print("=== Results per Forgery Type ===")
    for t in forgery_type_preds.keys():
        t_labels = forgery_type_labels[t]
        t_preds = forgery_type_preds[t]
        
        # Require both classes to compute AUC properly
        if len(set(t_labels)) > 1:
            t_auc = roc_auc_score(t_labels, t_preds)
            t_ap = average_precision_score(t_labels, t_preds)
            print(f"{t}: AUC={t_auc:.4f}, AP={t_ap:.4f}")
        else:
            t_acc = accuracy_score(t_labels, [1 if p > 0.5 else 0 for p in t_preds])
            print(f"{t}: Accuracy={t_acc:.4f} (Only one class present)")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, required=True, help="Directory containing ForensicsBench data")
    parser.add_argument('--tsv_file', type=str, default='ForensicsBench.tsv')
    parser.add_argument('--checkpoint', type=str, required=True, help="Path to best_model.pth")
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--image_size', type=int, default=224)
    parser.add_argument('--spatial_backbone', type=str, default='vit_base_patch16_224')
    parser.add_argument('--mask_prob', type=float, default=0.3)
    
    # Ablation arguments
    parser.add_argument('--ablate_masking', action='store_true', help="Disable masking layer for ablation study")
    
    args = parser.parse_args()
    evaluate(args)
