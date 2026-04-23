import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from models import DualBranchDeepfakeDetector
from datasets import GenImageDataset, get_train_transforms, get_val_transforms

def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Datasets and Loaders
    print("Loading GenImage Dataset...")
    train_transform = get_train_transforms(image_size=args.image_size)
    val_transform = get_val_transforms(image_size=args.image_size)

    # Assuming GenImage is located at args.data_dir
    train_dataset = GenImageDataset(root_dir=args.data_dir, split='train', transform=train_transform)
    val_dataset = GenImageDataset(root_dir=args.data_dir, split='val', transform=val_transform)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True)

    # Model
    model = DualBranchDeepfakeDetector(pretrained_spatial=args.spatial_backbone, mask_prob=args.mask_prob)
    model.to(device)

    if args.resume:
        print(f"Resuming training from {args.resume}...")
        checkpoint = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        # FREEZE THE ViT: Lock the spatial branch so the AI is forced to learn
        # new generative frequency artifacts instead of semantic shortcuts!
        for param in model.spatial_branch.parameters():
            param.requires_grad = False
            
        # RE-INITIALIZE THE CLASSIFIER HEAD: Destroy the degenerate shortcut
        # mapping so the model actually has to relearn BigGAN signatures!
        for m in model.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            
        print("Spatial backbone explicitly frozen and Classifier re-initialized for Stage 2 fine-tuning.")

    # Loss & Optimizer
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    # AMP Scaler for mixed-precision training
    scaler = torch.amp.GradScaler('cuda')

    best_val_loss = float('inf')
    patience_counter = 0
    os.makedirs(args.save_dir, exist_ok=True)

    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs} [Train]")
        for images, labels in progress_bar:
            # Instantly shoot the batch of images and labels to the GPU
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True).float()
            
            optimizer.zero_grad()
            
            # Run forward pass using Mixed Precision
            with torch.amp.autocast('cuda'):
                logits = model(images)
                loss = criterion(logits, labels)
            
            # Scale loss and backpropagate using accelerated FP16 gradients
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            train_loss += loss.item() * images.size(0)
            preds = (torch.sigmoid(logits) > 0.5).float()
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)
            
            progress_bar.set_postfix({'loss': loss.item()})
            
        scheduler.step()
        
        train_loss /= train_total
        train_acc = train_correct / train_total
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc=f"Epoch {epoch+1}/{args.epochs} [Val]"):
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True).float()
                
                with torch.amp.autocast('cuda'):
                    logits = model(images)
                    loss = criterion(logits, labels)
                
                val_loss += loss.item() * images.size(0)
                preds = (torch.sigmoid(logits) > 0.5).float()
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)
                
        val_loss /= val_total if val_total > 0 else 1
        val_acc = val_correct / val_total if val_total > 0 else 0
        
        print(f"Epoch {epoch+1}: Train Loss/Acc: {train_loss:.4f}/{train_acc:.4f} | Val Loss/Acc: {val_loss:.4f}/{val_acc:.4f}")
        
        if val_loss < best_val_loss and val_total > 0:
            best_val_loss = val_loss
            patience_counter = 0
            ckpt_path = os.path.join(args.save_dir, "best_model.pth")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': best_val_loss,
            }, ckpt_path)
            print(f"Saved new best model to {ckpt_path}")
        else:
            patience_counter += 1
            print(f"Validation loss did not improve. Patience: {patience_counter}/{args.patience}")
            if patience_counter >= args.patience:
                print(f"Early stopping triggered after {epoch+1} epochs! Safeguarding against Overfitting.")
                break
            
    print("Training complete.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train GenImage Engine")
    parser.add_argument('--data_dir', type=str, required=True, help="Path to GenImage dataset")
    parser.add_argument('--save_dir', type=str, default='./checkpoints', help="Where to save models")
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--image_size', type=int, default=224)
    parser.add_argument('--spatial_backbone', type=str, default='vit_base_patch16_224')
    parser.add_argument('--mask_prob', type=float, default=0.3)
    parser.add_argument('--resume', type=str, default=None, help="Path to checkpoint to resume from")
    parser.add_argument('--patience', type=int, default=3, help="Early stopping patience window")
    
    args = parser.parse_args()
    train(args)
