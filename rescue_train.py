import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from models.dual_branch_net import DualBranchDeepfakeDetector
from datasets.forensics_bench import ForensicsBenchDataset
from datasets.transforms import get_val_transforms

def rescue_model():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("Initiating V2 Emergency Model Rescue Protocol...")

    # Load a BRAND NEW model with healthy ImageNet weights
    # We DO NOT load the corrupted stage1 checkpoint anymore!
    print("Loading pristine ViT backbone (discarding corrupted weights)...")
    model = DualBranchDeepfakeDetector(pretrained_spatial='vit_base_patch16_224')
    model.to(device)

    # Freeze EVERYTHING except the final classifier
    for param in model.parameters():
        param.requires_grad = False
    for param in model.classifier.parameters():
        param.requires_grad = True

    # Re-initialize the classifier
    for m in model.classifier.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    # Load a BALANCED dataset from the actual ForensicsBench folders
    transform = get_val_transforms(image_size=224)
    dataset = ForensicsBenchDataset(root_dir='.', transform=transform)
    
    real_indices = [i for i, sample in enumerate(dataset.samples) if sample[1] == 0.0]
    fake_indices = [i for i, sample in enumerate(dataset.samples) if sample[1] == 1.0]

    if len(real_indices) == 0 or len(fake_indices) == 0:
        print(f"CRITICAL ERROR: Cannot find balanced images! Real: {len(real_indices)}, Fake: {len(fake_indices)}")
        return

    # Take 500 Real and 500 Fake images for a stronger fine-tune
    num_samples = min(500, len(real_indices), len(fake_indices))
    balanced_indices = real_indices[:num_samples] + fake_indices[:num_samples]
    balanced_dataset = Subset(dataset, balanced_indices)
    loader = DataLoader(balanced_dataset, batch_size=32, shuffle=True)

    # Lower learning rate to prevent exploding loss
    optimizer = optim.Adam(model.classifier.parameters(), lr=5e-4)
    criterion = nn.BCEWithLogitsLoss()

    print(f"Training on {len(balanced_indices)} balanced images to build a working classifier...")
    model.train()
    
    # Train for 5 epochs
    for epoch in range(5):
        total_loss = 0
        correct = 0
        for images, labels, _ in loader:
            images, labels = images.to(device), labels.to(device).float()
            
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            preds = (torch.sigmoid(logits) > 0.5).float()
            correct += (preds == labels).sum().item()
            
        print(f"Rescue Epoch {epoch+1} | Loss: {total_loss/len(loader):.4f} | Accuracy: {correct/len(balanced_indices)*100:.2f}%")

    # Save the newly rescued model
    os.makedirs('./checkpoints/rescued_model', exist_ok=True)
    save_path = './checkpoints/rescued_model/best_model.pth'
    torch.save({'model_state_dict': model.state_dict()}, save_path)
    print(f"Rescue Complete! Healthy model saved to: {save_path}")

if __name__ == '__main__':
    rescue_model()
