import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import os
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt

from partial_ce_loss import PartialCrossEntropyLoss
from segmentation_model import SimpleSegmentationModel
from point_label_sampler import RemoteSensingDataset


class Trainer:
    
    def __init__(self, model, train_loader, val_loader, criterion, optimizer, device, num_classes, save_dir='./checkpoints'):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.num_classes = num_classes
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(exist_ok=True)
        
        self.train_losses = []
        self.val_losses = []
        self.val_ious = []
        
    def train_epoch(self):
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        pbar = tqdm(self.train_loader, desc='Training')
        for images, masks in pbar:
            images = images.to(self.device)
            masks = masks.to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self.model(images)
            
            if isinstance(outputs, dict):
                logits = outputs['out']
            else:
                logits = outputs
            
            loss = self.criterion(logits, masks)
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            pbar.set_postfix({'loss': loss.item()})
        
        return total_loss / num_batches
    
    def validate(self):
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        all_preds = []
        all_masks = []
        
        with torch.no_grad():
            for images, masks in tqdm(self.val_loader, desc='Validating'):
                images = images.to(self.device)
                masks = masks.to(self.device)
                
                outputs = self.model(images)
                if isinstance(outputs, dict):
                    logits = outputs['out']
                else:
                    logits = outputs
                
                loss = self.criterion(logits, masks)
                total_loss += loss.item()
                num_batches += 1
                
                preds = torch.argmax(logits, dim=1)
                all_preds.append(preds.cpu().numpy())
                all_masks.append(masks.cpu().numpy())
        
        iou = self.compute_iou(all_preds, all_masks)
        return total_loss / num_batches, iou
    
    def compute_iou(self, preds_list, masks_list):
        preds = np.concatenate(preds_list, axis=0)
        masks = np.concatenate(masks_list, axis=0)
        
        ious = []
        for cls in range(self.num_classes):
            pred_cls = (preds == cls)
            mask_cls = (masks == cls)
            
            intersection = (pred_cls & mask_cls).sum()
            union = (pred_cls | mask_cls).sum()
            
            if union > 0:
                iou = intersection / union
                ious.append(iou)
        
        return np.mean(ious) if ious else 0.0
    
    def train(self, num_epochs, save_best=True):
        best_iou = 0.0
        
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch+1}/{num_epochs}")
            
            train_loss = self.train_epoch()
            self.train_losses.append(train_loss)
            
            val_loss, val_iou = self.validate()
            self.val_losses.append(val_loss)
            self.val_ious.append(val_iou)
            
            print(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val IoU: {val_iou:.4f}")
            
            if save_best and val_iou > best_iou:
                best_iou = val_iou
                self.save_checkpoint(epoch, is_best=True)
                print(f"Saved best model with IoU: {best_iou:.4f}")
            
            if (epoch + 1) % 10 == 0:
                self.save_checkpoint(epoch, is_best=False)
        
        self.plot_training_curves()
    
    def save_checkpoint(self, epoch, is_best=False):
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'val_ious': self.val_ious
        }
        
        if is_best:
            torch.save(checkpoint, self.save_dir / 'best_model.pth')
        else:
            torch.save(checkpoint, self.save_dir / f'checkpoint_epoch_{epoch}.pth')
    
    def plot_training_curves(self):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        axes[0].plot(self.train_losses, label='Train Loss')
        axes[0].plot(self.val_losses, label='Val Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Training and Validation Loss')
        axes[0].legend()
        axes[0].grid(True)
        
        axes[1].plot(self.val_ious, label='Val IoU')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('IoU')
        axes[1].set_title('Validation IoU')
        axes[1].legend()
        axes[1].grid(True)
        
        plt.tight_layout()
        plt.savefig(self.save_dir / 'training_curves.png')
        plt.close()


def create_data_loaders(image_dir, mask_dir, image_list_file, sampling_rate=0.01,
                        sampling_strategy='random', batch_size=4, num_workers=2,
                        use_point_labels=True):
    
    with open(image_list_file, 'r') as f:
        image_list = [line.strip() for line in f.readlines()]
    
    split_idx = int(len(image_list) * 0.8)
    train_list = image_list[:split_idx]
    val_list = image_list[split_idx:]
    
    def simple_transform(image, mask):
        if isinstance(image, np.ndarray):
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        if isinstance(mask, np.ndarray):
            mask = torch.from_numpy(mask).long()
        if isinstance(mask, torch.Tensor) and mask.dtype != torch.long:
            mask = mask.long()
        return image, mask
    
    train_dataset = RemoteSensingDataset(
        image_dir=image_dir,
        mask_dir=mask_dir,
        image_list=train_list,
        sampling_rate=sampling_rate,
        sampling_strategy=sampling_strategy,
        transform=simple_transform,
        use_point_labels=use_point_labels
    )
    
    val_dataset = RemoteSensingDataset(
        image_dir=image_dir,
        mask_dir=mask_dir,
        image_list=val_list,
        sampling_rate=sampling_rate,
        sampling_strategy=sampling_strategy,
        transform=simple_transform,
        use_point_labels=False
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    
    return train_loader, val_loader


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Train segmentation model with point annotations')
    parser.add_argument('--image-dir', type=str, required=True, help='Directory containing images')
    parser.add_argument('--mask-dir', type=str, required=True, help='Directory containing masks')
    parser.add_argument('--image-list', type=str, required=True, help='File with image list')
    parser.add_argument('--num-classes', type=int, default=5, help='Number of classes')
    parser.add_argument('--sampling-rate', type=float, default=0.01, help='Point label sampling rate')
    parser.add_argument('--sampling-strategy', type=str, default='random', 
                       choices=['random', 'stratified', 'class_balanced'],
                       help='Point sampling strategy')
    parser.add_argument('--batch-size', type=int, default=4, help='Batch size')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--save-dir', type=str, default='./checkpoints', help='Save directory')
    parser.add_argument('--use-point-labels', action='store_true', help='Use point labels')
    
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model = SimpleSegmentationModel(num_classes=args.num_classes)
    model = model.to(device)
    
    train_loader, val_loader = create_data_loaders(
        image_dir=args.image_dir,
        mask_dir=args.mask_dir,
        image_list_file=args.image_list,
        sampling_rate=args.sampling_rate,
        sampling_strategy=args.sampling_strategy,
        batch_size=args.batch_size,
        use_point_labels=args.use_point_labels
    )
    
    criterion = PartialCrossEntropyLoss(ignore_index=255)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        num_classes=args.num_classes,
        save_dir=args.save_dir
    )
    
    trainer.train(num_epochs=args.epochs)
    print("Training completed!")


if __name__ == '__main__':
    main()
