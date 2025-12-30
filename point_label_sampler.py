import numpy as np
import torch
from torch.utils.data import Dataset
import cv2
from PIL import Image
import os


class PointLabelSampler:
    
    def __init__(self, sampling_rate=0.01, strategy='random'):
        self.sampling_rate = sampling_rate
        self.strategy = strategy
        
    def sample_points(self, mask):
        h, w = mask.shape
        total_pixels = h * w
        num_samples = int(total_pixels * self.sampling_rate)
        
        sampled_mask = np.full_like(mask, 255, dtype=np.uint8)
        
        if self.strategy == 'random':
            indices = np.random.choice(total_pixels, num_samples, replace=False)
            flat_mask = mask.flatten()
            flat_sampled = sampled_mask.flatten()
            flat_sampled[indices] = flat_mask[indices]
            sampled_mask = flat_sampled.reshape(h, w)
            
        elif self.strategy == 'stratified':
            unique_classes = np.unique(mask)
            unique_classes = unique_classes[unique_classes != 255]
            
            for cls in unique_classes:
                class_mask = (mask == cls)
                class_indices = np.where(class_mask.flatten())[0]
                
                if len(class_indices) > 0:
                    num_class_samples = max(1, int(num_samples * np.sum(class_mask) / total_pixels))
                    num_class_samples = min(num_class_samples, len(class_indices))
                    
                    selected = np.random.choice(class_indices, num_class_samples, replace=False)
                    flat_sampled = sampled_mask.flatten()
                    flat_sampled[selected] = cls
                    sampled_mask = flat_sampled.reshape(h, w)
                    
        elif self.strategy == 'class_balanced':
            unique_classes = np.unique(mask)
            unique_classes = unique_classes[unique_classes != 255]
            
            samples_per_class = num_samples // len(unique_classes) if len(unique_classes) > 0 else num_samples
            
            for cls in unique_classes:
                class_mask = (mask == cls)
                class_indices = np.where(class_mask.flatten())[0]
                
                if len(class_indices) > 0:
                    num_class_samples = min(samples_per_class, len(class_indices))
                    selected = np.random.choice(class_indices, num_class_samples, replace=False)
                    flat_sampled = sampled_mask.flatten()
                    flat_sampled[selected] = cls
                    sampled_mask = flat_sampled.reshape(h, w)
        
        return sampled_mask


class RemoteSensingDataset(Dataset):
    
    def __init__(self, image_dir, mask_dir, image_list, sampling_rate=0.01,
                 sampling_strategy='random', transform=None, use_point_labels=True):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.image_list = image_list
        self.transform = transform
        self.use_point_labels = use_point_labels
        
        if use_point_labels:
            self.sampler = PointLabelSampler(sampling_rate, sampling_strategy)
        else:
            self.sampler = None
            
    def __len__(self):
        return len(self.image_list)
    
    def __getitem__(self, idx):
        img_name = self.image_list[idx]
        
        img_path = os.path.join(self.image_dir, f"{img_name}.png")
        if not os.path.exists(img_path):
            img_path = os.path.join(self.image_dir, f"{img_name}.jpg")
        
        image = Image.open(img_path).convert('RGB')
        image = np.array(image)
        
        mask_path = os.path.join(self.mask_dir, f"{img_name}.png")
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        
        if mask is None:
            mask_rgb = cv2.imread(mask_path, cv2.IMREAD_COLOR)
            if mask_rgb is not None:
                mask = self._rgb_to_class_mask(mask_rgb)
            else:
                raise FileNotFoundError(f"Mask not found: {mask_path}")
        
        if self.use_point_labels and self.sampler:
            mask = self.sampler.sample_points(mask)
        
        if self.transform:
            image, mask = self.transform(image, mask)
        else:
            if isinstance(image, np.ndarray):
                image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
            if isinstance(mask, np.ndarray):
                mask = torch.from_numpy(mask).long()
        
        if isinstance(mask, torch.Tensor) and mask.dtype != torch.long:
            mask = mask.long()
        
        return image, mask
    
    def _rgb_to_class_mask(self, rgb_mask):
        h, w = rgb_mask.shape[:2]
        class_mask = np.zeros((h, w), dtype=np.uint8)
        
        bg_mask = (rgb_mask[:, :, 0] == 0) & (rgb_mask[:, :, 1] == 0) & (rgb_mask[:, :, 2] == 0)
        class_mask[bg_mask] = 0
        
        boundary_mask = (rgb_mask[:, :, 0] == 138) & (rgb_mask[:, :, 1] == 162) & (rgb_mask[:, :, 2] == 105)
        class_mask[boundary_mask] = 1
        
        ring_mask = (rgb_mask[:, :, 0] == 107) & (rgb_mask[:, :, 1] == 117) & (rgb_mask[:, :, 2] == 237)
        class_mask[ring_mask] = 2
        
        return class_mask
