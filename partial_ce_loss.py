import torch
import torch.nn as nn
import torch.nn.functional as F


class PartialCrossEntropyLoss(nn.Module):
    
    def __init__(self, ignore_index=255, reduction='mean', weight=None):
        super(PartialCrossEntropyLoss, self).__init__()
        self.ignore_index = ignore_index
        self.reduction = reduction
        self.weight = weight
        
    def forward(self, predictions, targets):
        if targets.dtype != torch.long:
            targets = targets.long()
        
        mask_labeled = (targets != self.ignore_index).float()
        num_labeled = mask_labeled.sum()
        
        if num_labeled == 0:
            return torch.tensor(0.0, device=predictions.device, requires_grad=True)
        
        ce_loss = F.cross_entropy(
            predictions, 
            targets, 
            ignore_index=self.ignore_index,
            weight=self.weight,
            reduction='none'
        )
        
        masked_loss = ce_loss * mask_labeled
        
        if self.reduction == 'mean':
            loss = masked_loss.sum() / num_labeled
        elif self.reduction == 'sum':
            loss = masked_loss.sum()
        else:
            loss = masked_loss
        
        return loss
