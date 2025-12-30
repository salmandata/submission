import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleSegmentationModel(nn.Module):
    
    def __init__(self, num_classes=3, in_channels=3):
        super(SimpleSegmentationModel, self).__init__()
        
        self.enc1 = self._conv_block(in_channels, 64)
        self.enc2 = self._conv_block(64, 128)
        self.enc3 = self._conv_block(128, 256)
        self.enc4 = self._conv_block(256, 512)
        
        self.dec1 = self._conv_block(512, 256)
        self.dec2 = self._conv_block(256, 128)
        self.dec3 = self._conv_block(128, 64)
        
        self.final = nn.Conv2d(64, num_classes, kernel_size=1)
        
        self.pool = nn.MaxPool2d(2, 2)
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        
    def _conv_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        
        d1 = self.dec1(self.upsample(e4))
        d2 = self.dec2(self.upsample(d1))
        d3 = self.dec3(self.upsample(d2))
        
        out = self.final(d3)
        
        return {'out': out}
