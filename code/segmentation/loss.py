import torch
import torch.nn as nn

class DiceLoss(nn.Module):
    """Dice损失函数"""
    def __init__(self, smooth=1.0):
        super(DiceLoss, self).__init__()
        self.smooth = smooth
    
    def forward(self, inputs, targets):
        # 应用sigmoid激活函数
        inputs = torch.sigmoid(inputs)
        
        # 展平预测和目标
        inputs = inputs.view(-1)
        targets = targets.view(-1)
        
        # 计算Dice系数
        intersection = (inputs * targets).sum()
        dice = (2. * intersection + self.smooth) / (inputs.sum() + targets.sum() + self.smooth)
        
        return 1 - dice

class CombinedLoss(nn.Module):
    """组合损失函数：Dice + BCE"""
    def __init__(self, alpha=0.5, smooth=1.0):
        super(CombinedLoss, self).__init__()
        self.alpha = alpha
        self.dice_loss = DiceLoss(smooth=smooth)
        self.bce_loss = nn.BCEWithLogitsLoss()
    
    def forward(self, inputs, targets):
        dice = self.dice_loss(inputs, targets)
        bce = self.bce_loss(inputs, targets)
        return self.alpha * dice + (1 - self.alpha) * bce