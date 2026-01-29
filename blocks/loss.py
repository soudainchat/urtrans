import torch
import torch.nn as nn


class FocalLoss(nn.Module):
    def __init__(self, pos_weight=None, gamma=2.0, reduction='mean'):
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        self.pos_weight = pos_weight

    def forward(self, inputs, targets):
        targets = targets * 0.9 + 0.05
        bce_loss = torch.nn.functional.binary_cross_entropy_with_logits(inputs, targets, pos_weight=self.pos_weight,
                                                                        reduction='none')
        pt = torch.exp(-bce_loss)
        f_loss = (1 - pt) ** self.gamma * bce_loss
        if self.reduction == 'mean':
            return f_loss.mean()
        elif self.reduction == 'sum':
            return f_loss.sum()
        return f_loss
