import torch
from torch import nn


class CutGate(nn.Module):
    """Interval event indicator and peak RGB thumbnail difference in [0,1]."""
    def __init__(self):
        super().__init__()
        self.linear=nn.Linear(2,1)
        with torch.no_grad():
            self.linear.weight.copy_(torch.tensor([[2.,0.]]))
            self.linear.bias.fill_(-4.)

    def forward(self,features):
        return self.linear(features).sigmoid()
