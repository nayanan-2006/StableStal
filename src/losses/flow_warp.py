"""Bilinear pullback in native pixel-centre coordinates, align_corners=True."""
import torch
from torch.nn import functional as F


def adjacent(previous,current):
    if current!=previous+1 or previous<1:
        raise ValueError("Adjacent optical flow requires consecutive original frame indices")


def warp(previous,backward):
    if previous.ndim!=4 or backward.shape!=(previous.shape[0],2,*previous.shape[-2:]):
        raise ValueError("Expected BCHW image and aligned B2HW backward flow")
    h,w=previous.shape[-2:]
    if min(h,w)<2:
        raise ValueError("Degenerate spatial grid")
    flow=backward.detach().to(previous)
    y,x=torch.meshgrid(torch.arange(h,device=flow.device,dtype=flow.dtype),
                       torch.arange(w,device=flow.device,dtype=flow.dtype),indexing="ij")
    x=x+flow[:,0]
    y=y+flow[:,1]
    valid=(x>=0)&(x<=w-1)&(y>=0)&(y<=h-1)
    grid=torch.stack((2*x/(w-1)-1,2*y/(h-1)-1),dim=-1)
    grid=torch.where(valid[...,None],grid,torch.full_like(grid,3.))
    return F.grid_sample(previous,grid,mode="bilinear",padding_mode="zeros",align_corners=True),valid[:,None]
