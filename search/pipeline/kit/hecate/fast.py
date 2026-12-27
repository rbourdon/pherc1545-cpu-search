"""The official Hecate network, about 5 times faster on CPUs with AMX (same weights). Used by hrun.py."""
import sys,os,time,torch
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import hecate as H
class CL(nn.Module):
    def __init__(s,m): super().__init__(); s.m=m
    def forward(s,x): return s.m(x).contiguous(memory_format=torch.channels_last_3d)
def fast(ck):
    """Same network: batch norms folded into the convolutions, channels-last layout, bfloat16 on AMX."""
    M=H.load_model(ck); b=M.canonical.backbone
    b.conv1=fuse_conv_bn_eval(b.conv1,b.bn1); b.bn1=nn.Identity()
    for L in (b.layer1,b.layer2,b.layer3,b.layer4):
        for k in L:
            for i in "123": setattr(k,"conv"+i,fuse_conv_bn_eval(getattr(k,"conv"+i),getattr(k,"bn"+i))); setattr(k,"bn"+i,nn.Identity())
            if k.downsample is not None: k.downsample=fuse_conv_bn_eval(k.downsample[0],k.downsample[1])
    b.maxpool=CL(b.maxpool); [c.to(memory_format=torch.channels_last_3d) for c in M.modules() if isinstance(c,nn.Conv3d)]; return M
