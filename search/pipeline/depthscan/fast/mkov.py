import sys,os; os.environ["INK_BF16"]="0"; os.environ["KIT"]="/tmp/vc/repo/kit"; sys.path[:0]=["/tmp/vc/repo/extract","/tmp/vc/repo/kit"]; sys.path.append("/tmp/vc/ovlib")
import torch,zoo,openvino as ov
class W(torch.nn.Module):
    def __init__(s,m): super().__init__(); s.m=m
    def forward(s,x):
        y=s.m(x); y=y.get("ink",next(iter(y.values()))) if isinstance(y,dict) else y; return (y[0] if isinstance(y,(list,tuple)) else y).float()
v=zoo.load("argus3"); 
with torch.no_grad(): M=ov.convert_model(torch.export.export(W(v.m).eval(),(torch.randn(1,1,17,256,256),)))
ov.save_model(M,"/tmp/vc/argus3_logits.xml",compress_to_fp16=False); print("saved")
