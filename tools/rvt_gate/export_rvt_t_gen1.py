import sys, os, json, numpy as np, torch
R=os.path.dirname(os.path.abspath(__file__)); RVT=os.path.join(R,'RVT'); sys.path.insert(0,RVT); os.chdir(RVT)
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
with initialize_config_dir(config_dir=os.path.join(RVT,'config'), version_base=None):
    cfg=compose(config_name='val', overrides=['model=rnndet','dataset=gen1','+experiment/gen1=tiny',
        'checkpoint=dummy','dataset.path=/tmp','hardware.gpus=0','batch_size.eval=1','hardware.num_workers.eval=0','use_test_set=0'])
from config.modifier import dynamically_modify_train_config
dynamically_modify_train_config(cfg)
from modules.utils.fetch import fetch_model_module

import torch as th
from models.layers.rnn import DWSConvLSTM2d
def _lstm_forward(self, x, h_and_c_previous=None):
    if h_and_c_previous is None:
        h_and_c_previous=(th.zeros_like(x), th.zeros_like(x))
    h_tm1, c_tm1 = h_and_c_previous
    if self.conv_only_hidden: h_tm1 = self.conv3x3_dws(h_tm1)
    xh = th.cat((x, h_tm1), dim=1)
    if not self.conv_only_hidden: xh = self.conv3x3_dws(xh)
    mix = self.conv1x1(xh); d=self.dim
    gates = th.sigmoid(mix[:, :3*d]); cell_input = th.tanh(mix[:, 3*d:])
    f=gates[:, :d]; i=gates[:, d:2*d]; o=gates[:, 2*d:3*d]
    c_t = f * c_tm1 + i * cell_input
    return o * th.tanh(c_t), c_t
DWSConvLSTM2d.forward=_lstm_forward
module=fetch_model_module(cfg)
ck=torch.load(os.path.join(R,'rvt-t-gen1.ckpt'),map_location='cpu')
missing,unexpected=module.load_state_dict(ck['state_dict'],strict=False)
print('missing',len(missing),missing[:3],'unexpected',len(unexpected),unexpected[:3])
mdl=module.mdl.eval()
nfix=0
for mm in mdl.modules():
    if isinstance(mm,torch.nn.Upsample) and mm.mode=='nearest-exact': mm.mode='nearest'; nfix+=1
for mm in mdl.modules():
    if hasattr(mm,'upsample') and callable(getattr(mm,'upsample')): mm.upsample=(lambda x: torch.nn.functional.interpolate(x,scale_factor=2,mode='nearest')); nfix+=1
print('upsample nearest-exact->nearest patched:',nfix)
hw=cfg.model.backbone.get('in_res_hw',None); hw=tuple(hw) if hw else None
print('in_res_hw',hw,'partition',OmegaConf.to_container(cfg.model.backbone.stage.attention).get('partition_size'))
H,W=(hw if hw else (256,320)); C=int(cfg.model.backbone.input_channels)
x=torch.randn(1,C,H,W)
with torch.no_grad():
    feats,states=mdl.forward_backbone(x,previous_states=None)
shapes=[(tuple(h.shape),tuple(c.shape)) for h,c in states]; print('state shapes',shapes)
class Wrap(torch.nn.Module):
    def __init__(s,m): super().__init__(); s.m=m
    def forward(s,x,*st):
        prev=[(st[2*i],st[2*i+1]) for i in range(len(st)//2)]
        feats,new=s.m.forward_backbone(x,previous_states=prev)
        out,_=s.m.forward_detect(backbone_features=feats)
        flat=[t for hc in new for t in hc]
        return (out,*flat)
w=Wrap(mdl).eval()
st=[torch.zeros(sh) for hc in shapes for sh in hc]
with torch.no_grad(): ref=w(x,*st)
print('detector output',tuple(ref[0].shape))
names=['x']+[f'{k}{i}' for i in range(len(shapes)) for k in ('h','c')]
onames=['out']+[f'{k}{i}_out' for i in range(len(shapes)) for k in ('h','c')]
onnx_path=os.path.join(R,'rvt_t_gen1.onnx')
torch.onnx.export(w,(x,*st),onnx_path,input_names=names,output_names=onames,opset_version=17,do_constant_folding=True,dynamic_axes=None)
import onnx, onnxruntime as ort, onnxsim
m=onnx.load(onnx_path); onnx.checker.check_model(m)
m,_ok=onnxsim.simplify(m); print('onnxsim ok',_ok); onnx_path=onnx_path.replace('.onnx','.sim.onnx'); onnx.save(m,onnx_path)
from collections import Counter
ops=Counter(n.op_type for n in m.graph.node); print('ops',len(m.graph.node),dict(ops.most_common()))
sess=ort.InferenceSession(onnx_path,providers=['CPUExecutionProvider'])
feed={'x':x.numpy()}; feed.update({n:s.numpy() for n,s in zip(names[1:],st)})
o=sess.run(None,feed)
print('onnx vs torch max|d| out %.3g'%np.abs(o[0]-ref[0].numpy()).max(), 'states %.3g'%max(np.abs(a-b.numpy()).max() for a,b in zip(o[1:],ref[1:])))
# second step with carried state: parity
with torch.no_grad(): ref2=w(x,*[t for t in ref[1:]])
feed2={'x':x.numpy()}; feed2.update({n:t for n,t in zip(names[1:],o[1:])}); o2=sess.run(None,feed2)
print('step2 max|d| out %.3g'%np.abs(o2[0]-ref2[0].numpy()).max())
print('onnx size MB %.1f'%(os.path.getsize(onnx_path)/1e6)); print('params M %.2f'%(sum(p.numel() for p in mdl.parameters())/1e6))
