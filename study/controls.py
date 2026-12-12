from pathlib import Path
import sys,json,ast,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from policy import choose
from vendor.dpqn import calc_reward,DPQN
import numpy as np,torch
root=Path(__file__).resolve().parents[1];s=(root/'sources/notebook-source.txt').read_text();v=(root/'vendor/dpqn.py').read_text()
for name,begin,end in [('DPQN','class DPQN(','## Reward Function'),('calc_reward','def calc_reward(','ds.features.std(0)')]:
 part=s[s.index(begin):s.index(end,s.index(begin))].strip();assert part in v,name
checks=0
for spent in range(6):
 for budget in range(1,7):
  for mask in range(8):
   costs=[1,2,4];scores=[2.,6.,20.]
   for arm in ['postcheck','reject-stop','affordable','cheapest']:
    a=choose(scores,costs,mask,spent,budget,arm)
    if a is not None:
     assert not mask>>a&1
     if arm!='postcheck':assert spent+costs[a]<=budget
    checks+=1
assert choose([1,2,100],[1,1,5],0,0,3,'postcheck')==2
assert choose([1,2,100],[1,1,5],0,0,3,'reject-stop') is None
assert choose([1,2,100],[1,1,5],0,0,3,'affordable')==1
assert calc_reward(torch.tensor([.1,.9]),torch.tensor([.4,.6]),'Bayesian-L1')>.59
m=DPQN({'n_features':16,'n_classes':10,'n_hiddens':[32,16],'share_pq':True},torch.device('cpu'));x=np.full((1,16),np.nan);x[0,0]=1
with torch.no_grad():a=m.forward(x.copy(),'Q')['pred_q'].item();assert a!=0 and a<16;assert abs(m.confidence(x.copy(),4).sum().item()-1)<1e-6
(root/'results/preflight-controls.json').write_text(json.dumps({'passed':True,'selection_fixtures':checks,'source_bodies_exact':True,'source_forward_smoke':True},indent=2)+'\n');print('All',checks,'selection fixtures, source identity and forward smoke pass')
