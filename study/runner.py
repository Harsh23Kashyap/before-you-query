from pathlib import Path
import sys,json,gzip,hashlib,random
import numpy as np,torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from vendor.dpqn import DPQN,calc_reward
from policy import ARMS,choose
ROOT=Path(__file__).resolve().parents[1];SEEDS=[11,23,37,51,71];BUDGETS=[4,8,12,16,20]
torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
def model():return DPQN({'n_features':16,'n_classes':10,'n_hiddens':[32,16],'share_pq':True},torch.device('cpu'))
def context_seed(seed,i,mask):return int.from_bytes(hashlib.sha256(f'{seed}:{i}:{mask}'.encode()).digest()[:4],'little')%(2**31)
def train(seed,d,out):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);rng=np.random.RandomState(seed);m=model();opt=torch.optim.Adam(m.parameters(),lr=.001);losses=[];ids=d['train'];x=d['x'];y=d['y']
 for step in range(2000):
  selected=rng.choice(ids,128);before=x[selected].copy();after=before.copy();actions=[]
  for j in range(128):
   count=rng.randint(16);known=rng.choice(16,count,replace=False);missing=np.setdiff1d(np.arange(16),known);a=int(rng.choice(missing));before[j,missing]=np.nan;after[j]=before[j];after[j,a]=x[selected[j],a];actions.append(a)
  opt.zero_grad();loss_p=torch.nn.functional.cross_entropy(m.forward(before,'P')['op'],torch.as_tensor(y[selected],dtype=torch.long));loss_p.backward();opt.step();loss_q=None
  if step>=1000:
   with torch.no_grad():
    ca=m.forward(np.repeat(before,32,axis=0),'P')['op_prob'].reshape(128,32,10).mean(1);cb=m.forward(np.repeat(after,32,axis=0),'P')['op_prob'].reshape(128,32,10).mean(1)
    target=torch.tensor([calc_reward(a,b,'Bayesian-L1') for a,b in zip(ca,cb)],dtype=torch.float32)
   opt.zero_grad();oq=m.forward(before,'Q')['oq'].gather(1,torch.tensor(actions).reshape(-1,1)).ravel();loss_q=torch.nn.functional.mse_loss(oq,target);loss_q.backward();opt.step()
  if step%250==0:losses.append({'step':step,'p_loss':loss_p.item(),'q_loss':None if loss_q is None else loss_q.item()});print('seed',seed,'training step',step,flush=True)
 np.savez_compressed(out/f'model-{seed}.npz',**{k:v.detach().numpy() for k,v in m.state_dict().items()});return m,losses

def evaluate(seed,m,d):
 states={};episodes=[]
 def state(i,mask):
  key=f'{i}:{mask}'
  if key not in states:
   torch.manual_seed(context_seed(seed,i,mask));xx=d['x'][i].copy().reshape(1,-1);xx[:,[j for j in range(16) if not mask>>j&1]]=np.nan
   with torch.no_grad():p=m.confidence(xx,64);q=m.forward(np.repeat(xx,64,axis=0),'Q')['oq'].mean(0)[:16]
   states[key]={'id':int(i),'mask':mask,'probabilities':p.tolist(),'q_scores':q.tolist(),'prediction':int(p.argmax())}
  return states[key]
 for scenario,costs in [('heterogeneous',[1+j%4 for j in range(16)]),('uniform',[1]*16)]:
  for budget in BUDGETS:
   for i in d['test']:
    for arm in ARMS:
     mask=spent=0;actions=[];trail=[]
     while True:
      s=state(int(i),mask);a=choose(s['q_scores'],costs,mask,spent,budget,arm)
      if a is None:break
      trail.append(mask);actions.append(a);spent+=costs[a];mask|=1<<a
     final=state(int(i),mask);episodes.append({'test_id':int(i),'scenario':scenario,'budget':budget,'arm':arm,'actions':actions,'before_masks':trail,'final_mask':mask,'spent':spent,'prediction':final['prediction'],'confidence':max(final['probabilities'])})
   print('seed',seed,scenario,'budget',budget,'evaluated',flush=True)
 return {'seed':seed,'states':states,'episodes':episodes}
if __name__=='__main__':
 out=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results/first'
 if out.exists():raise SystemExit('Refusing overwrite output directory')
 out.mkdir(parents=True);d=np.load(ROOT/'data/cohort.npz',allow_pickle=False)
 for seed in SEEDS:
  m,losses=train(seed,d,out);r=evaluate(seed,m,d);r['training_losses']=losses;(out/f'seed-{seed}.json.gz').write_bytes(gzip.compress((json.dumps(r,sort_keys=True,separators=(',',':'))+'\n').encode(),mtime=0));print('seed',seed,'complete',flush=True)
 print('All first runs complete',flush=True)
