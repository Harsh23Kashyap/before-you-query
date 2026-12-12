"""Independent saved-state and trajectory verifier; no runner/policy imports."""
from pathlib import Path
import gzip,json,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
for seal in ['RUN_FREEZE.json','FIRST_RESULTS.json']:
 for name,h in json.loads((ROOT/seal).read_text()).items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h,(seal,name)
d=np.load(ROOT/'data/cohort.npz',allow_pickle=False);tr,va,te=[d[k] for k in ['train','validation','test']];assert len(tr)==1077 and len(va)==len(te)==360;assert not(set(tr)&set(va)|set(tr)&set(te)|set(va)&set(te));assert set(tr)|set(va)|set(te)==set(range(1797))
pooled=d['raw'].reshape(-1,4,2,4,2).mean(axis=(2,4)).reshape(-1,16);np.testing.assert_array_equal(pooled,d['pooled']);mu=pooled[tr].mean(0);std=pooled[tr].std(0);std[std==0]=1;np.testing.assert_array_equal(mu,d['mean']);np.testing.assert_array_equal(std,d['std']);np.testing.assert_array_equal((pooled-mu)/std,d['x'])
paths=sorted((ROOT/'results/first').glob('seed-*.json.gz'));assert len(paths)==5;episodes=states=0
for path in paths:
 r=json.loads(gzip.decompress(path.read_bytes()));assert r['seed'] in [11,23,37,51,71];assert len(r['episodes'])==14400;seen=set();lookup={}
 for key,s in r['states'].items():
  i,mask=map(int,key.split(':'));assert i in te and s['id']==i and s['mask']==mask and 0<=mask<65536
  p=np.array(s['probabilities']);q=np.array(s['q_scores']);assert p.shape==(10,) and q.shape==(16,) and np.isfinite(p).all() and np.isfinite(q).all();assert (p>=0).all() and abs(p.sum()-1)<1e-6 and s['prediction']==int(p.argmax());states+=1
 for ep in r['episodes']:
  i=ep['test_id'];scenario=ep['scenario'];budget=ep['budget'];arm=ep['arm'];key=(i,scenario,budget,arm);assert key not in seen;seen.add(key);assert i in te and scenario in ['heterogeneous','uniform'] and budget in [4,8,12,16,20] and arm in ['postcheck','reject-stop','affordable','cheapest']
  costs=[1+j%4 for j in range(16)] if scenario=='heterogeneous' else [1]*16;spent=mask=0;actions=[];masks=[]
  for _ in range(17):
   state=r['states'][f'{i}:{mask}'];unknown=[j for j in range(16) if mask&(1<<j)==0]
   if spent>=budget or not unknown:break
   candidates=[j for j in unknown if costs[j]<=budget-spent] if arm in ['affordable','cheapest'] else unknown
   if not candidates:break
   if arm=='cheapest':a=sorted(candidates,key=lambda j:(costs[j],j))[0]
   else:a=sorted(candidates,key=lambda j:(-state['q_scores'][j]/costs[j],j))[0]
   if arm=='reject-stop' and costs[a]>budget-spent:break
   masks.append(mask);actions.append(a);spent+=costs[a];mask+=1<<a
  else:raise AssertionError('Too many acquisitions')
  assert actions==ep['actions'] and masks==ep['before_masks'] and spent==ep['spent'] and mask==ep['final_mask'];s=r['states'][f'{i}:{mask}'];assert s['prediction']==ep['prediction'] and max(s['probabilities'])==ep['confidence']
  assert len(actions)==len(set(actions));assert arm=='postcheck' or spent<=budget;assert spent<=budget+(3 if scenario=='heterogeneous' else 0);lookup[key]=ep;episodes+=1
 for i in te:
  for b in [4,8,12,16,20]:
   base=lookup[i,'uniform',b,'postcheck']
   for arm in ['reject-stop','affordable']:
    ep=lookup[i,'uniform',b,arm]
    for field in ['actions','before_masks','final_mask','spent','prediction','confidence']:assert ep[field]==base[field],(r['seed'],i,b,arm,field)
 print('independent checks seed',r['seed'],'pass',flush=True)
(ROOT/'results/verification.json').write_text(json.dumps({'passed':True,'episodes':episodes,'saved_states':states,'train':len(tr),'validation':len(va),'test':len(te),'uniform_control':'all three learned-policy trajectories/predictions/costs exactly equal at every registered integer budget','scope':'All saved states and trajectories; model forward replay is separate; no original benchmark reproduction'},indent=2)+'\n')
