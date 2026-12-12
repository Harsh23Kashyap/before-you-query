from pathlib import Path
import json,gzip,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
d=np.load(ROOT/'data/cohort.npz',allow_pickle=False);summary=json.loads((ROOT/'results/summary.json').read_text());cases={int(i):{'id':int(i),'label':int(d['y'][i]),'pooled':d['pooled'][i].tolist(),'normalized':d['x'][i].tolist(),'models':{}} for i in d['test']}
for seed in [11,23,37,51,71]:
 r=json.loads(gzip.decompress((ROOT/f'results/first/seed-{seed}.json.gz').read_bytes()))
 for i,c in cases.items():c['models'][str(seed)]={'states':{},'episodes':{}}
 for s in r['states'].values():cases[s['id']]['models'][str(seed)]['states'][str(s['mask'])]={'p':s['probabilities'],'q':s['q_scores'],'prediction':s['prediction']}
 for e in r['episodes']:cases[e['test_id']]['models'][str(seed)]['episodes'].setdefault(e['scenario'],{}).setdefault(str(e['budget']),{})[e['arm']]=e
manifest={}
for i,c in sorted(cases.items()):
 p=ROOT/f'website/data/cases/{i}.json';p.write_text(json.dumps(c,separators=(',',':'))+'\n');manifest[str(i)]={'path':f'data/cases/{i}.json','sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
examples={}
for i,c in sorted(cases.items()):
 for seed in [11,23,37,51,71]:
  e=c['models'][str(seed)]['episodes']['heterogeneous']['8'];a=e['affordable'];z=e['reject-stop'];post=e['postcheck']
  for name,condition in [('overspend',post['spent']>8),('regression',z['prediction']==c['label'] and a['prediction']!=c['label']),('fix',z['prediction']!=c['label'] and a['prediction']==c['label'])]:
   if condition and name not in examples:examples[name]={'id':i,'seed':seed}
index={'test_ids':sorted(cases),'manifest':manifest,'metrics':summary['metrics'],'paired':summary['paired'],'examples':examples,'example_selection':'First original sample index, then training seed, satisfying the named outcome for heterogeneousB8; illustrative post-hoc examples, not new tests','attribution':'Alpaydin and Kaynak1998, UCI digits, DOI10.24432/C50P49,CC BY4.0; authored pooling/split/costs','schema':'before-you-query-index-v1'}
(ROOT/'website/data/index.json').write_text(json.dumps(index,separators=(',',':'))+'\n');print(len(cases),'case files;examples',examples)
