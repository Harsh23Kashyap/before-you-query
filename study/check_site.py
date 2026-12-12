from pathlib import Path
import json,gzip,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[1];d=np.load(ROOT/'data/cohort.npz',allow_pickle=False);index=json.loads((ROOT/'website/data/index.json').read_text());assert index['test_ids']==sorted(d['test'].tolist());cases={}
for i in index['test_ids']:
 manifest=index['manifest'][str(i)];p=ROOT/'website'/manifest['path'];assert hashlib.sha256(p.read_bytes()).hexdigest()==manifest['sha256'];c=json.loads(p.read_text());assert c['id']==i and c['label']==int(d['y'][i]);assert c['pooled']==d['pooled'][i].tolist() and c['normalized']==d['x'][i].tolist();cases[i]=c
states=eps=0
for seed in [11,23,37,51,71]:
 r=json.loads(gzip.decompress((ROOT/f'results/first/seed-{seed}.json.gz').read_bytes()));source_states=r['states'];seen=set()
 for i,c in cases.items():
  m=c['models'][str(seed)]
  for key,s in m['states'].items():
   old=source_states[f'{i}:{key}'];assert s=={'p':old['probabilities'],'q':old['q_scores'],'prediction':old['prediction']};seen.add(f'{i}:{key}');states+=1
 assert seen==set(source_states)
 for e in r['episodes']:
  assert cases[e['test_id']]['models'][str(seed)]['episodes'][e['scenario']][str(e['budget'])][e['arm']]==e;eps+=1
summary=json.loads((ROOT/'results/summary.json').read_text());assert index['metrics']==summary['metrics'] and index['paired']==summary['paired']
for name,example in index['examples'].items():
 c=cases[example['id']];e=c['models'][str(example['seed'])]['episodes']['heterogeneous']['8']
 assert (e['postcheck']['spent']>8 if name=='overspend' else e['reject-stop']['prediction']==c['label'] and e['affordable']['prediction']!=c['label'] if name=='regression' else e['reject-stop']['prediction']!=c['label'] and e['affordable']['prediction']==c['label'])
print('All360publiccases,',states,'states and',eps,'episodes match source;arrays,hashes,summary and examples pass.')
