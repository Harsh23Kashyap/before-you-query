from pathlib import Path
import gzip,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1];d=np.load(ROOT/'data/cohort.npz',allow_pickle=False);y=d['y'];test=d['test'];runs=[json.loads(gzip.decompress(p.read_bytes())) for p in sorted((ROOT/'results/first').glob('seed-*.json.gz'))];rows=[];paired=[]
for scenario in ['heterogeneous','uniform']:
 for b in [4,8,12,16,20]:
  tables={}
  for arm in ['postcheck','reject-stop','affordable','cheapest']:
   eps=[e for r in runs for e in r['episodes'] if e['scenario']==scenario and e['budget']==b and e['arm']==arm];correct=[e['prediction']==y[e['test_id']] for e in eps]
   rows.append({'scenario':scenario,'budget':b,'arm':arm,'n':len(eps),'correct':int(sum(correct)),'accuracy':float(np.mean(correct)),'budget_violations':sum(e['spent']>b for e in eps),'mean_cost':float(np.mean([e['spent'] for e in eps])),'mean_features':float(np.mean([len(e['actions']) for e in eps])),'max_overshoot':max(max(0,e['spent']-b) for e in eps),'per_seed_accuracy':[float(np.mean([e['prediction']==y[e['test_id']] for e in r['episodes'] if e['scenario']==scenario and e['budget']==b and e['arm']==arm])) for r in runs]});tables[arm]={ (r['seed'],e['test_id']):e for r in runs for e in r['episodes'] if e['scenario']==scenario and e['budget']==b and e['arm']==arm}
  for ref in ['reject-stop','cheapest','postcheck']:
   a=tables['affordable'];z=tables[ref];fix=loss=0;cluster=[]
   for i in test:
    diffs=[]
    for r in runs:
     key=(r['seed'],int(i));ac=a[key]['prediction']==y[i];bc=z[key]['prediction']==y[i];fix+=ac and not bc;loss+=bc and not ac;diffs.append(int(ac)-int(bc))
    cluster.append(np.mean(diffs))
   item={'scenario':scenario,'budget':b,'candidate':'affordable','control':ref,'fixes':int(fix),'losses':int(loss),'accuracy_delta_pp':float(np.mean(cluster)*100),'postcheck_cost_valid_comparison':all(e['spent']<=b for e in z.values())}
   if scenario=='heterogeneous' and b==8 and ref=='reject-stop':
    rng=np.random.default_rng(20261213);values=np.array(cluster);draws=values[rng.integers(0,len(values),(2000,len(values)))].mean(1)*100;item['paired_test_sample_cluster_bootstrap_95pct_pp']=np.quantile(draws,[.025,.975]).tolist()
   paired.append(item)
(ROOT/'results/summary.json').write_text(json.dumps({'metrics':rows,'paired':paired,'uncertainty':'Primary test-sample cluster bootstrap; fixed five training seeds and random split, not writer/seed population uncertainty'},indent=2)+'\n');print('Saved analysis',len(rows),'metrics',len(paired),'paired contrasts')
