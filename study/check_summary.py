from pathlib import Path
import json,gzip
import numpy as np
ROOT=Path(__file__).resolve().parents[1];d=np.load(ROOT/'data/cohort.npz',allow_pickle=False);y=d['y'];runs={}
for p in sorted((ROOT/'results/first').glob('seed-*.json.gz')):
 r=json.loads(gzip.decompress(p.read_bytes()));runs[r['seed']]=r['episodes']
s=json.loads((ROOT/'results/summary.json').read_text())
for row in s['metrics']:
 grouped=[[e for e in eps if (e['scenario'],e['budget'],e['arm'])==(row['scenario'],row['budget'],row['arm'])] for eps in runs.values()];all_e=[e for g in grouped for e in g];n=len(all_e);correct=sum(e['prediction']==y[e['test_id']] for e in all_e)
 assert n==row['n']==1800 and correct==row['correct'] and correct/n==row['accuracy'];assert sum(e['spent']>row['budget'] for e in all_e)==row['budget_violations'];assert sum(e['spent'] for e in all_e)/n==row['mean_cost'];assert sum(len(e['actions']) for e in all_e)/n==row['mean_features'];assert row['per_seed_accuracy']==[sum(e['prediction']==y[e['test_id']] for e in g)/len(g) for g in grouped]
for row in s['paired']:
 a={};b={}
 for seed,eps in runs.items():
  for e in eps:
   if(e['scenario'],e['budget'])==(row['scenario'],row['budget']):
    if e['arm']=='affordable':a[seed,e['test_id']]=e
    if e['arm']==row['control']:b[seed,e['test_id']]=e
 fix=sum(a[k]['prediction']==y[k[1]] and b[k]['prediction']!=y[k[1]] for k in a);loss=sum(a[k]['prediction']!=y[k[1]] and b[k]['prediction']==y[k[1]] for k in a);assert fix==row['fixes'] and loss==row['losses'];assert abs((fix-loss)/1800*100-row['accuracy_delta_pp'])<1e-12;assert row['postcheck_cost_valid_comparison']==all(e['spent']<=row['budget'] for e in b.values())
 if 'paired_test_sample_cluster_bootstrap_95pct_pp' in row:
  values=np.array([sum(int(a[seed,int(i)]['prediction']==y[i])-int(b[seed,int(i)]['prediction']==y[i]) for seed in runs)/5 for i in d['test']]);rng=np.random.default_rng(20261213);draws=values[rng.integers(0,360,(2000,360))].mean(1)*100;np.testing.assert_array_equal(np.quantile(draws,[.025,.975]),row['paired_test_sample_cluster_bootstrap_95pct_pp'])
(ROOT/'results/summary-verification.json').write_text(json.dumps({'passed':True,'metric_rows':40,'paired_rows':30,'primary_cluster_interval_recomputed':True,'initial_flag_correction_retained':'results/analysis-initial.json'},indent=2)+'\n');print('All summary counts,costs,paired outcomes and primary interval independently recomputed.')
