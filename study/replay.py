from pathlib import Path
import json,gzip
import numpy as np,torch
from runner import model,evaluate,SEEDS,ROOT
if __name__=='__main__':
 d=np.load(ROOT/'data/cohort.npz',allow_pickle=False);counts=[]
 for seed in SEEDS:
  m=model();w=np.load(ROOT/f'results/first/model-{seed}.npz',allow_pickle=False);m.load_state_dict({k:torch.from_numpy(w[k]) for k in w.files});actual=evaluate(seed,m,d);expected=json.loads(gzip.decompress((ROOT/f'results/first/seed-{seed}.json.gz').read_bytes()));expected.pop('training_losses');assert actual==expected,seed;counts.append({'seed':seed,'states':len(actual['states']),'episodes':len(actual['episodes'])});print('Fresh checkpoint replay exact seed',seed,flush=True)
 (ROOT/'results/replay-verification.json').write_text(json.dumps({'passed':True,'checks':counts,'full_retraining_not_claimed':True},indent=2)+'\n')
