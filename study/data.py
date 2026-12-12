from pathlib import Path
import numpy as np,json,hashlib
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
ROOT=Path(__file__).resolve().parents[1]
if __name__=='__main__':
 if (ROOT/'data/cohort.npz').exists():raise SystemExit('Refusing overwrite')
 ds=load_digits();raw=ds.data.astype(np.float64);y=ds.target;ids=np.arange(len(y));trval,te=train_test_split(ids,test_size=.2,stratify=y,random_state=20261212);tr,va=train_test_split(trval,test_size=.25,stratify=y[trval],random_state=20261212)
 pooled=raw.reshape(-1,4,2,4,2).mean(axis=(2,4)).reshape(-1,16);mean=pooled[tr].mean(0);std=pooled[tr].std(0);std[std==0]=1;x=(pooled-mean)/std
 (ROOT/'data').mkdir(exist_ok=True);np.savez_compressed(ROOT/'data/cohort.npz',raw=raw,y=y,x=x,pooled=pooled,mean=mean,std=std,train=tr,validation=va,test=te)
 info={'dataset':'sklearn1.5.2 load_digits; UCI Optical Recognition of Handwritten Digits','doi':'10.24432/C50P49','license':'CC BY4.0','attribution':'E.Alpaydin and C.Kaynak1998','source_url':'https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits','train':len(tr),'validation':len(va),'test':len(te),'raw_sha256':hashlib.sha256(raw.tobytes()+y.tobytes()).hexdigest(),'split_sha256':hashlib.sha256(tr.tobytes()+va.tobytes()+te.tobytes()).hexdigest(),'cohort_sha256':hashlib.sha256((ROOT/'data/cohort.npz').read_bytes()).hexdigest()};(ROOT/'data/manifest.json').write_text(json.dumps(info,indent=2)+'\n');print(info)
