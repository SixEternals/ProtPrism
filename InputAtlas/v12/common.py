import sys,json,torch as t,time
from pathlib import Path
sys.path.insert(0,'../v8')
from base import *
t.cuda.set_per_process_memory_fraction(.14)
t.set_num_threads(2);t.set_grad_enabled(False)
def arr(x):return t.as_tensor(np.asarray(x).copy(),device='cuda',dtype=t.double)
def zt(x):return (x-x[:n].mean(0))/x[:n].std(0,unbiased=False).clamp_min(1e-11)
Y=arr(np.eye(1195)[y[:n]]-pi);p0=arr(pi);lab=y[n:];clock=time.time()
def fit(X,h=Y,reg=.1):
 x=X[:n];C=x.T@x;C.diagonal().add_(reg*n)
 return t.cholesky_solve(x.T@h,t.linalg.cholesky(C))
def scores(X,reg=.1):return (X[n:]@fit(X,reg=reg)+p0).cpu().numpy()
def pred(X,reg=.1):return scores(X,reg).argmax(1)
def compare12(tag,a,b):
 for row in compare((a==lab).astype(int),(b==lab).astype(int)):
  i=groups[row[0]][0];v=(a[i]==lab[i]).astype(int)-(b[i]==lab[i]).astype(int)
  yield [tag,sum(a[i]!=b[i]),sum(v>0),sum(v<0)]+row
def dump(stem,tr,pr):
 pd.DataFrame(tr,columns=('tag changed gain harm '+stats).split()).to_csv(stem+'.csv',index=False,float_format='%.7g')
 pd.concat([sub,pd.DataFrame(pr)],axis=1).to_csv(stem+'pred.csv.gz',index=False)
def bank(enc):
 a=np.load('../v11/within'+enc+'.npy',mmap_mode='r');l=json.load(open('../v11/within'+enc+'.json'))
 return {k:[arr(a[:,j,d]) for d in [0,1,2]] for j,k in enumerate(l) if k in ([4,6] if enc=='8M' else [24,33])}

