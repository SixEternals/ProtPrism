import numpy as np,pandas as pd
from scipy.linalg import solve
m=pd.read_csv('../v5/index.csv');n=sum(m.split=='train'); idx=np.r_[5:25,30:50]
C=np.load('../v6/pos.npz'); Q=C['C'][:,idx]; U=C['approx'][:,idx]; A=np.load('../v7/aa.npy')
T=np.load('../v5/features.npz')['real'];M=np.c_[T,A,U]
old=pd.read_csv('../v7/conditional_predictions.csv.gz')
shuffles=np.load('../v7/conditional.npy');E=shuffles[0];R=Q-E
y=m.fold.to_numpy();pi=np.bincount(y[:n],minlength=1195)/n
sub=m.iloc[n:][['id','split','fold']].reset_index(drop=True)
assert (old.id==sub.id).all() and (old.fold==sub.fold).all()
def sd(x):return x[:n].std(0)
def z(x):return (x-x[:n].mean(0))/sd(x)
def model(X,a=.1,pen=None):
 x=X[:n];d=x.shape[1];C=np.zeros((1195,d))
 np.add.at(C,y[:n],x)
 return solve(x.T@x+a*n*(np.eye(d) if pen is None else pen),C.T-x.sum(0)[:,None]*pi,assume_a='pos')
def out(X,a=.1,pen=None):
 return X[n:]@model(X,a,pen)+pi
groups={}
for k,g in sub.groupby('split'):
 i=g.index.to_numpy();cats,j=np.unique(g.fold,return_inverse=True)
 draw=np.random.default_rng(819).multinomial(len(cats),np.full(len(cats),1/len(cats)),size=5000)
 groups[k.replace('test_','').replace('_holdout','')]=i,j,draw,draw@np.bincount(j)
def compare(u,v):
 for s,(i,j,draw,den) in groups.items():
  diff=(u-v)[i];vals=np.bincount(j,weights=diff)
  low,hi=np.percentile(100*(draw@vals)/den,[2.5,97.5])
  yield [s,len(i),u[i].sum(),v[i].sum(),diff.sum(),100*diff.mean(),low,hi,100*np.mean(vals/np.bincount(j))]
stats='split n hits ref diff pp low high macropp'

