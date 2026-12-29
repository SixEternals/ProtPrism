"""TAPE historical Superfamily only, 3 CPU threads."""
import sys,json
sys.path.insert(0,'../v8')
from base import *
from scipy.linalg import cho_factor,cho_solve
A=np.load('../v11/within650M.npy',mmap_mode='r')
layers=json.load(open('../v11/within650M.json'))
assert layers[-2:]==[24,33]
ix=groups['superfamily'][0]
t=y[n:][ix];E=n+ix;g=sub.iloc[ix].reset_index(drop=True).copy()
p=pd.read_csv('../v12/crosspred.csv.gz').iloc[ix].reset_index(drop=True)
assert np.array_equal(g.id,p.id)
c=pd.read_pickle('../v7/family/detail.pkl').set_index('id').loc[g.id].reset_index()
assert np.array_equal(g.fold,c.fold) and c.nf.max()==0 and c.ns.min()>0
for k in 'sf fam L n ns near nn lenratio'.split():g[k]=c[k]
features={};a={};scores={};lab=np.arange(len(t));Y=np.eye(1195)[y[:n]]-pi
for L0 in [24,33]:
 u,v,w=[A[:,layers.index(L0),i].astype('d') for i in range(3)]
 for tag,k in [('M',u),('D',v-w)]:
  f=tag+str(L0)
  a[f]=z(k);features[f+'Len']=np.linalg.norm(k[E],axis=1)
  if tag=='D':features[f+'Frac']=np.linalg.norm(k[E],axis=1)/np.linalg.norm(v[E],axis=1)
for tag,x in a.items():
 h=x[:n];K=cho_factor(h.T@h+n*.1*np.eye(h.shape[1]))
 W=cho_solve(K,h.T@Y)
 scores[tag]=x[E]@W+pi
 print(tag,np.count_nonzero(scores[tag].argmax(1)==t),flush=True)
 if tag.startswith('D'):continue
 assert np.array_equal(scores[tag].argmax(1),p['650M_'+tag[1:]+'_0.1_M'])
 for d in ['D24','D33']:
  X=a[d];u=cho_solve(K,h.T@X[:n]);r=X[:n]-h@u
  V=solve(X[:n].T@r+.1*n*np.eye(X.shape[1]),r.T@Y,assume_a='pos')
  base=x[E]@(W-u@V)+pi;direct=X[E]@V
  q=tag+d
  scores[q]=base+direct;scores[q+'_M']=base;scores[q+'_D']=direct
  assert np.array_equal(scores[q].argmax(1),p['650M_'+tag[1:]+'_0.1_'+d])
  print(q,np.count_nonzero(scores[q].argmax(1)==t),flush=True)
def add(name,s):
 z=s.copy();v=z[lab,t];r=z.argmax(1)
 features[name]=r
 features[name+'Rank']=1+(z>v[:,None]).sum(1)
 z[lab,t]=-np.inf;features[name+'Margin']=v-z.max(1)
 features[name+'Truth']=v;features[name+'Runner']=z.argmax(1)
for tag,x in scores.items():
 if '_' not in tag:add(tag,x)
for x in ['M24','M33']:
 q=x+'D24';r=x+'D33';s=scores[q];w=scores[r]
 rival=features[r+'Runner']
 def unit(s):
  u=s-s.mean(1,keepdims=True)
  return u/np.linalg.norm(u,axis=1,keepdims=True)
 d0=unit(s)-unit(w)
 features[x+'UnitTrue']=d0[lab,t];features[x+'UnitRival']=d0[lab,rival]
 for tag,m0 in [('All',s-w),('Mean',scores[q+'_M']-scores[r+'_M']),('Direct',scores[q+'_D']-scores[r+'_D'])]:
  features[x+tag+'True']=m0[lab,t];features[x+tag+'Rival']=m0[lab,rival]
 for k,v in [('TruthOnly',t),('RivalOnly',rival)]:
  y0=w.copy();y0[lab,v]=s[lab,v];features[x+k]=y0.argmax(1)
 add(x+'HybridD24',scores[r+'_M']+scores[q+'_D']);add(x+'HybridM24',scores[q+'_M']+scores[r+'_D'])
 for pre in [r,q]:
  add(pre+'NoPrior',scores[pre]-pi)
 for lam in ['0.01','1.0']:
  for d in ['D24','D33']:
   features[x+d+'_'+lam]=p['650M_'+x[1:]+'_'+lam+'_'+d].values
for x in ['D24','D33']:
 add(x+'NoPrior',scores[x]-pi)
g=pd.concat([g,pd.DataFrame(features)],axis=1)
g['wrong']=(g.M24!=t)&(g.M33!=t)
g['gain24']=(g.M24D24==t).astype(int)-(g.M24D33==t).astype(int)
g['gain33']=(g.M33D24==t).astype(int)-(g.M33D33==t).astype(int)
g['both']=g.wrong&(g.gain24==1)&(g.gain33==1)
assert g.wrong.sum()==250 and g.both.sum()==10
g.to_csv('domains_all.csv.gz',index=False,float_format='%.10g')
print(g[g.both][['id','fold','L','n','ns','near','D24','D33','M24D33Rank','M33D33Rank','M24AllTrue','M24AllRival','M33AllTrue','M33AllRival']].round(4).to_string(index=False))
