from design import *
import json,pandas as pd,time
m=pd.read_csv('../v5/index.csv');root='../../IndependentReview/FoldStudy/'
start=time.time()
raw=np.empty((len(m),11,1280),np.float32);out=[];length={}
for sp,q in m.groupby('split',sort=False):
 buf=np.load(root+'cache/'+sp+'.npy',mmap_mode='r')
 for a,line in zip(q.index,open(root+'data/'+sp+'.jsonl')):
  r=json.loads(line);s=r['primary'];L=len(s);assert m.id[a]==r['id'] and m.length[a]==L
  if L not in length:length[L]=[design(L,name,j) for name in patterns for j in range(2)]
  views=length[L];ix=np.arange(L);sym=np.array(list(s))
  w=2**.5/L*np.cos((ix+.5)*np.pi/L)
  _,ab,ct=np.unique(sym,return_inverse=True,return_counts=True)
  def center(v):return v-(np.bincount(ab,weights=v)/ct)[ab]
  v=center(w);area=views[0][1]
  ords=np.array([f[0] for f in views]);U=np.array([center(w[l]) for l in ords])
  assert (abs(ords-ix).reshape(4,2,L).sum(1)==area*(L//2)).all()
  assert ((sym[ords]!=sym).reshape(4,2,L).sum(1)==(sym[ords[:2]]!=sym).sum(0)).all()
  avg=U.reshape(4,2,L).mean(1)
  W=np.vstack([U,v,v*~area,v*area])
  H=buf[m.start[a]:m.start[a]+L].astype(float)
  Z=W@H;P=Z[:8].reshape(4,2,-1).mean(1)
  gap=np.max(abs(avg-avg[0]));err=np.max(abs(P-P[0]))
  assert gap<1e-14 and err<1e-11
  raw[a]=Z
  out.append([r['id'],sp,L,views[0][2],gap,err,*np.sum(np.diff(ords,axis=1)!=1,axis=1)])
 print(sp,round(time.time()-start,2),flush=True)
pd.DataFrame(out,columns=['id','split','length','k','weight_error','read_error']+[n+str(j) for n in patterns for j in range(2)]).to_csv('check.csv.gz',index=False)
np.save('post.npy',raw)
print('err',np.max(np.array([v[4:6] for v in out]),0))

