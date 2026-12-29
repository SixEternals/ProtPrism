import sys
sys.path.insert(0,'../v12')
from common import *
e=bank('650M');q=pd.read_csv('scorespred.csv.gz');pr={};tr=[];tests=[]
def contrast(name,a,b):
 for row in compare(a,b):tests.append([name]+row)
def acc(q):return (q==lab).astype(int)
def difference(nm,h):
 return acc(pr[nm+'_four_'+h])-acc(pr[nm+'_alt_'+h])
for l in [24,33]:
 r=e[l][1]-e[l][2] if l==24 else arr(np.load('post.npy',mmap_mode='r')[:,8])
 d={'raw':r}
 for pat in ['four','alt']:
  d[pat]=sum(arr(np.load(pat+str(j)+'.npy',mmap_mode='r')[:,int(l==33),0]) for j in (0,1))*.5
 mu={k:v[:n].mean(0) for k,v in d.items()}
 sd={k:v[:n].std(0,unbiased=False) for k,v in d.items()}
 for ml in [24,33]:
  a=zt(e[ml][0]);pre=f'M{ml}D{l}'
  for train in d:
   for scale in (['raw','own'] if train!='raw' else ['raw']):
    s=sd[train if scale=='own' else 'raw']
    z=t.cat([a,(d[train]-mu[train])/s],1);par=fit(z)
    for test in d:
     hh=t.cat([a[n:],(d[test][n:]-mu[train])/s],1)
     idx=pre+'_'+test+'_'+train+scale
     pr[idx]=(hh@par+p0).argmax(1).cpu().numpy()
    tr.extend(compare12(pre+'_'+train+scale,pr[pre+'_four_'+train+scale],pr[pre+'_alt_'+train+scale]))
  for scale in ['raw','own']:
   h1=pre+'_four_four'+scale;h2=pre+'_alt_alt'+scale
   tr.extend(compare12(pre+'_matched'+scale,pr[h1],pr[h2]))
   a1=acc(pr[h1]);b1=acc(pr[h2]);x=acc(pr[pre+'_four_alt'+scale]);y1=acc(pr[pre+'_alt_four'+scale])
   contrast(pre+'_'+scale+'_view',(a1+x)*.5,(b1+y1)*.5)
   contrast(pre+'_'+scale+'_train',(a1+y1)*.5,(b1+x)*.5)
   contrast(pre+'_'+scale+'_match',a1+b1,x+y1)
   contrast(pre+'_'+scale+'_vsheld',a1-b1,difference(pre,'rawraw'))
   if ml==l and scale=='own':
    for z1,z2 in [('four','four'),('alt','alt')]:
     assert np.array_equal(pr[pre+'_'+z1+'_'+z2+scale],q[str(l)+'_'+z1+'_avg_undo'])
  contrast(pre+'_scale',acc(pr[pre+'_four_fourown'])-acc(pr[pre+'_alt_altown']),acc(pr[pre+'_four_fourraw'])-acc(pr[pre+'_alt_altraw']))
  print(pre,time.time()-clock,flush=True)
for l in [24,33]:
 for side in ['M','D']:
  u,v=([f'M{l}D{j}' for j in [33,24]] if side=='M' else [f'M{j}D{l}' for j in [33,24]])
  def gap(k):return acc(pr[k+'_four_fourown'])-acc(pr[k+'_alt_altown'])
  contrast(u+'minus'+v,gap(u),gap(v))
contrast('same33minus24',gap('M33D33'),gap('M24D24'))
dump('swap',tr,pr)
pd.DataFrame(tests,columns=('name '+stats).split()).to_csv('interact.csv',index=False)

