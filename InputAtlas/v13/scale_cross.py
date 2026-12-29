import sys
sys.path.insert(0,'../v12')
from common import *
e=bank('650M');tests=[];tr=[];pr={};rows=[]
q=pd.read_csv('scorespred.csv.gz')
for l in [24,33]:
 a,c,b=e[l];r=c-b if l==24 else arr(np.load('post.npy',mmap_mode='r')[:,8])
 s0=r[:n].std(0,unbiased=False);rawnorm=float(s0.norm())
 for pat in ['four','alt']:
  z=sum(arr(np.load(pat+str(j)+'.npy',mmap_mode='r')[:,int(l==33),0]) for j in (0,1))*.5
  s=z[:n].std(0,unbiased=False);ratio=float(s.norm()/rawnorm)
  rows.append([l,pat,ratio,ratio**2,*np.percentile((s/s0).cpu().numpy(),[10,50,90])])
  for nm,sd in [('raw',s0),('global',s0*ratio),('column',s),('useFour',s0*rows[-1 if pat=='four' else -2][2]),('useAlt',s0*float(((sum(arr(np.load('alt'+str(j)+'.npy',mmap_mode='r')[:n,int(l==33),0]) for j in (0,1))*.5).std(0,unbiased=False).norm())/rawnorm))]:
   k=f'{l}_{nm}_{pat}'
   y0=pr[k]=pred(t.cat([zt(a),(z-z[:n].mean(0))/sd],1))
   if nm=='column':assert np.array_equal(y0,q[f'{l}_{pat}_avg_undo'])
 def gap(nm):return (pr[f'{l}_{nm}_four']==lab).astype(int)-(pr[f'{l}_{nm}_alt']==lab).astype(int)
 for nm in ['raw','global','column','useFour','useAlt']:tr.extend(compare12(f'{l}_{nm}',pr[f'{l}_{nm}_four'],pr[f'{l}_{nm}_alt']))
 for p,h in [('global','raw'),('column','global')]:
  for row in compare(gap(p),gap(h)):tests.append([f'{l}_{p}-{h}']+row)
pd.DataFrame(rows,columns='layer pat ratio energy p10 p50 p90'.split()).to_csv('energy.csv',index=False)
pd.DataFrame(tests,columns=('name '+stats).split()).to_csv('scale_did.csv',index=False)
dump('scale',tr,pr)
