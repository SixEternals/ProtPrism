import sys
sys.path.insert(0,'../v12')
from common import *
e=bank('650M');pr={};tr=[];out=[];old=pd.read_csv('../v12/core.csv')
g=groups['superfamily'][0]
for mode in ['shift','rot21','rot50','blocks16','blockmid','reverse','inside16']:
 d=Path('.') if mode.startswith('rot') else Path('../v12'); rng=np.random.default_rng(1133)
 f=np.load(d/(mode+'.npy'),mmap_mode='r')
 diag=pd.read_csv(d/(mode+'_diag.csv.gz'));assert diag.id.equals(m.id)
 keep=[]
 for L in m.length:
  idx=np.arange(L);c=[idx[j:j+16] for j in range(0,L,16)]
  if mode=='inside16':order=np.concatenate([rng.permutation(x) for x in c])
  if mode=='blocks16':order=np.concatenate([c[j] for j in rng.permutation(len(c))])
  if mode=='blockmid':
   u=min(8,L//4);c=[idx[j:min(j+16,L-u)] for j in range(u,L-u,16)]
   order=np.concatenate([idx[:u]]+[c[j] for j in rng.permutation(len(c))]+[idx[L-u:]])
  if mode=='reverse':order=idx[::-1]
  if mode in ['shift','rot21','rot50']:order=np.roll(idx,-dict(shift=max(1,L//8),rot21=max(1,round(.21*L)),rot50=L//2)[mode])
  if m.split.iloc[len(keep)]!='test_superfamily_holdout':keep.append([0]*7);continue
  pos=np.argsort(order);c=np.unique(pos-idx,return_counts=True)[1];a=np.unique((pos-idx)%L,return_counts=True)[1]
  keep.append([np.mean(abs(pos-idx))/L,*[np.mean(pos[h:]-pos[:-h]==h) if h<L else np.nan for h in [1,8,16,32]],(c@(c-1))/(L*(L-1)),(a@(a-1))/(L*(L-1))])
 stat=np.nanmean(np.array(keep)[g+n],0)
 assert np.allclose(stat[:2],[diag.displacement.iloc[g+n].mean(),diag.directed.iloc[g+n].mean()])
 for i,l in enumerate([24,33]):
  b=zt(e[l][0]);ref=pred(b);o=old[f'M{l}D{l}'].to_numpy()
  for j,tag in enumerate(['undo','direct']):
   r=pred(t.cat([b,zt(arr(f[:,i,j]))],1));key=f'{l}_{mode}_{tag}';pr[key]=r
   if l==33 and tag=='undo' and mode+'_undo' in old:assert np.array_equal(r,old[mode+'_undo'])
   tr.extend(compare12(key,r,ref))
   out.append([key,*stat,sum(r[g]==lab[g]),sum((r[g]==lab[g])&(o[g]==lab[g])&(ref[g]!=lab[g]))])
for l in [24,33]:
 for a,b in [('rot50','blocks16'),('rot21','blocks16'),('rot50','shift')]:
  tr.extend(compare12(f'{l}_{a}-{b}',pr[f'{l}_{a}_undo'],pr[f'{l}_{b}_undo']))
dump('rot_metrics',tr,pr)
pd.DataFrame(out,columns='key shift gap1 gap8 gap16 gap32 allSigned circular hits kept'.split()).to_csv('rot_sf.csv',index=False,float_format='%.6g')
