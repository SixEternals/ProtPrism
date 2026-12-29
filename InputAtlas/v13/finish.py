import sys
sys.path.insert(0,'../v12')
from common import *
from design import patterns
from itertools import product
q=pd.read_csv('scorespred.csv.gz');assert sub.id.equals(q.id)
v=pd.read_csv('../v12/core.csv');assert v.id.equals(q.id)
g=sub.split=='test_superfamily_holdout';orig=(v.D==lab)&(v.M!=lab)&g
assert (orig.sum(),sum(orig&(v.inside16_weights==lab)),sum(orig&(v.inside16_undo==lab)))==(103,100,6)
bd=(v.M!=lab)&(v.M24!=lab)&g
ten=bd.copy()
for h in [24,33]:
 a=v[f'M{h}D24']==lab;b=v[f'M{h}D33']==lab
 assert int(sum(bd&a)-sum(bd&b))==20
 ten=ten&a&~b
assert sum(bd)==250 and sum(ten)==10 and sub.fold[ten].nunique()==10
assert set(q.id[ten])==set(pd.read_csv('domains_cases.csv').query('both').id)
freq=np.bincount(y[:n],minlength=1195)[lab]
L=m.length.to_numpy()[n:]
check=pd.read_csv('check.csv.gz')
agg=[]
for mask in patterns:
 if mask+'1_diag.csv.gz' not in [x.name for x in Path('.').glob('*diag.csv.gz')]:continue
 p,r=[pd.read_csv(mask+str(z)+'_diag.csv.gz') for z in [0,1]]
 assert m.id.equals(p.id) and m.id.equals(r.id)
 if mask=='four':ref=p.changed+r.changed
 assert np.all(p.changed+r.changed==ref)
 assert np.array_equal(q['33_four_avg_post'],q['33_'+mask+'_avg_post'])
 for k,ind in [('all',np.arange(len(m))),*[(k,n+w[0]) for k,w in groups.items()]]:
  a=p.iloc[ind];b=r.iloc[ind];h=check.iloc[ind]
  agg.append([mask,k,len(a),a.k.min(),a.k.max(),a.moved.mean(),a['shift'].mean(),(a.changed+b.changed).mean()/2,a.cuts.mean(),b.cuts.mean(),h.weight_error.max(),h.read_error.max()])
pd.DataFrame(agg,columns='pattern split n minK maxK moved meanShift changed cuts0 cuts1 weightErr rowErr'.split()).to_csv('balance.csv',index=False)
res=[];cols=[]
for L0,pa in product([24,33],['four','alt','two','uneven']):
 for tag in ['avg_undo','avg_direct','avg_post','held_undo','held_direct','arm0_undo','arm1_undo','avg_outside','avg_stationary','avg_moved']:
  col=f'{L0}_{pa}_{tag}'
  if col not in q:continue
  if tag in ['avg_undo','avg_direct','avg_post','held_undo','held_direct']:cols.append(col)
  for name,i in [('sf',g),('rare',g&(freq<=20)),('other',g&(freq>20)),('short',g&(L<=134)),('long',g&(L>134)),('singleChunk',g&(L<=1022)),('dual',bd)]:
   o=q[f'{L0}_raw']==lab;w=q[col]==lab;b=q[f'{L0}_mean']==lab
   res.append([col,name,i.sum(),sum(i&b),sum(i&w),sum(i&w&~b),sum(i&b&~w),sum(i&w&~b&o),sum(i&~b&o),sum(i&orig&w),sum(i&(q[col]!=q[f'{L0}_raw']))])
pd.DataFrame(res,columns='model group n base hits fix harm kept rawFix kept103 changes'.split()).to_csv('flow.csv',index=False)
core=pd.concat([v[['id','split','fold','M','M24','D','M24D24','M24D33','M33D24','M33D33','inside16_weights','inside16_undo']],q[cols]],axis=1)
core['L']=L;core['ntrain']=freq
core.to_csv('core.csv',index=False)
d=q.loc[g]
for l in [24,33]:
 for pat in patterns:
  if f'{l}_{pat}_avg_undo' not in d:continue
  prefix=f'{l}_{pat}_'
  print(l,pat,[int(sum(d[prefix+tag]==d.fold)) for tag in ['avg_undo','avg_direct','held_undo','avg_outside','avg_stationary','avg_moved']])

