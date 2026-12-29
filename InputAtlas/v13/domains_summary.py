import pandas as pd,numpy as np
a=pd.read_csv('domains_all.csv.gz')
d=pd.read_csv('domains250.csv.gz')
s=d[d.both]
o=d[~d.both&d.M24D33Rank.between(2,6)&d.M33D33Rank.between(2,6)]
summary=[]
for name,g in [('all',a),('wrong',d),('selected',s),('ranks',o),('others',a[~a.wrong]),('bothRight',a[(a.M24==a.fold)&(a.M33==a.fold)]),('allLow',a[a.n<=20]),('allHigh',a[a.n>20]),('wrongLow',d[d.n<=20]),('wrongHigh',d[d.n>20])]:
 for b in ['M24','M33']:
  def good(x):return (g[x].to_numpy()==g.fold.to_numpy()).astype(int)
  v=good(b+'D24');w=good(b+'D33');h=v-w
  y=np.unique(g.fold,return_inverse=True)[1];N=1+max(y)
  draws=np.random.default_rng(23445).multinomial(N,np.ones(N)/N,size=10000)
  l,r=np.quantile(100*(draws@np.bincount(y,weights=h))/(draws@np.bincount(y)),[.025,.975]) if name not in ['selected','ranks'] else (np.nan,np.nan)
  opts=['D33','D24','TruthOnly','RivalOnly','HybridD24','HybridM24','D33NoPrior','D24NoPrior','D33_0.01','D24_0.01','D33_1.0','D24_1.0']
  rows=dict(group=name,m=b,n=len(g),folds=N,median_train=g.n.median(),median_L=g.L.median(),median_near=g.near.median(),net=h.sum(),fix=(h>0).sum(),loss=(h<0).sum(),pp=100*h.mean(),lo=l,hi=r,macro=100*np.mean(np.bincount(y,weights=h)/np.bincount(y)))
  rows.update({k:good(b+k).sum() for k in opts})
  rows.update({k:good(k).sum() for k in ['M24','M33']})
  rows['soloD24']=good('D24').sum();rows['soloD33']=good('D33').sum()
  rows.update(true_up=sum(g[b+'AllTrue']>0),rival_down=sum(g[b+'AllRival']<0),direct_up=sum(g[b+'DirectTrue']>0),mean_up=sum(g[b+'MeanTrue']>0),up_rank=sum(g[b+'D24Rank']<g[b+'D33Rank']),down_rank=sum(g[b+'D24Rank']>g[b+'D33Rank']))
  if 'D24_nr' in g:
   rows['near_D24']=sum(g.D24_nr==1);rows['near_D33']=sum(g.D33_nr==1);rows['near_M24']=sum(g.M24_nr==1);rows['near_M33']=sum(g.M33_nr==1)
   rows.update({k:good('p'+b[1:]+k).sum() for k in ['C','B','aa','pssm','inside16_undo','blocks16_undo','reverse_undo']})
  summary.append(rows)
q=pd.DataFrame(summary)
q.to_csv('domains_groups.csv',index=False,float_format='%.6g')
print(q.iloc[:,:16].round(3).to_string(index=False))
d[d.both | (d.gain33<0)].to_csv('domains_cases.csv',index=False,float_format='%.6g')
print('table')
for v in s.itertuples():
 print(f'|`{v.id}`|{v.fold}|{v.L}|{v.n}/{v.ns}|{v.near:.3f}|{v.M24D33Rank}/{v.M33D33Rank}|{v.D24Rank}/{v.D33Rank}|{v.D24_nr}/{v.D33_nr}|')
