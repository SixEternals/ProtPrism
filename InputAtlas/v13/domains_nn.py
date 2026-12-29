from pathlib import Path
exec(Path('domains.py').read_text().split('for tag,x in a.items():')[0])
D=pd.read_csv('domains_all.csv.gz')
sel=D.wrong.values
b=D.iloc[np.flatnonzero(sel)].reset_index(drop=True).copy()
u=np.flatnonzero(sel)
assert len(b)==250
l=0
for name,f in a.items():
 q=f[E[u]]
 w=f[:n]
 def normalize(mat):return mat/np.linalg.norm(mat,axis=1)[:,None]
 sim=normalize(q)@normalize(w).T
 truth=y[:n][None,:]==b.fold.values[:,None]
 nearest=np.where(truth,sim,-np.inf).max(1)
 rank=1+(sim>nearest[:,None]).sum(1)
 best=sim.argmax(1)
 wins=np.where(truth,-np.inf,sim).max(1)
 b[name+'_sim']=nearest
 b[name+'_nr']=rank
 b[name+'_sep']=nearest-wins
 b[name+'_nn']=m.id.values[best]
 b[name+'_nlabel']=y[best]
 b[name+'_nsf']=b.sf.values
 print(name,sum(rank==1),sum(rank[b.both.values]==1),np.median(rank),np.median(rank[b.both.values]))
b=b.drop(columns=[k for k in b.columns if k.endswith('_nsf')])
h=pd.read_csv('../v12/perturbpred.csv.gz').set_index('id').loc[b.id].reset_index()
z0=p.iloc[u].reset_index(drop=True)
assert np.array_equal(z0.id,b.id)
for layer in [24,33]:
 for name in ['B','C','aa','pssm','inside16_undo','inside16_direct','all_undo','blocks16_undo','reverse_undo']:
  b['p'+str(layer)+name]=h[str(layer)+'_'+name].values
b.to_csv('domains250.csv.gz',index=False,float_format='%.8g')
k=b[b.both]
print(k[['id','D24_nr','D33_nr','D24_sep','D33_sep','M24_nr','M33_nr','p24C','p24B','p24inside16_undo']].round(3).to_string(index=False))
print(b.groupby('both').median(numeric_only=True)[['D24_sep','D33_sep','M24_sep','M33_sep']])
print('counterexample',b[b.gain33<0][['id','fold','n','ns','L','M33D24','M33D24Rank','M33D33','M33AllTrue','M33AllRival']].round(3))
