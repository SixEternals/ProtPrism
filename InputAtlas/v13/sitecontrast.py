import os,json,time,torch as t,pandas as pd,numpy as np
from transformers import EsmModel,AutoTokenizer
t.cuda.set_per_process_memory_fraction(.17)
t.set_num_threads(2); t.set_grad_enabled(False)
m=pd.read_csv('../v5/index.csv');root='../../IndependentReview/FoldStudy/'
start=time.time()
enc='650M';path=root+'weights';lay=[24,33]
model=EsmModel.from_pretrained(path,local_files_only=True,add_pooling_layer=False,dtype=t.bfloat16).eval().cuda()
tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
from design import *
from pathlib import Path
sp='test_superfamily_holdout';sub=m[m.split==sp]
data=[json.loads(line) for line in open(root+'data/'+sp+'.jsonl')]
assert list(sub.id)==[r['id'] for r in data]
N=int(sub.length.sum());bank={};mem={}
for mode in ['raw','four0','four1','alt0','alt1']:
 X=np.empty((N,2,1280),np.float16);chunks=[]
 for a,r in zip(sub.index,data):
  s=r['primary'];L=len(s);order=design(L,mode[:-1],int(mode[-1]))[0] if mode!='raw' else np.arange(L)
  mem[mode,a]=np.argsort(order)
  s=''.join(np.array(list(s))[order])
  for j in range(0,len(s),1022):chunks.append((a,j,s[j:j+1022]))
 chunks.sort(key=lambda z:len(z[2]))
 i=0
 while i<len(chunks):
  n=min(96,len(chunks)-i)
  while n*(len(chunks[i+n-1][2])+2)>8192 and n>1:n=max(1,n*3//4)
  block=chunks[i:i+n];i+=n
  seq=[z[2] for z in block];e=tok(seq,return_tensors='pt',padding=True);L=e.attention_mask.sum(1)-2
  assert L.tolist()==list(map(len,seq)) and not (e.input_ids==tok.unk_token_id).any()
  out=model(**{k:v.cuda() for k,v in e.items()},output_hidden_states=True)
  x=t.stack([out.hidden_states[k] for k in lay],1)[:,:,1:-1];del out
  Z=x.transpose(1,2).half().cpu().numpy()
  for ix,(a,j,s) in enumerate(block):
   loc=m.start[a]+j;X[loc:loc+len(s)]=Z[ix,:len(s)]
  del x
 bank[mode]=X
 print(mode,round(time.time()-start,1),flush=True)
del model
out=[]
for a in sub.index:
 L=m.length[a];i=np.arange(L);pos=m.start[a]+i;o,area,k,left,sep=design(L,'four',0);base=bank['raw'][pos].astype('f')
 # Identify maximal symmetric radius around the original index for which offsets remain equal. Boundary indicators included.
 def radius(pm):
  cut=np.where(np.diff(pm)!=1)[0];r=np.full(L,L)
  for c in cut:r=np.minimum(r,np.maximum(i-c-1,c-i))
  return r
 den=((base-base.mean(0))**2).sum(2).mean(0)
 for kind in ['stay','move','outer']:
  select=~area if kind=='outer' else area
  q={}
  for tag in ['four','alt']:
   maps=[mem[tag+str(k0),a] for k0 in [0,1]]
   if kind!='outer':
    pm=np.where((maps[0]!=i)==(kind=='move'),maps[0],maps[1])
    # radius must come from the whole permutation used for that row.
    choice=(maps[0]!=i)==(kind=='move')
    R=np.where(choice,radius(maps[0]),radius(maps[1]))
    mat=np.where(choice[:,None,None],bank[tag+'0'][pos[0]+maps[0]],bank[tag+'1'][pos[0]+maps[1]]).astype('f')
    q[tag]=[pm,R,mat]
   else:
    for k0 in [0,1]:q[tag+str(k0)]=[i,radius(maps[k0]),bank[tag+str(k0)][pos[0]+maps[k0]].astype('f')]
  for suff in (['0','1'] if kind=='outer' else ['']):
   (p,r,h),(p1,r1,h1)=q['four'+suff],q['alt'+suff]
   assert np.array_equal(p[select],p1[select])
   delta=((h-h1)**2).sum(2)/den;d0=((h-base)**2).sum(2)/den;d1=((h1-base)**2).sum(2)/den
   for j in [0,1]:
    for cat,mask in [('all',select),('edge',select&(r1==0)),('inner',select&(r1>=3)),('far',select&(r1>=8))]:
     if not mask.any():continue
     out.append([m.id[a],m.fold[a],L,lay[j],kind,suff,cat,mask.sum(),delta[mask,j].mean(),d0[mask,j].mean(),d1[mask,j].mean()])
d=pd.DataFrame(out,columns='id fold length layer status arm zone count relative four alt'.split())
d.to_csv('sites.csv.gz',index=False)
b=d.groupby(['id','layer','status','zone'])[['relative','four','alt']].mean().reset_index()
b['gap']=b.alt-b.four
z=b.groupby(['layer','status','zone'])
g=z[['relative','four','alt','gap']].mean();g['domains']=z.size()
g.to_csv('site_summary.csv')
print(g.round(4).to_string())

