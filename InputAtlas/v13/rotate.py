import os,json,time,torch as t,pandas as pd,numpy as np
from transformers import EsmModel,AutoTokenizer
t.cuda.set_per_process_memory_fraction(.17)
t.set_num_threads(2); t.set_grad_enabled(False)
m=pd.read_csv('../v5/index.csv');root='../../IndependentReview/FoldStudy/'
start=time.time()
enc='650M';path=root+'weights';lay=[24,33]
model=EsmModel.from_pretrained(path,local_files_only=True,add_pooling_layer=False,dtype=t.bfloat16).eval().cuda()
tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
for mode in ['rot50','rot21']:
 X=np.lib.format.open_memmap(mode+'.npy','w+',np.float32,(len(m),2,2,1280))
 diag=[];rng=np.random.default_rng(1133)
 for split,sub in m.groupby('split',sort=False):
  rows=[json.loads(l) for l in open(root+'data/'+split+'.jsonl')]
  assert [r['id'] for r in rows]==list(sub.id) and [r['fold_label'] for r in rows]==list(sub.fold)
  chunks=[];rem={};perms={}
  for a,r in zip(sub.index,rows):
   s=r['primary'];assert len(s)==m.length[a]
   L=len(s);idx=np.arange(L);chunks16=[idx[j:j+16] for j in range(0,L,16)]
   order=np.roll(idx,-(L//2 if mode=='rot50' else max(1,round(.21*L))))
   if mode=='blockmid':
    d=min(8,L//4);blocks=[idx[j:min(j+16,L-d)] for j in range(d,L-d,16)]
    order=np.concatenate([idx[:d]]+[blocks[j] for j in rng.permutation(len(blocks))]+[idx[L-d:]])
   if mode=='all':order=rng.permutation(L)
   if mode=='inside16':order=np.concatenate([rng.permutation(c) for c in chunks16])
   if mode=='blocks16':order=np.concatenate([chunks16[j] for j in rng.permutation(len(chunks16))])
   if mode=='reverse':order=idx[::-1].copy()
   u=np.argsort(order);assert np.array_equal(order[u],idx)
   s=''.join(np.array(list(s))[order]);assert ''.join(np.array(list(s))[u])==r['primary']
   diag.append([r['id'],mode,L,np.mean(np.diff(order)==1),np.mean(abs(np.diff(order))==1),np.mean(np.abs(idx-order))/L])
   ww=2**.5/L*np.cos((np.arange(L)+.5)*np.pi/L)
   _,ix,cnt=np.unique(list(s),return_inverse=True,return_counts=True)
   perms[a]=np.stack([v-(np.bincount(ix,weights=v)/cnt)[ix] for v in [ww[order],ww]])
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
   W=np.zeros((len(block),2,x.size(2)),np.float32)
   for ix,(a,j,s) in enumerate(block):W[ix,:,:len(s)]=perms[a][:,j:j+len(s)]
   f=(t.as_tensor(W,device='cuda')[:,None]@x.float()).cpu().numpy()
   for b,(a,j,s) in enumerate(block):
    if len(s)==m.length[a]:X[a]=f[b]
    else:rem[a]=rem.get(a,0)+f[b]
   del x
  for a,v in rem.items():X[a]=v
  print(mode,split,len(sub),len(rem),round(time.time()-start,1),t.cuda.max_memory_allocated()//2**20,flush=True)
 X.flush();assert np.isfinite(X).all()
 pd.DataFrame(diag,columns='id mode length directed either displacement'.split()).to_csv(mode+'_diag.csv.gz',index=False)
 del X

