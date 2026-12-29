import sys
sys.path.insert(0,'../v12')
from common import *
from design import patterns
def waitfile(name):
 for i in range(600):
  if Path(name).is_file():return
  time.sleep(1)
 raise Exception(name)
waitfile('post.npy')
post=np.load('post.npy',mmap_mode='r')
while Path('post.npy').stat().st_size < np.prod(post.shape)*4:time.sleep(1)
e=bank('650M')
pr={};tr=[];geo=[];diags=[];F=[];cc=[]
orig=pd.read_csv('../v12/core.csv')
g=groups['superfamily'][0]
def record(tag,L,head,pat,xtype,par,X):
 full=f'{L}_{pat}_{head}_{xtype}'
 pr[full]=X
 tr.extend(compare12(full,X,pr[f'{L}_mean']))
def norm(x):return x.square().sum(1).cpu().numpy()
def pair(L,pat):
 files=[pat+str(r) for r in [0,1]]
 for name in files:waitfile(name+'_diag.csv.gz')
 arrays=[np.load(f+'.npy',mmap_mode='r') for f in files]
 a=arr(arrays[0][:,int(L==33)]);b=arr(arrays[1][:,int(L==33)])
 return a,b
def compute(L,pat,X0=None):
 a,c,b=e[L];M=zt(a);D=c-b
 if L==33:D=arr(post[:,8])
 md=D[:n].mean(0);sd=D[:n].std(0,unbiased=False);Z=t.cat([M,zt(D)],1)
 theta=fit(Z);base=M[n:]@theta[:1280]+p0;w=theta[1280:]
 def frozen(x):return (base+((x[n:]-md)/sd)@w).argmax(1).cpu().numpy()
 def evaluate(x,tag,kind='avg',more=True):
  j=f'{L}_{pat}_';full=j+kind+'_'+tag
  q=pred(t.cat([M,zt(x)],1));pr[full]=q
  tr.extend(compare12(full,q,pr[f'{L}_mean']))
  if more:
   z=j+'held_'+tag;pr[z]=frozen(x);tr.extend(compare12(z,pr[z],pr[f'{L}_mean']))
   if kind=='avg':
    for r in ([.01,1.] if tag=='undo' and pat in ['four','alt'] else []):
     nm=j+'reg'+str(r)+'_'+tag;pr[nm]=pred(t.cat([M,zt(x)],1),r)
    v=norm(x-D);u=norm(D);t0=norm(x);cos=t.nn.functional.cosine_similarity(x,D).cpu().numpy()
    for k,(i,*_) in groups.items():
     i=n+i;geo.append([L,pat,tag,k,v[i].sum()/u[i].sum(),t0[i].sum()/u[i].sum(),cos[i].mean()])
  return q
 if pat=='raw':
  pr[f'{L}_mean']=pred(M);pr[f'{L}_raw']=frozen(D)
  assert np.array_equal(pr[f'{L}_raw'],orig[f'M{L}D{L}'])
  assert np.array_equal(pr[f'{L}_mean'],orig['M' if L==33 else 'M24'])
  tr.extend(compare12(f'{L}_raw',pr[f'{L}_raw'],pr[f'{L}_mean']))
  if L==33:
   for j,tag in [(9,'outside'),(10,'inside')]:evaluate(arr(post[:,j]),tag,more=False)
  return
 p,q=pair(L,pat);v=(p+q)/2
 assert (v[:,2:].sum(1)-v[:,0]).abs().max().item()<.001
 for j,tag in enumerate(['undo','direct']):
  evaluate(v[:,j],tag)
  if pat in ['four','alt']:
   for name,X in [('arm0',p[:,j]),('arm1',q[:,j])]:evaluate(X,tag,name,False)
 for j,tag in [(2,'outside'),(3,'stationary'),(4,'moved')]:evaluate(v[:,j],tag,more=False)
 if L==33:
  off=list(patterns).index(pat)*2;X=arr(post[:,off:off+2]);evaluate(X.mean(1),'post')
  for j in [0,1]:evaluate(X[:,j],'post','arm'+str(j),False)
  for u,tag in [(v[:,0]-v[:,2]+arr(post[:,9]),'insideonly'),(v[:,2]+arr(post[:,10]),'outsideonly')]:
   evaluate(u,tag)
 if pat=='alt' or pat=='uneven':
  parent='four' if pat=='alt' else 'two'
  i,j=pair(L,parent);d=(i+j)/2-v
  for k,(sel,*_) in groups.items():
   ids=n+sel;A=d[ids];B=D[ids];den=A[:,0].square().sum()
   frac=(A[:,2:]*A[:,0,None]).sum((0,2))/den
   diags.append([L,parent,pat,k,(den/B.square().sum()).item(),*frac.tolist(),*(A[:,j].square().sum().item()/den.item() for j in range(2,5))])
  for field in list(pr):
   pre=f'{L}_{pat}_'
   if field.startswith(pre):
    ref=field.replace(pre,f'{L}_{parent}_')
    if ref in pr:cc.extend(compare12(f'{L}_{parent}-{pat}_'+field[len(pre):],pr[ref],pr[field]))
 print(L,pat,round(time.time()-clock,1),flush=True)
for pat in ['raw',*patterns]:
 for L in [33,24]:
  compute(L,pat)
 dump('scores',tr,pr)
 pd.DataFrame(cc,columns=('tag changed gain harm '+stats).split()).to_csv('diff.csv',index=False)
 pd.DataFrame(geo,columns='layer mask view split relError energy cosine'.split()).to_csv('geometry.csv',index=False)
 pd.DataFrame(diags,columns='layer A B split fracDiff outerDot stayDot moveDot outerSq staySq moveSq'.split()).to_csv('parts.csv',index=False)

