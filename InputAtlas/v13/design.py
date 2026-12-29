import numpy as np
patterns={'four':'11110000','alt':'10101010','two':'11001100','uneven':'11101000'}
def design(L,name,r):
 idx=np.arange(L);k=max(1,L//20) if L>=16 else 0;sep=L//2;left=(sep-8*k)//2
 area=np.zeros(L,bool);order=idx.copy()
 for j,b in enumerate(patterns[name]):
  i=left+k*j+np.arange(k);h=i+sep
  area[i]=area[h]=True
  if int(b)^r:order[i]=h;order[h]=i
 assert np.array_equal(order[order],idx)
 return order,area,k,left,sep
def center(a,w):
 _,ix,cnt=np.unique(list(a),return_inverse=True,return_counts=True)
 return w-(np.bincount(ix,weights=w)/cnt)[ix]
def weights(s,name,r):
 L=len(s);idx=np.arange(L);order,area,k,left,sep=design(L,name,r)
 w=2**.5/L*np.cos((idx+.5)*np.pi/L)
 u=center(s,w);v=center(s,w[order])
 moved=order!=idx;outside=~area;stay=area&~moved
 assert moved.sum()==8*k and np.all(abs(order[moved]-idx[moved])==sep)
 W=np.array([u,v,u*outside,u*stay,u*moved])
 return order,W,[L,k,left,sep,moved.sum(),sum(np.diff(order)!=1),np.mean(abs(order-idx))/L,sum(np.array(list(s))[order]!=np.array(list(s)))]

