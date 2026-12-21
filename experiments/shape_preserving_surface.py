"""Screened local/global ARAP using topology-connected extended neighborhoods.

No temporal averaging, anatomy labels, cross-component proximity links or collisions.
"""
import numpy as np
from scipy.sparse import coo_matrix,diags,triu
from scipy.sparse.linalg import splu

class ShapeFit:
 def __init__(self,rest,faces,hops=4,data_weight=.03,iterations=20):
  self.rest=np.asarray(rest,dtype=np.float64);self.iterations=iterations;self.lam=data_weight;n=len(rest)
  e=np.unique(np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1),axis=0);e=e[e[:,0]!=e[:,1]]
  adj=coo_matrix((np.ones(2*len(e)),(np.r_[e[:,0],e[:,1]],np.r_[e[:,1],e[:,0]])),shape=(n,n)).tocsr()
  reach=adj.copy()
  for _ in range(hops-1):
   reach=(reach@adj+reach).tocsr();reach.data[:]=1;reach.setdiag(0);reach.eliminate_zeros()
  upper=triu(reach,k=1).tocoo();self.a=upper.row;self.b=upper.col
  self.edges=np.column_stack([self.a,self.b]);self.d=self.rest[self.a]-self.rest[self.b]
  deg=np.asarray(reach.sum(1)).ravel();self.w=1/np.sqrt(deg[self.a]*deg[self.b]);E=len(self.a)
  self.B=coo_matrix((np.r_[np.ones(E),-np.ones(E)],(np.r_[np.arange(E),np.arange(E)],np.r_[self.a,self.b])),shape=(E,n)).tocsc()
  self.solve=splu((self.B.T@diags(self.w)@self.B+diags(np.full(n,self.lam))).tocsc()).solve
  self.incidence=abs(self.B).T.tocsr();self.scale=float(np.ptp(self.rest,axis=0).max())
 def rotations(self,y):
  current=y[self.a]-y[self.b]
  outer=(self.w[:,None,None]*self.d[:,:,None]*current[:,None,:]).reshape(-1,9)
  covariance=(self.incidence@outer).reshape(-1,3,3)
  u,_,vt=np.linalg.svd(covariance);rot=vt.transpose(0,2,1)@u.transpose(0,2,1)
  flip=np.linalg.det(rot)<0;vt[flip,2,:]*=-1
  return vt.transpose(0,2,1)@u.transpose(0,2,1)
 def fit(self,target):
  target=np.asarray(target,dtype=np.float64);y=target.copy();history=[]
  for it in range(self.iterations):
   r=self.rotations(y);desired=np.einsum('eij,ej->ei',.5*(r[self.a]+r[self.b]),self.d)
   new=self.solve(self.B.T@(self.w[:,None]*desired)+self.lam*target)
   delta=float(np.max(np.linalg.norm(new-y,axis=1))/self.scale);history.append(delta);y=new
   if delta<1e-6:break
  return y,dict(iterations=len(history),last_step_over_extent=history[-1],converged=history[-1]<1e-6)
