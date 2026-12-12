"""Check support and Gaussian weight against direct 3D ray minimization."""
from pathlib import Path
import argparse
import numpy as np

def dot(a,b):
    return (a*b).sum(axis=-1)

from projection_scene import scene

def evaluate(pos,cov,k=1.92,pad=.26,save=None):
    # Pixel focal length and original viewer AA. Represent AA as independent
    # camera-plane offsets at mean depth, also used by the 3D reference.
    f=1080.
    t=-pos[:,2]
    n=len(t)
    cov=cov.copy()
    for i in (0,1):cov[:,i,i]+=pad*(t/f)**2
    J=np.zeros((n,2,3))
    J[:,0,0]=J[:,1,1]=f/t
    J[:,:,2]=pos[:,:2]*(f/t**2)[:,None]
    A=J@cov@J.transpose(0,2,1)
    v=(J@cov)[:,:,2]/t[:,None]
    c=cov[:,2,2]/t**2
    vals,basis=np.linalg.eigh(A)
    sig=np.sqrt(vals)
    g=np.einsum('nij,ni->nj',basis,v)/sig
    s=np.maximum(0,c-dot(g,g))
    d=1-k*k*c
    good=d>=.1
    safe=np.maximum(d,.1)[:,None]
    centre=k*k*g/safe
    half=np.sqrt(k*k/safe+centre**2)
    # Probe the union of both bounding rectangles, including original-only pixels.
    low=np.minimum(-k,centre-half)
    high=np.maximum(k,centre+half)
    rng=np.random.default_rng(1904)
    u=low[:,None,:]+(high-low)[:,None,:]*rng.random((n,256,2))
    offset=np.einsum('nij,nmj->nmi',basis,u*sig[:,None,:])
    # Independent reference: whiten the camera-space ray with Cholesky,
    # then project the 3D centre onto that line, restricted to positive range.
    rays=pos[:,None,:]+np.concatenate((offset*t[:,None,None]/f,np.zeros((n,256,1))),axis=2)
    inv=np.linalg.inv(np.linalg.cholesky(cov))
    r=np.einsum('nij,nmj->nmi',inv,rays)
    p=(inv@pos[:,:,None]).transpose(0,2,1)
    distance=p-r*np.maximum(0,dot(p,r)/dot(r,r))[:,:,None]
    ref=dot(distance,distance)
    capped=dot(u*np.maximum(1,k*sig/115)[:,None,:],u*np.maximum(1,k*sig/115)[:,None,:])
    flat=dot(u,u)
    # Test the perspective correction at float32 precision.
    uv=u.astype('f')
    length=dot(uv,uv)
    denom=(1+dot(uv,g[:,None,:].astype('f')))**2+length*s[:,None].astype('f')
    exact=length/np.maximum(denom,1e-8)
    inside=(abs(uv-centre[:,None,:].astype('f'))<=half[:,None,:].astype('f')).all(axis=2)
    corrected=np.where(good[:,None],np.where(inside,exact,np.inf),capped)
    def weight(x):return np.where(x<k*k,np.exp(-.5*x),0)
    def error(x):
        return np.mean(np.abs(weight(x)-weight(ref)).sum(axis=1)/np.maximum(weight(ref).sum(axis=1),1e-8))
    if not good.any() or not np.isfinite(corrected[good][inside[good]]).all(): raise ValueError('invalid sample')
    if np.any((ref<k*k-1e-4)&~inside&good[:,None]):raise ValueError('missed support')
    if np.max(abs(exact-ref)[good[:,None] & (ref<k*k)])>.001:raise ValueError('distance mismatch')
    if save is not None:
        # Feed the same cases to the actual HLSL helpers via Metal.
        valid=np.flatnonzero(good)
        sel=valid[np.linspace(0,len(valid)-1,128,dtype=int)]
        data=np.column_stack((A[sel,0,0],A[sel,0,1],A[sel,1,1],v[sel],c[sel],np.full(len(sel),k),
                              offset[sel].reshape(len(sel),-1)))
        data.astype('<f4').tofile(save[0])
        np.where(ref[sel]<k*k,np.exp(-ref[sel]/2),0).astype('<f4').tofile(save[1])
    ratio=(half*sig).prod(1)/np.minimum(k*sig,115).prod(1)
    print(n,int((~good).sum()),int((k*sig>115).any(1).sum()),
          *(f'{error(x):.7f}' for x in (capped,flat,corrected)),f'{np.mean(ratio[good]):.3f}',
          f'{(half[good]*sig[good]).prod(1).sum()/np.minimum(k*sig[good],115).prod(1).sum():.3f}')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('fixtures',type=Path)
    ap.add_argument('--metal-input',type=Path)
    args=ap.parse_args()
    print('fixture view cutoff count fallback capped mean_relative_L1(original uncapped corrected) mean_quad_ratio_eligible total_quad_ratio_eligible')
    save=None
    if args.metal_input:
        save=(args.metal_input.open('wb'),Path(str(args.metal_input)+'.ref').open('wb'))
    for name in ['a_cute_cat_float32' ,'scarf','adobe_backpack']:
        for near in (False,True):
            pos,cov=scene(args.fixtures/(name+'.bin'),near)
            for k,pad in ((1.92,.26),(2.15,.36),(2.60,.36)):
                print(name,'near' if near else 'far',k,end=' ')
                evaluate(pos,cov,k,pad,save)
    # Roll a strongly anisotropic ellipsoid toward the eye plane. The last
    # cases cross the threshold and intentionally use the original path.
    k=2.6
    angle=np.linspace(0,np.pi,512)
    axis=np.stack((np.cos(angle),np.sin(angle),np.ones_like(angle)),axis=1)/np.sqrt(2)
    scales=np.linspace(.01,.60,len(angle))
    cov=np.eye(3)*.0001+(axis*scales[:,None])[:,:,None]*(axis*scales[:,None])[:,None,:]
    pos=np.tile([.32,-.25,-1.],(len(angle),1))
    print('synthetic tilted',k,end=' ')
    evaluate(pos,cov,k,.36,save)
    if save:
        for f in save:f.close()
