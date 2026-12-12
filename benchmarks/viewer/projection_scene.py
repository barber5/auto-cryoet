import numpy as np

def scene(path,near,*,full=False):
    a=np.fromfile(path,'<f4').reshape(-1,24).astype(float)
    xyz=a[:,:3]-np.median(a[:,:3],axis=0)
    span=np.percentile(np.linalg.norm(xyz,axis=1),95)
    xyz[:,2]-=span*(0.85 if near else 2.5)
    z=-xyz[:,2]
    visible=(z>0.05*span)&(np.abs(xyz[:,0])<0.85*z)&(np.abs(xyz[:,1])<0.48*z)
    ids=np.flatnonzero(visible) if full else np.random.default_rng(1903).permutation(np.flatnonzero(visible))[:2048]
    w,x,y,q=(a[ids,7:11]/np.linalg.norm(a[ids,7:11],axis=1)[:,None]).T
    R=np.array([[1-2*(y*y+q*q),2*(x*y-w*q),2*(x*q+w*y)],
                [2*(x*y+w*q),1-2*(x*x+q*q),2*(y*q-w*x)],
                [2*(x*q-w*y),2*(y*q+w*x),1-2*(x*x+y*y)]]).transpose(2,0,1)
    M=R*np.exp(a[ids,None,4:7])
    if full: return xyz[ids],M@M.transpose(0,2,1),a[ids,3]
    return xyz[ids],M@M.transpose(0,2,1)
