"""Generate projected graphics primitives for the Metal raster comparison."""
import argparse
from pathlib import Path
import numpy as np
from projection_scene import scene

def prepare(path,near):
    pos,cov,logit=scene(path,near,full=True)
    f=720.
    t=-pos[:,2]
    J=np.zeros((len(pos),2,3))
    J[:,0,0]=J[:,1,1]=f/t
    J[:,:,2]=pos[:,:2]*(f/t**2)[:,None]
    A=J@cov@J.transpose(0,2,1)
    v=(J@cov)[:,:,2]/t[:,None]
    c=cov[:,2,2]/t**2
    vals,basis=np.linalg.eigh(A)
    # A scalar AA variance shifts both eigenvalues equally.
    local=np.einsum('nij,ni->nj',basis,v)
    order=np.argsort(-t,kind='stable')
    data=np.column_stack([pos[:,:2]*f/t[:,None],vals,basis[:,:,0],basis[:,:,1],
                          local,c,1/(1+np.exp(-logit))])
    assert np.isfinite(data).all()
    return data[order].astype('<f4')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('fixtures',type=Path)
    ap.add_argument('output',type=Path)
    args=ap.parse_args()
    args.output.mkdir(exist_ok=True)
    for name in ('a_cute_cat_float32','scarf','adobe_backpack'):
        for near in (False,True):
            prepare(args.fixtures/(name+'.bin'),near).tofile(
                args.output/(name+('-near' if near else '-far')+'.raster'))
