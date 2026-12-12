"""Test the fixed portfolio on independent CC0 graphics fixtures, without tuning."""
import hashlib, io, subprocess, sys
from pathlib import Path
from layouts import transform, size
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
from pack_splats import encode
rev='92aec9410cd3cbc661d4c4e3c5e8c78157357988'
models={
    'a_cute_cat_float32':'6d395249419b76b13c9dd2e272f24d6e53ca9fb0982eef94f4bf4b0ec095dd86',
    'scarf':'a8131139fd2dda131d85f7ff1e29a57b225db8f0b798b48e2503dcdd2d4c3905',
    'adobe_backpack':'3cf390c82412ee58cee2884e184143f6e5c20f34c8a03f8e45d653b0258ad188'}
def sample(name):
    url=f'https://media.githubusercontent.com/media/raymondyfei/SharedTestModels/{rev}/{name}.ply'
    data=subprocess.check_output(['curl','-fsSL','--retry','2',url])
    if hashlib.sha256(data).hexdigest()!=models[name]:raise ValueError('source digest')
    header,raw=data.split(b'end_header\n',1)
    lines=header.decode('ascii').splitlines()
    # Adobe files can append scalar camera metadata after the vertex array.
    elements=header.decode('ascii').split('\nelement ')[1:]
    if not elements[0].startswith('vertex '):raise ValueError('expected vertices first')
    names=[l.split()[2] for l in elements[0].splitlines() if l.startswith('property float ')]
    extra=sum(int(el.split()[1])*4 for el in elements[1:])
    if extra:raw=raw[:-extra]
    stride=4*len(names)
    n=int(next(l for l in lines if l.startswith('element vertex')).split()[2])
    if len(raw)!=n*stride or n<65536:raise ValueError('unexpected schema')
    # Preserve order and bits. No invented constants or default attributes.
    fields=['x','y','z','opacity']+[f'scale_{i}' for i in range(3)]+[f'rot_{i}' for i in range(4)]
    fields+=[f'f_dc_{i}' for i in range(3)]+[f'f_rest_{i}' for i in range(10)]
    out=bytearray(65536*96)
    for j,field in enumerate(fields):
        for byte in range(4):
            out[4*j+byte::96]=raw[4*names.index(field)+byte:stride*65536:stride]
    return bytes(out)
def zstd(data):
    return len(subprocess.run(['zstd','-q','-9','-c'],input=data,stdout=subprocess.PIPE,check=True).stdout)
def report(name,data):
    dest=io.BytesIO()
    modes=encode(io.BytesIO(data),dest)
    fixed=40+sum(5+size(data[i:i+4096*96],('bfr','rotate')) for i in range(0,len(data),4096*96))
    print(name,len(data),zstd(data),zstd(transform(data,'fbr','none')),zstd(transform(data,'bfr','rotate')),
          fixed,dest.tell(),modes,flush=True)

if __name__=='__main__':
    print('source raw zstd9 shuffled-zstd9 rotated-zstd9 fixed CSZ1 block_counts',flush=True)
    for name in models:
        data=sample(name)
        report(name,data)
        if len(sys.argv)>1:
            with (Path(sys.argv[1])/(name+'.bin')).open('xb') as f:f.write(data)
