"""Search a small graphics layout grammar. No biological input or dependencies."""
import itertools, random, struct, zlib, time

def scene(kind,n,seed):
    r=random.Random(seed)
    if kind=='noise': return r.randbytes(n*96)
    out=bytearray()
    for i in range(n):
        x=[r.uniform(-1,1) for _ in range(24)]
        x[15]=float(r.randrange(6))
        x[23]=0.
        if kind=='flat':
            x[8:12]=[0,0,0,1]
            x[20:23]=[1,1,0]
        if kind=='grid':
            x[:3]=[i%32,i//32%32,i//1024]
            x[4:7]=[0.1]*3
        if kind=='smooth':
            x=[(i+j)/n for j in range(24)]
        if kind=='duplicates' and i%8:
            out.extend(out[-96:])
        else:
            out.extend(struct.pack('<24f',*x))
    return bytes(out)

def variants():
    # Adjacent transpositions generate all layouts on record, field, byte.
    for length in range(5):
        for ops in itertools.product((0,1),repeat=length):
            axes=list('rfb')
            for i in ops: axes[i:i+2]=reversed(axes[i:i+2])
            for predict in ('none','xor','rotate'):
                yield ''.join(axes),predict

def transform(data,layout,predict):
    if predict=='xor':
        v=int.from_bytes(data,'little')
        data=(v^(v>>768)).to_bytes(len(data),'little')
    if predict=='rotate':
        # Move the sign below the exponent so all eight exponent bits share a byte.
        v=int.from_bytes(data,'little')
        mask=int.from_bytes(b'\x01\0\0\0'*(len(data)//4),'little')
        data=(((v<<1)&(mask*0xfffffffe)) | ((v>>31)&mask)).to_bytes(len(data),'little')
    n=len(data)//96
    stride={}
    step=1
    for axis in reversed(layout):
        stride[axis]=step
        step*={'r':n,'f':24,'b':4}[axis]
    out=bytearray(len(data))
    for i in range(96):
        j=i//4*stride['f']+i%4*stride['b']
        out[j:j+n*stride['r']:stride['r']]=data[i::96]
    return bytes(out)

def size(data,op):
    return min(len(data),len(zlib.compress(transform(data,*op),6,wbits=-15)))

def search():
    ops=list(dict.fromkeys(variants()))
    print('Spellings',len(list(variants())),'distinct programs',len(ops))
    start=time.perf_counter()
    samples=[scene(kind,2048,seed) for kind in ('flat','grid','smooth','random','duplicates') for seed in (1,2)]
    rows=[[size(data,op) for op in ops] for data in samples]
    # Compare greedy marginal gain vs standalone.
    def cost(ids): return sum(min(row[i] for i in ids) for row in rows)
    ranked=sorted(range(len(ops)),key=lambda i:cost([i]))
    selected=[]
    for _ in range(4):
        pick=min((i for i in ranked if i not in selected),key=lambda i:cost(selected+[i]))
        selected.append(pick)
        print(ops[pick],cost(selected),'standalone roster',cost(ranked[:len(selected)]))
    print('seconds',round(time.perf_counter()-start,3))
    print('ranked', [ops[i] for i in ranked[:4]])
    for kind in ('flat','grid','smooth','random','duplicates','noise'):
        data=scene(kind,4096,91)
        sizes=[size(data,op) for op in ops]
        print(kind,'fixed',sizes[selected[0]],'pair',min(sizes[i] for i in selected[:2]),'four',min(sizes[i] for i in selected),'all',min(sizes),'best',ops[sizes.index(min(sizes))])
if __name__=='__main__':search()
