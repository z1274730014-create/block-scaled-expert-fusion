"""Finite SiLU gate and quantizer model from the installed author's SM120 headers; NumPy CPU only."""
import numpy as np

F32=np.float32
E2=np.array([0,.5,1,1.5,2,3,4,6],dtype=np.float32)
U8=np.arange(127,dtype=np.int32)
E4=np.where(U8<8, U8.astype(np.float64)*2.0**-9,
            (1+(U8%8)/8.0)*np.exp2((U8//8)-7)).astype(np.float32)


def to_bf(x):
    x=np.ascontiguousarray(x,dtype='<f4')
    if not np.isfinite(x).all():
        raise ValueError("finite inputs required")
    u=x.view('<u4')
    return ((u+np.uint32(0x7fff)+((u>>16)&1))>>16).astype('<u2')


def from_bf(words):
    return (np.asarray(words,dtype='<u2').astype('<u4')<<16).view('<f4')


def nearest(x,levels):
    """Increasing finite format codes, nearest/even at each threshold and saturation."""
    mid=(levels[1:]+levels[:-1])*F32(.5)
    j=np.searchsorted(mid,x,side="left")
    edge=mid[np.minimum(j,len(mid)-1)]
    return (j+((j%2==1)&(j<len(mid))&(x==edge))).astype(np.uint8)


def encode_e2(x):
    return nearest(np.abs(x),E2) | (np.signbit(x).astype(np.uint8)<<3)


def round_bf(x):
    return from_bf(to_bf(x))


def swizzled_offsets(counts,capacity,width):
    if width<=0 or width%32 or any(c<0 or c>capacity for c in counts):
        raise ValueError("invalid active range")
    b=width//32;outer=(capacity+127)//128;inner=(b+3)//4
    e=np.repeat(np.arange(len(counts),dtype=np.int64),counts)[:,None]
    rows=np.concatenate([np.arange(c,dtype=np.int64) for c in counts])[:,None]
    g=np.arange(b,dtype=np.int64)[None,:]
    return (((e*outer+rows//128)*inner+g//4)*512
            +(rows%32)*16+(rows//32%4)*4+g%4)


def logical_pair(bf,layout):
    if bf.ndim!=2 or bf.shape[1]%64:
        raise ValueError("expected G32 pairs")
    half=bf.shape[1]//2
    if layout=="plain":
        return bf[:,:half],bf[:,half:]
    if layout=="interleaved32":
        bands=bf.reshape(len(bf),half//32,2,32)
        return bands[:,:,0,:].reshape(len(bf),half),bands[:,:,1,:].reshape(len(bf),half)
    raise ValueError("unknown gate/up layout")


def interleave(gate,up):
    return np.stack((gate.reshape(len(gate),-1,32),up.reshape(len(up),-1,32)),axis=2).reshape(len(gate),-1)


def gated(bf,layout="plain",variant="original"):
    gb,ub=logical_pair(bf,layout)
    g,u=from_bf(gb),from_bf(ub)
    if variant=="swapped_gate_up":
        g,u=u,g
    with np.errstate(over="ignore",under="ignore"):
        s=g/(F32(1)+np.exp(-g,dtype=np.float32))
    if variant!="omit_silu_bf16":
        s=round_bf(s)
    prod=s*u
    return prod if variant=="omit_product_bf16" else round_bf(prod)


def quantize(v,row_g,variant="original",group=32):
    block=v.reshape(len(v),-1,group)
    g=np.asarray(row_g,dtype=F32).reshape(-1,1)
    if not np.isfinite(block).all() or not np.isfinite(g).all() or not (g>0).all():
        raise ValueError("finite values and positive FP32 global scale required")
    amax=np.max(np.abs(block),axis=-1)
    continuous=np.where(amax>0,amax/F32(6),F32(1))*g
    sf=nearest(continuous,E4)
    divisor=continuous if variant=="unrounded_scale_divisor" else E4[sf]
    inv=np.divide(g,divisor,out=np.zeros_like(divisor),where=divisor>0)
    nibble=encode_e2(block*inv[...,None]).reshape(v.shape)
    return nibble[:,0::2]|(nibble[:,1::2]<<4),sf


def predict(bf,counts,gscale,variant="original",layout="plain"):
    g=np.asarray(gscale,dtype=F32).reshape(-1)
    if g.size==1:
        g=np.repeat(g,len(counts))
    if len(g)!=len(counts) or sum(counts)!=len(bf):
        raise ValueError("active rows and global scale are incompatible")
    row_g=np.repeat(g,counts)
    if variant=="use_first_expert_scale":
        row_g=np.full_like(row_g,g[0])
    if variant=="plain_as_interleaved":
        layout="interleaved32"
    v=gated(bf,layout,variant)
    q,s=quantize(v,row_g,variant)
    return v,q,s

