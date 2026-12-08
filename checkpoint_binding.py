"""Read original gate/up codes, scales, and multipliers for one Qwen expert layer."""
import numpy as np
from loaded_router import E, N, H
from checkpoint_format import TensorBank

def unpack_pairs(values, mask, rows, k):
    if values.shape!=(rows,k//4) or mask.shape!=(rows,k//16) or values.dtype!=np.uint8 or mask.dtype!=np.uint8:
        raise ValueError("Invalid physical paired-4:8 shapes")
    n=np.empty((rows,k//8),dtype=np.uint8)
    n[:,0::2],n[:,1::2]=mask&15,mask>>4
    legal=np.array([3,5,6,9,10,12],dtype=np.uint8)
    if not np.isin(n,legal).all():
        raise ValueError("Illegal pair-mask nibble")
    keep=np.stack([(n & (1<<j))!=0 for j in range(4)],axis=-1)
    dense=np.zeros((rows,k//8,4),dtype=np.uint8)
    dense[keep]=values.ravel()
    # Re-encode including the released policy for a retained pair with zero value.
    present=dense!=0
    need=2-present.sum(axis=-1)
    canonical=present|((~present)&((~present).cumsum(axis=-1)<=need[...,None]))
    if not np.array_equal(keep,canonical) or not np.array_equal(dense[canonical],values.ravel()):
        raise ValueError("Released pair-bitmask round trip failed")
    return dense.reshape(rows,k//2)

def read_layer(bank,unpack,layer):
    ws={k:(np.empty((E,N,H//2),'u1'),np.empty((E,N,H//32),'u1'),np.empty(E,'<f4')) for k in ("gate","up")}
    down_g=np.empty(E,'<f4')
    input_g=np.empty((E,2),'<f4')
    for e in range(E):
        base=f"model.layers.{layer}.mlp.experts.{e}."
        down_g[e]=bank.scalar(base+"down_proj.input_global_scale")
        for i,k in enumerate(("gate","up")):
            prefix=base+k+"_proj."
            def field(name):
                dtype,dims,b=bank.raw(prefix+name)
                if dtype!=("F8_E4M3" if name=="weight_scale" else "U8"):
                    raise ValueError(f"Unexpected type for {prefix+name}")
                return np.frombuffer(b,dtype='u1').reshape(dims)
            packed,mask=field("weight_sparse_packed"),field("weight_sparse_mask")
            q,s,g=ws[k]
            q[e]=unpack(packed,mask,N,H);s[e]=field("weight_scale")
            g[e]=bank.scalar(prefix+"weight_global_scale")
            input_g[e,i]=bank.scalar(prefix+"input_global_scale")
    if not np.array_equal(input_g[:,0],input_g[:,1]):raise ValueError("Distinct original branch input scales")
    # Source formula of the installed interleave_gate_up_rows: one 32-gate band then its matching up band.
    j=np.arange(N,dtype=np.int64).reshape(-1,32)
    perm=np.stack((j,j+N),axis=1).reshape(-1)
    def physical(i):return np.ascontiguousarray(np.concatenate([ws[k][i] for k in ("gate","up")],axis=1)[:,perm,:])
    return ws["gate"],ws["up"],physical(0),physical(1),input_g[:,0].copy(),down_g


def read_checkpoint_layer(checkpoint_directory, layer):
    return read_layer(TensorBank(checkpoint_directory), unpack_pairs, layer)
