"""Weight, layout and strict-record validation for a caller-supplied sparse deployment."""
from hashlib import sha256
import json
import os
from pathlib import Path
import numpy as np

def identity(obj):
    return sha256(json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()).hexdigest()

def file_digest(path):
    with path.open("rb") as f:
        import hashlib
        return hashlib.file_digest(f,"sha256").hexdigest()

def checked_json(path,expected):
    buf=path.read_bytes()
    if sha256(buf).hexdigest()!=expected:raise ValueError(f"Evidence identity has changed: {path.name}")
    return json.loads(buf)

def fingerprint(a):
    a=np.ascontiguousarray(a)
    return (a.dtype.str,tuple(a.shape),sha256(a.tobytes()).hexdigest())


def bind_weight_arrays(gate,up,q_interleaved,sf_interleaved):
    """Load-time check for actual row bytes. gate/up each contain original q, scale and FP32 global_scale."""
    def one(branch):
        q,s,g=branch
        if q.ndim!=3 or q.dtype!=np.uint8 or s.dtype!=np.uint8 or q.shape[-1]%16 or s.shape!=(*q.shape[:2],q.shape[-1]//16):
            raise ValueError("Expected logical paired-FP4 rows and per-32 logical-K scales")
        if g.dtype!=np.float32 or g.size!=q.shape[0] or not np.isfinite(g).all() or not (g>0).all():
            raise ValueError("Invalid original weight global scale")
        if np.any((q.reshape(*q.shape[:2],-1,4)!=0).sum(axis=-1)>2) or np.any(s>=127):
            raise ValueError("Invalid paired sparsity or G32 scale")
        return {"raw_q_sha256":fingerprint(q)[2],"raw_block_scale_sha256":fingerprint(s)[2],"global_scale_sha256":fingerprint(g)[2]}
    if gate[0].shape!=up[0].shape:raise ValueError("Branch shapes differ")
    e,w,kb=gate[0].shape
    if w%64:raise ValueError("The published W13 interleave and fused launch require branch width divisible by 64")
    for index,physical in enumerate((q_interleaved,sf_interleaved)):
        x,y=gate[index],up[index]
        if physical.shape!=(e,2*w,x.shape[-1]) or physical.dtype!=x.dtype:
            raise ValueError("Incorrect physical W13 layout")
        bands=physical.reshape(e,w//32,2,32,x.shape[-1])
        if not (np.array_equal(bands[:,:,0].reshape(x.shape),x) and np.array_equal(bands[:,:,1].reshape(y.shape),y)):
            raise ValueError("Weights and scales must follow the same gate32/up32 permutation")
    return identity({"gate":one(gate),"up":one(up)})

def registry():
    """Load locally trusted strict-input records. Missing records leave the split path available."""
    path = os.environ.get("FUSION_STRICT_INDEX")
    expected = os.environ.get("FUSION_STRICT_INDEX_SHA256")
    if not path or not expected:
        raise ValueError("Configure a trusted strict-record index for this deployment")
    path = Path(path)
    index = checked_json(path, expected)
    return {record["name"]: (record["receipt"], record["audit"], record["weight_audits"], path.parent)
            for record in index["records"]}
