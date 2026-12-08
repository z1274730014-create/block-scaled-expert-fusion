"""Load-bound W13 routing. Exact expert composition and opt-in calibrated dispatch are different assurances."""
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from statistics import median
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
from gate_check import bind_weight_arrays, identity, file_digest, registry as archived_registry
from tail_oracle import swizzled_offsets

STRUCTURAL="structural_exact"
EMPIRICAL="registered_empirical"
REFERENCE="original_sparse_split"
H,N,E,TOP=2048,768,128,8
SERVING_KEYS=("max_model_len","max_num_batched_tokens","max_num_seqs","enable_prefix_caching","gpu_memory_utilization")


def read_checked(path,digest):
    data=Path(path).read_bytes()
    if sha256(data).hexdigest()!=digest:raise ValueError(f"Identity mismatch: {Path(path).name}")
    return json.loads(data)


@dataclass(frozen=True)
class Backend:
    profile:dict
    policy:dict
    mode:str
    error:str=""
    gpu_index:int|None=None


def load_backend(candidate,author,previous,*,environment,model_revision,
                 registry=None,previous_registry=None,mode="live"):
    """Once per process. Supply actual device/runtime values in live mode; CPU evidence replay is labelled."""
    try:
        profile_location = os.environ.get("FUSION_PROFILE")
        profile_digest = os.environ.get("FUSION_PROFILE_SHA256")
        if not profile_location or not profile_digest:
            raise ValueError("A local calibration profile and its trusted digest are required")
        profile_path = Path(profile_location).resolve()
        p=read_checked(profile_path,profile_digest)
        e=p["environment"]
        if mode not in ("live","CPU_replay"):raise ValueError("Unknown execution mode")
        if (file_digest(Path(candidate)),file_digest(Path(author)),file_digest(Path(previous)))!=(
                e["candidate_sha256"],p["author_sm120_sha256"],e["previous_sha256"]):
            raise ValueError("Native or published reference library hash differs")
        matches={"device":e["device"],"capability":(12,0),"torch":e["torch"],"vllm":p["vllm"],
                 "public_operator":e["public_operator"],"tp":1,"ep_offset":0,"eager":True}
        matches.update({k:p["settings"][k] for k in SERVING_KEYS})
        if model_revision!=p["release"] or any(environment.get(k)!=v for k,v in matches.items()):
            raise ValueError("Model, backend, or serving execution configuration differs")
        reg=read_checked(registry or profile_path.parent/"gated_registry.json",p["registered_calibration_sha256"])
        old=read_checked(previous_registry or profile_path.parent/"layer_registry.json",p["previous_calibration_sha256"])
        if reg["status"]!="frozen" or old["status"]!="frozen" or reg["environment"]!=e:
            raise ValueError("Unfrozen or differently calibrated registry")
        within_bucket={}
        for bucket,table in reg["sizes"].items():
            candidates=[c for c in table["candidates"].values() if c["option"][:2]==["raw_fused","scatter_quant"]]
            within_bucket[bucket]=min(candidates,key=lambda c:median(r["wall_us"] for r in c["whole"]))["option"][2]
        policy={}
        def nearest(t,sizes):return str(min(map(int,sizes),key=lambda n:(abs(math.log2(t/n)),n)))
        for t in range(1,257):
            bucket=nearest(t,reg["sizes"]);previous_bucket=nearest(t,old["sizes"])
            best=within_bucket[bucket]
            prev=old["sizes"][previous_bucket]["selection"]["new"]
            if prev["prep"]!="scatter_quant" or p["actual_service_choices"][str(t)]!={"raw_fused":best,"raw_staged":prev["tactic"]}:
                raise ValueError("Policy does not reproduce measured service route")
            policy[t]=(best,int(bucket),prev["tactic"])
        return Backend(p,policy,mode,gpu_index=environment.get("device_index"))
    except (OSError,KeyError,ValueError,TypeError,IndexError) as exc:
        return Backend({}, {}, mode,str(exc))


@dataclass(frozen=True)
class WeightSeal:
    layer:int
    fingerprint:str
    alpha_sha256:str
    downstream_gscale_sha256:str
    interleaved_q_sha256:str
    interleaved_G32_sha256:str


def validate_layer(profile,layer,gate,up,q_physical,sf_physical,alpha,a1_g,a2_g):
    """Load-time check on complete raw arrays. No per-token weight or library hashes."""
    if not 0<=layer<48 or gate[0].shape!=(E,N,H//2) or up[0].shape!=gate[0].shape:
        raise ValueError("Unsupported expert layer or W13 shape")
    w=profile["gate_up_weight_audits"][str(layer)]
    got=bind_weight_arrays(gate,up,q_physical,sf_physical)
    if got!=identity({k:w[k] for k in ("gate","up")}):raise ValueError("Weight codes, raw G32 or original weight globals differ")
    original=np.stack([gate[2].reshape(E),up[2].reshape(E)],axis=1)
    expected=np.reciprocal(original,dtype=np.float32)
    if alpha.shape!=expected.shape or alpha.dtype!=np.float32 or not np.array_equal(alpha.view('<u4'),expected.view('<u4')):
        raise ValueError("Actual FP32 multiplier pair differs from the reciprocal of the original globals")
    for g in (a1_g,a2_g):
        if g.dtype!=np.float32 or g.size not in (1,E) or not np.all(g==np.float32(1)):
            raise ValueError("This Qwen serving registration used unit activation global scales")
    return WeightSeal(layer,got,sha256(alpha.tobytes()).hexdigest(),sha256(a2_g.tobytes()).hexdigest(),
                      sha256(q_physical.tobytes()).hexdigest(),sha256(sf_physical.tobytes()).hexdigest())


@dataclass(frozen=True)
class Batch:
    """Grouped W13 input consumed by either callback; codes include capacity padding."""
    codes:object
    sfb:object
    counts:object
    tokens:int
    activation:str="silu"
    first_expert:int=0
    global_experts:int=E
    router_weight_on_input:bool=False
    # An opaque token is attached only by prepare_with_author for live device-produced counts.
    origin:object=None
    beta:float=1.0
    linear_beta:float=-1.0
    destination:object=None


@dataclass(frozen=True)
class Decision:
    assurance:str
    action:str
    tactic:int|None
    bucket:int|None
    reason:str


def shape(a):
    try:return tuple(a.shape)
    except (AttributeError,TypeError):return ()


def type_name(a):
    try:return str(a.dtype).split(".")[-1]
    except AttributeError:return ""


def contiguous(a):
    return a.flags.c_contiguous if isinstance(a,np.ndarray) else a.is_contiguous()


def expert_key(q,s):
    # Tuple-of-bytes dictionary equality resolves collisions by comparing the full active operands.
    return np.ascontiguousarray(q).tobytes(),np.ascontiguousarray(s).tobytes()


class ExpertEvidence:
    """Use the FP4-output boundary only: a complete expert subproblem may be reused independently."""
    def __init__(self):
        self.parts={}
        self.policies=set()

    def register(self,seal,tokens,tactic,archive,expected_sha):
        r,audit,weights,_=archived_registry()[Path(archive).stem]
        if (r["source"].get("layer")!=seal.layer or r["tactic"]!=tactic or r["split_tactic"]!=(2,3)[tactic] or
                r["capacity"]!=tokens or r["shape"]!=[E,2*N,H] or audit["archive_sha256"]!=expected_sha or
                any(x["different"] for x in audit["checks"].values()) or
                identity({k:weights[str(seal.layer)][k] for k in ("gate","up")})!=seal.fingerprint):
            raise ValueError("No independently verified same-layer, same-shape production receipt")
        if file_digest(Path(archive))!=expected_sha:raise ValueError("Unverified structural packet")
        with np.load(archive,allow_pickle=False) as a:
            mask=a["logical_rows_valid"];counts=mask.sum(axis=1).tolist()
            if mask.shape!=(E,tokens) or not np.array_equal(mask,np.arange(tokens)[None,:]<np.array(counts)[:,None]):
                raise ValueError("Invalid structural registration geometry")
            if sha256(a["alpha_words"].tobytes()).hexdigest()!=seal.alpha_sha256 or not np.all(a["gscale_words"].view('<f4')==1):
                raise ValueError("Different structural packet scales")
            src=a["gemm1_fp4_active"];sf=a["gemm1_scale_swizzled"][swizzled_offsets(counts,tokens,H)]
            ref=a["fp4_reference"];rs=a["scale_reference_swizzled"][a["active_scale_offsets"]]
            if not np.array_equal(ref,a["fp4_candidate"]) or not np.array_equal(rs,a["scale_candidate_swizzled"][a["active_scale_offsets"]]):
                raise ValueError("Measured equality fails at the requested boundary")
            self.policies.add((seal,tokens,tactic))
            start=0
            for e,n in enumerate(counts):
                if n:
                    stop=start+n;k=(seal,tokens,tactic,e,n,expert_key(src[start:stop],sf[start:stop]))
                    self.parts[k]=Path(archive).name
                    start=stop

    def match(self,seal,tactic,b):
        """CPU path for strict requests. Compare before invoking either callback on this same batch."""
        if (seal,b.tokens,tactic) not in self.policies:return False
        host=isinstance(b.codes,np.ndarray)
        counts=b.counts.tolist() if host else b.counts.detach().cpu().tolist()
        if any(n<0 or n>b.tokens for n in counts) or sum(counts)!=TOP*b.tokens:return False
        offs=swizzled_offsets(counts,b.tokens,H);start=0
        if not host:
            # Optional strict policy explicitly incurs a synchronization and active word transfer.
            import torch
            mask=torch.arange(b.tokens,device=b.codes.device)[None,:]<b.counts[:,None]
            valid=b.codes[mask].detach().cpu().numpy()
            logical=b.sfb[torch.as_tensor(offs,device=b.sfb.device)].detach().cpu().numpy()
        for e,n in enumerate(counts):
            if n:
                q=b.codes[e,:n] if host else valid[start:start+n]
                s=b.sfb[offs[start:start+n]] if host else logical[start:start+n]
                k=(seal,b.tokens,tactic,e,n,expert_key(q,s))
                if k not in self.parts:return False
                start+=n
        return True


class LayerRouter:
    def __init__(self,backend,reference,*,seal=None,fused=None,book=None,error="",prepare=None):
        self.backend,self.reference,self.seal,self.fused=backend,reference,seal,fused
        self.error=error or backend.error
        self.book=book
        self._prepare=prepare
        self._origin=object()

    @classmethod
    def load(cls,backend,reference,fused_factory,*,layer,gate,up,q_physical,sf_physical,alpha,a1_g,a2_g,book=None,prepare=None):
        if backend.error:return cls(backend,reference,prepare=prepare)
        try:
            bound=validate_layer(backend.profile,layer,gate,up,q_physical,sf_physical,alpha,a1_g,a2_g)
            # Factory packs/copies synchronously from exactly these verified frozen-loader arrays and owns its resulting tensors.
            # The original reference closure owns its independently loaded original checkpoint operands.
            fn=fused_factory(q_physical,sf_physical,alpha,a2_g)
            return cls(backend,reference,seal=bound,fused=fn,book=book,prepare=prepare)
        except (OSError,ValueError,KeyError,TypeError,AttributeError,RuntimeError) as exc:
            return cls(backend,reference,error=str(exc),prepare=prepare)

    def prepare_with_author(self,*args,**kwargs):
        """Internal post-top-k hook: call only with the checked Qwen engine's own router result.
        Arbitrary caller-provided IDs use run_from_input's domain check.
        """
        if self._prepare is None:raise ValueError("Original grouped planner was not attached at load time")
        q,s,c,t,destination=self._prepare(*args,**kwargs)
        return Batch(q,s,c,t,origin=(self._origin,q,s,c),destination=destination)

    def decide(self,b,*,strict=True):
        def fall(reason):return Decision(REFERENCE,REFERENCE,None,None,reason)
        if self.error or self.seal is None:return fall(self.error or "Original weight binding missing")
        t=b.tokens
        if type(t) is not int or not 1<=t<=256:return fall("Scheduler token count outside calibrated serving envelope 1..256")
        if (b.activation,b.beta,b.linear_beta)!=("silu",1.0,-1.0) or b.first_expert!=0 or b.global_experts!=E or b.router_weight_on_input:
            return fall("Activation, routing weights or expert ownership outside bound contract")
        if shape(b.codes)!=(E,t,H//2) or shape(b.counts)!=(E,) or shape(b.sfb)!=(E*((t+127)//128)*(H//128)*512,):
            return fall("Grouped input shape/physical scale layout differs")
        if (type_name(b.codes),type_name(b.sfb),type_name(b.counts))!=("uint8","uint8","int32") or not all(map(contiguous,(b.codes,b.sfb,b.counts))):
            return fall("Input dtype or contiguity differs")
        if self.backend.mode=="CPU_replay":
            if not all(isinstance(x,np.ndarray) for x in (b.codes,b.sfb,b.counts)):return fall("CPU replay expects host arrays")
            if np.any(b.counts<0) or np.any(b.counts>t) or int(b.counts.sum())!=TOP*t:return fall("Invalid 8-way grouped row counts")
        else:
            stamp=b.origin
            if not isinstance(stamp,tuple) or len(stamp)!=4 or not all(a is c for a,c in zip(stamp,(self._origin,b.codes,b.sfb,b.counts))):
                return fall("Unbound grouped producer or replaced planned tensors")
            if not all(getattr(x,"is_cuda",False) and x.device==b.codes.device for x in (b.codes,b.sfb,b.counts)):
                return fall("Grouped tensors are on a different device")
            if b.codes.device.index!=self.backend.gpu_index:return fall("Operands differ from the loaded device")
        tactic,bucket,_=self.backend.policy[t]
        if strict:
            if self.book and self.book.match(self.seal,tactic,b):
                return Decision(STRUCTURAL,"raw_fused",tactic,bucket,"All active expert subproblems match certified roles and operands")
            return fall("Exact expert composition not established for this input")
        return Decision(EMPIRICAL,"raw_fused",tactic,bucket,"Bound Qwen service configuration and measured within-arm tactic policy")

    def run(self,b,*,strict=True):
        d=self.decide(b,strict=strict)
        if d.action==REFERENCE:return d,self.reference(b)
        return d,self.fused(b,d.tactic)

    def run_from_input(self,x,topk_ids,original_from_input,*,a1q_scale=None,strict=True,
                       activation=("silu",1.0,-1.0),first_expert=0,global_experts=E,router_weight_on_input=False):
        """For caller-supplied IDs. Check their actual domain before sending them into the original grouped planner.
        The outer callback owns all original semantics, including its destination.
        Returns (decision, (q2,s2), dest) for a prepared W13 call, or the same triple from the original provider.
        original_from_input closes over request metadata and returns ((q2,s2), dest) on the original path.
        """
        def original(reason):
            result,dest=original_from_input(x,topk_ids,a1q_scale)
            return Decision(REFERENCE,REFERENCE,None,None,reason),result,dest
        if self.error or self.seal is None:return original(self.error or "Original weight binding missing")
        if not 1<=len(x)<=256:return original("Scheduler token count outside calibrated serving envelope 1..256")
        if activation!=("silu",1.0,-1.0) or first_expert!=0 or global_experts!=E or router_weight_on_input:
            return original("Activation, routing weights or expert ownership outside bound contract")
        if self._prepare is None:return original("Original grouped planner was not attached at load time")
        if getattr(topk_ids,"shape",None) is None or shape(topk_ids)!=(len(x),TOP) or type_name(topk_ids) not in ("int32","int64"):
            return original("External IDs must have eight integer expert indices per token")
        ids=topk_ids if isinstance(topk_ids,np.ndarray) else topk_ids.detach().cpu().numpy()
        if np.any(ids<0) or np.any(ids>=E) or np.any(np.diff(np.sort(ids,axis=1),axis=1)==0):
            return original("External IDs outside the Qwen top-k domain")
        try:
            batch=self.prepare_with_author(x,topk_ids,a1q_scale)
        except ValueError as exc:
            return original(str(exc))
        decision,result=self.run(batch,strict=strict)
        return decision,result,batch.destination


def load_torch_backend(candidate,previous,*,revision,device,tp,ep_offset,eager,serving_settings):
    """For a fresh or already identically bound process. Read real runtime and the installed SM120 module."""
    try:
        return _bind_torch_runtime(candidate,previous,revision,device,tp,ep_offset,eager,serving_settings)
    except (ImportError,OSError,ValueError,TypeError,AttributeError,RuntimeError) as exc:
        return Backend({}, {}, "live",str(exc))


def _bind_torch_runtime(candidate,previous,revision,device,tp,ep_offset,eager,serving_settings):
    import importlib
    import torch
    import vllm
    import paired_nvfp4_kernels as published
    device=torch.device(f"cuda:{device}" if isinstance(device,int) else device)
    if device.type!="cuda" or not torch.cuda.is_available():return Backend({}, {},"live","Original CUDA device unavailable")
    prop=torch.cuda.get_device_properties(device)
    if (prop.major,prop.minor)!=(12,0) or not published.is_available():
        return Backend({},{},"live","Original SM120 backend unavailable")
    stock=Path(importlib.import_module("paired_nvfp4_kernels._C_sm120").__file__).resolve()
    env={"device":prop.name,"capability":(prop.major,prop.minor),"torch":str(torch.__version__),"vllm":str(vllm.__version__),
         "public_operator":published.__version__,"tp":tp,"ep_offset":ep_offset,"eager":eager,
         "device_index":torch.cuda.current_device() if torch.device(device).index is None else torch.device(device).index}
    env.update({k:serving_settings.get(k) for k in SERVING_KEYS})
    context=load_backend(candidate,stock,previous,environment=env,model_revision=revision)
    if context.error:return context
    target=Path(candidate).resolve()
    if hasattr(torch.ops.sparse_gate_quant,"run") and str(target) not in torch.ops.loaded_libraries:
        return Backend({},{},"live","An unbound candidate operator already owns this registration")
    torch.ops.load_library(str(target))
    return context


def torch_fused_factory(device):
    """Freeze verified original FP32s and use the same checked 32/32 arrays to create the actual GPU operands."""
    import torch
    def build(q,s,alpha,g):
        def upload(a):return torch.from_numpy(np.ascontiguousarray(a)).to(device=device,copy=True)
        operands=torch.ops.paired_nvfp4.compress(upload(q),upload(s),H)
        pair,down_g=upload(alpha),upload(g)
        def run(batch,tactic):
            return torch.ops.sparse_gate_quant.run(*operands,batch.codes,batch.sfb,pair,batch.counts,down_g,
                2*N,H,tactic,batch.activation,batch.beta,batch.linear_beta)
        return run
    return build


def torch_author_preparer(input_global_scale,device):
    """Attach at load time in the original single-GPU Qwen router, after top-k selection."""
    import torch
    g=torch.from_numpy(np.ascontiguousarray(input_global_scale)).to(device=device,copy=True)
    ops=torch.ops.paired_nvfp4
    def prepare(x,topk_ids,a1q_scale=None):
        t=len(x)
        if tuple(topk_ids.shape)!=(t,TOP) or topk_ids.dtype not in (torch.int32,torch.int64):
            raise ValueError("Expected Qwen's eight routed experts per token")
        if not x.is_cuda or x.device!=g.device or topk_ids.device!=x.device:raise ValueError("Input device differs from the loaded layer")
        width=H//2 if x.dtype==torch.uint8 else H
        if tuple(x.shape)!=(t,width):raise ValueError("Invalid input width for bound activation representation")
        if x.dtype==torch.uint8 and (a1q_scale is None or a1q_scale.device!=x.device or
                tuple(a1q_scale.shape)!=(t,H//32) or a1q_scale.element_size()!=1):
            raise ValueError("Expected the author's row-major per-token activation G32 tensor")
        if x.dtype not in (torch.uint8,torch.bfloat16):raise ValueError("Unsupported original activation representation")
        counts,dest,src,route=ops.dispatch_plan(topk_ids.to(torch.int32).contiguous(),0,E,t)
        if x.dtype==torch.uint8 and a1q_scale is not None:
            q,s=ops.scatter_fp4_planned(x.contiguous(),a1q_scale.contiguous(),src,counts,t)
        elif x.dtype==torch.bfloat16:
            q,s=ops.scatter_quant_act_planned(x.contiguous(),src,route,None,g,counts,t)
        else:
            raise ValueError("Unsupported original activation representation")
        return q,s,counts,t,dest
    return prepare


def torch_split_reference(gate,up,down_g,device,*,backend):
    """Use original source rows/globals, independent of candidate interleave or supplied candidate alpha."""
    import torch
    import paired_nvfp4_kernels as published
    ops=torch.ops.paired_nvfp4
    def upload(a):return torch.from_numpy(np.ascontiguousarray(a)).to(device=device,copy=True)
    def bind(branch):
        q,s,g=branch
        return ops.compress(upload(q),upload(s),H),upload(g.reshape(-1)).reciprocal()
    gate_pack,ga=bind(gate);up_pack,ua=bind(up);g=upload(down_g)
    def run(b):
        cap=b.codes.shape[1]
        lo=torch.empty((E,cap,N),device=device,dtype=torch.bfloat16);hi=torch.empty_like(lo)
        # Match the original split control recorded for each production tile. Outside the
        # registered policy the published split path uses its normal tactic suggestion.
        tactic=((2,3)[backend.policy[cap][0]],1,1) if cap in backend.policy else published.suggest_tactic(cap)
        ops.group_mm(lo,*gate_pack,b.codes,b.sfb,ga,b.counts,N,H,*tactic)
        ops.group_mm(hi,*up_pack,b.codes,b.sfb,ua,b.counts,N,H,*tactic)
        return ops.silu_mul_quant_act(torch.cat((lo,hi),dim=-1),g,b.counts,H,False,b.activation,b.beta,b.linear_beta)
    return run


def load_qwen_layer(backend,*,layer,gate,up,q_physical,sf_physical,alpha,a1_g,a2_g,device,
                    original_split,book=None):
    """Bind the original planner and freeze native operands for a Qwen W13 service-layer installation.
    original_split is the independent original grouped path (torch_split_reference for this checkpoint).
    Leave it installed even when a layer or environment is outside the candidate contract.
    """
    if backend.error:return LayerRouter(backend,original_split)
    prepare=torch_author_preparer(a1_g,device)
    return LayerRouter.load(backend,original_split,torch_fused_factory(device),layer=layer,gate=gate,up=up,
                            q_physical=q_physical,sf_physical=sf_physical,alpha=alpha,a1_g=a1_g,a2_g=a2_g,
                            prepare=prepare,book=book)

