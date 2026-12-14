"""GPT-2-specific SP/muP AdamW/Muon adapters, with explicit Linear geometry.

Conv1D -> Linear transposes storage, retaining fused QKV as ONE [3d,d] matrix.
muP uses the GPT-2 reference at base_width128: hidden std/sqrt(m), constant
embedding/readout std, MuReadout forward1/m. No implicit rescaling on restore.
"""
from dataclasses import asdict,replace
from functools import lru_cache
from pathlib import Path
import hashlib,importlib.metadata,math
import torch
from torch import nn
import mup
from mup import MuReadout,set_base_shapes
import muon_upstream as gpt2_muon_vendor
if 'GPT2ProjectLM' not in globals():
    from gpt2_project import (GPT2ProjectLM,GPT2ProjectConfig,build_gpt2_sp_model,
        gpt2_adamw_groups,gpt2_expected_parameters,gpt2_dependency_provenance,Conv1D)

GPT2_SCHEMES=('sp_adamw','mup_adamw','mup_muon')
EXTENSION_SCHEMES=(*GPT2_SCHEMES,'sp_muon')
MUP_SCHEMES=('mup_adamw','mup_muon')
MUON_SCHEMES=('mup_muon','sp_muon')
GPT2_MUON_SHA='2479665a90124f62e4df557816665851ca317e42fcfda2af1da02c1f44ab5f3d'
MUP_SOURCE_HASHES={
    'layer.py':'82e4b2f7cdacd5dcf61bd41d21f73cbedbf77a178e7b56f761d668b3194b335f',
    'shape.py':'2a936983caa9ab27c4e1136e367ad1a845f7a925602ccf34d28b92326f21c5b0',
    'init.py':'802fa1523b04815a3766105aef36f8f6f39ddea00f29f6be50c00539748a80d6',
    'optim.py':'a93cca1979daaf299a0a89e6046aa365a41fa3a04de731d888851cfad6b5405e'}


def gpt2_optimizer_provenance():
    assert importlib.metadata.version('mup')=='1.0.0'
    actual=hashlib.sha256(Path(gpt2_muon_vendor.__file__).read_bytes()).hexdigest()
    assert actual==GPT2_MUON_SHA
    base=Path(mup.__file__).parent
    hashes={n:hashlib.sha256((base/n).read_bytes()).hexdigest() for n in MUP_SOURCE_HASHES}
    assert hashes==MUP_SOURCE_HASHES,'mup source differs from reviewed v1.0.0'
    return {'mup_version':'1.0.0','mup_source_hashes':hashes,
        'muon_commit':'f98f1cacc0263b04290753e32be8d498c1efc806','muon_sha256':actual,
        'muon_ns_dtype':'bf16','muon_ns_steps':5,'qkv_policy':'fused_whole_matrix',
        'hidden_storage':'Linear[out,in]','muon_aspect':'sqrt(out/in), exactly once'}


def gpt2_linearize(model):
    for name,module in list(model.named_modules()):
        if not isinstance(module,Conv1D):continue
        if not name.startswith('backbone.transformer.h.'):
            raise ValueError('Unexpected Conv1D outside hidden blocks: '+name)
        parent_name,field=name.rsplit('.',1);parent=model.get_submodule(parent_name)
        replacement=nn.Linear(module.weight.shape[0],module.weight.shape[1],bias=True,
                              device=module.weight.device,dtype=module.weight.dtype)
        with torch.no_grad():
            replacement.weight.copy_(module.weight.T);replacement.bias.copy_(module.bias)
        setattr(parent,field,replacement)
    return model


def gpt2_hidden_matrix(name,p):
    return name.startswith('backbone.transformer.h.') and p.ndim==2


@lru_cache(maxsize=16)
def gpt2_reference_shapes(cfg_json,base_width):
    import json
    cfg=GPT2ProjectConfig(**json.loads(cfg_json))
    with torch.random.fork_rng(devices=[]):
        models=[gpt2_linearize(build_gpt2_sp_model(replace(cfg,d_model=w),0,'cpu'))
                for w in [base_width,2*base_width]]
        return tuple({n:p.shape for n,p in m.named_parameters()} for m in models)


def gpt2_attach_shapes(model,base_width):
    import json
    cfg=replace(model.cfg,d_model=base_width)
    base,delta=gpt2_reference_shapes(json.dumps(asdict(cfg),sort_keys=True),base_width)
    set_base_shapes(model,base,delta=delta,rescale_params=False)
    return model


def build_gpt2_scheme(cfg,scheme='mup_adamw',seed=11,base_width=128,device='cpu',initialize_scaling=True):
    if scheme not in EXTENSION_SCHEMES:raise ValueError(scheme)
    if scheme in MUON_SCHEMES and str(device).startswith('cuda'):
        if torch.cuda.get_device_capability(device)[0]<8:raise RuntimeError('Muon requires native BF16: use L4/A100')
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model=gpt2_linearize(build_gpt2_sp_model(cfg,seed,'cpu'))
        m=cfg.d_model/base_width
        if scheme in MUP_SCHEMES:
            old=model.backbone.lm_head
            head=MuReadout(cfg.d_model,cfg.vocab_size,bias=False,output_mult=1.)
            with torch.no_grad():head.weight.copy_(old.weight)
            model.backbone.lm_head=head
            gpt2_attach_shapes(model,base_width)
            if initialize_scaling:
                with torch.no_grad():
                    for name,p in model.named_parameters():
                        if gpt2_hidden_matrix(name,p):p.mul_(m**-.5)
    model=model.to(device)
    if scheme in MUP_SCHEMES:gpt2_attach_shapes(model,base_width)
    model.parametrization_spec={'family':'gpt2_part1_task18_linear_v1','scheme':scheme,'base_width':base_width,
        'seed':seed,'width_multiplier':m,'hidden_init_multiplier':m**-.5 if scheme in MUP_SCHEMES else 1.,
        'readout_forward_multiplier':1/m if scheme in MUP_SCHEMES else 1.,
        'readout_stored_std':.02,'qkv_policy':'fused_whole_matrix','conv1d_converted_to_linear':True,
        'restore_rescales_saved_weights':False}
    return model


def build_gpt2_optimizer(model,adam_lr=9e-4,muon_lr=.02,weight_decay=0.,
                         betas=(.9,.999),eps=1e-8,fused_adamw=False):
    scheme=model.parametrization_spec['scheme']
    if adam_lr<=0 or muon_lr<=0 or weight_decay<0:raise ValueError('Invalid optimizer hyperparameters')
    if scheme in ['sp_adamw','mup_adamw']:
        impl=torch.optim.AdamW if scheme=='sp_adamw' else mup.MuAdamW
        kwargs={'fused':True} if fused_adamw else {'foreach':False}
        opt=impl(gpt2_adamw_groups(model,weight_decay),lr=adam_lr,
                 betas=tuple(betas),eps=eps,**kwargs)
    else:
        assert not fused_adamw,'The pinned mixed Muon/AuxAdam implementation is not fused AdamW'
        hidden={};readout=[];aux=[];rho=adam_lr*weight_decay
        for name,p in model.named_parameters():
            if gpt2_hidden_matrix(name,p):
                correction=min(1.,p.shape[0]/p.shape[1])**.5
                hidden.setdefault(correction,[]).append(p)
            elif name=='backbone.lm_head.weight':readout.append(p)
            else:aux.append(p)
        groups=[dict(params=params,lr=muon_lr*c,weight_decay=rho/(muon_lr*c),momentum=.95,use_muon=True)
                for c,params in sorted(hidden.items(),reverse=True)]
        groups.extend([dict(params=readout,lr=adam_lr,weight_decay=weight_decay,betas=tuple(betas),eps=eps,use_muon=False),
                       dict(params=aux,lr=adam_lr,weight_decay=0.,betas=tuple(betas),eps=eps,use_muon=False)])
        opt=gpt2_muon_vendor.SingleDeviceMuonWithAuxAdam(groups)
    ids=[id(p) for g in opt.param_groups for p in g['params']]
    assert len(ids)==len(set(ids))==len(list(model.parameters()))
    return opt


def audit_gpt2_scheme(model,opt,adam_lr=9e-4,muon_lr=.02,weight_decay=0.,
                      check_init=True,betas=(.9,.999),eps=1e-8,lr_multiplier=1.):
    spec=model.parametrization_spec;scheme=spec['scheme'];m=spec['width_multiplier']
    assert not any(isinstance(v,Conv1D) for v in model.modules())
    assert sum(p.numel() for p in model.parameters())==gpt2_expected_parameters(model.cfg)
    by_id={id(p):g for g in opt.param_groups for p in g['params']}
    embedding_ids={id(model.backbone.transformer.wte.weight),id(model.backbone.transformer.wpe.weight)}
    rows=[]
    for name,p in model.named_parameters():
        hidden=gpt2_hidden_matrix(name,p);group=by_id[id(p)]
        decay=0. if p.ndim<2 or id(p) in embedding_ids else weight_decay
        correction=1.;aspect=1.
        uses_muon=scheme in MUON_SCHEMES and hidden
        if uses_muon:
            ratio=p.shape[0]/p.shape[1];correction=min(1.,ratio)**.5;aspect=ratio**.5
            lr=muon_lr*correction;wd=adam_lr*weight_decay/lr
            assert group['use_muon'] and math.isclose(correction*max(1.,ratio)**.5,aspect)
        else:
            lr=adam_lr/(m if scheme=='mup_adamw' and hidden else 1.)
            wd=decay*(m if scheme=='mup_adamw' and hidden else 1.)
            if scheme in MUON_SCHEMES:assert not group['use_muon']
        assert math.isclose(group['lr'],lr*lr_multiplier,rel_tol=1e-10,abs_tol=1e-15),name
        assert math.isclose(group['weight_decay'],wd,rel_tol=1e-12,abs_tol=1e-15),name
        if scheme in MUP_SCHEMES:
            assert p.infshape.ninf()==(2 if hidden else 1),name
            assert math.isclose(p.infshape.width_mult(),m),name
        if not uses_muon:
            assert tuple(group['betas'])==tuple(betas) and group['eps']==eps,name
        if check_init and p.ndim==1:
            is_ln_weight=name.endswith('.weight') and any(t in name for t in ['.ln_1.','.ln_2.','.ln_f.'])
            assert torch.equal(p.detach(),torch.full_like(p,1. if is_ln_weight else 0.)),name
        expected_std=None
        if p.ndim==2:
            expected_std=.02/math.sqrt(2*model.cfg.n_layers) if name.endswith('.c_proj.weight') else .02
            if hidden and scheme in MUP_SCHEMES:expected_std*=m**-.5
            if check_init:assert abs(float(p.detach().std(unbiased=False))/expected_std-1)<.12,name
        rows.append({'name':name,'shape':list(p.shape),'role':'hidden_matrix' if hidden else name.rsplit('.',1)[0],
            'optimizer':'Muon' if uses_muon else 'AdamW','lr':lr,'weight_decay':wd,
            'lr_times_decay':lr*wd,'width_multiplier':m,'expected_initial_std':expected_std,
            'muon_aspect_factor':aspect if uses_muon else None,
            'muon_group_lr_correction':correction if uses_muon else None})
    return rows
