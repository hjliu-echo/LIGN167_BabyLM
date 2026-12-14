"""Scoped implementation acceptance; distinct from hyperparameter tuning."""
from dataclasses import dataclass,asdict,replace
from pathlib import Path
import csv,gc,json,math,time
import numpy as np
import torch
from gpt2_project import build_gpt2_sp_model,gpt2_token_loss_sum
from gpt2_part1_adapters import (GPT2_SCHEMES,build_gpt2_scheme,build_gpt2_optimizer,
    audit_gpt2_scheme,gpt2_attach_shapes,gpt2_linearize,gpt2_optimizer_provenance,
    gpt2_muon_vendor)
from full_strict_small_assets import verify_full_strict_small
from full_strict_small_pilot import Full14Data,full14_attention,full14_configure_runtime,full14_release
from gpt2_sp_baseline import baseline_json,baseline_hash
from part1_pilot import canonical,model_config,validate_config


@dataclass(frozen=True)
class ImplementationConfig:
    widths:tuple=(128,256,512,768)
    seeds:tuple=(11,22)
    steps:int=8
    diagnostic_sequences:int=2
    diagnostic_length:int=32
    diagnostic_adam_lr:float=3e-4
    diagnostic_muon_lr:float=.02
    # A deliberately broad empirical band, not an infinite-width theorem.
    minimum_width_ratio:float=.25
    maximum_width_ratio:float=4.
    readout_init_relative_tolerance:float=.15


def identity(data,outer):
    hashes=json.loads((data.root/'file_hashes.json').read_text())
    return {'asset_id':data.report['asset_id'],'bundle_sha256':outer['bundle_sha256'],
        'file_manifest_sha256':outer['file_manifest_sha256'],
        'tokenizer_sha256':outer['tokenizer_sha256'],
        'schedules_sha256':hashes['schedules.npz'],
        'observations_sha256':hashes['observations.npz']}


def free():
    gc.collect();full14_release()


def reference_check(mc,device,base_width,x,y):
    mc=replace(mc,d_model=base_width)
    a=build_gpt2_scheme(mc,'sp_adamw',11,base_width,device)
    b=build_gpt2_scheme(mc,'mup_adamw',11,base_width,device)
    initial=max(float((a.state_dict()[n]-p).abs().max()) for n,p in b.state_dict().items())
    opts=[build_gpt2_optimizer(m,3e-4,.02,0.,betas=(.9,.999)) for m in (a,b)]
    with torch.no_grad(),full14_attention('math'):
        a.eval();b.eval();forward=float((a(x)-b(x)).abs().max())
    for m,opt in zip((a,b),opts):
        m.train();opt.zero_grad(set_to_none=True)
        with full14_attention('math'):
            loss,n=gpt2_token_loss_sum(m(x),y);(loss/n).backward()
        opt.step()
    error=max(float((a.state_dict()[n]-p).abs().max()) for n,p in b.state_dict().items())
    before={n:p.detach().cpu().clone() for n,p in b.named_parameters()}
    for _ in range(2):gpt2_attach_shapes(b,base_width)
    assert all(torch.equal(before[n],p.detach().cpu()) for n,p in b.named_parameters())
    assert initial==0 and forward<1e-5 and error<1e-6
    return {'status':'PASS','width':base_width,'initial_parameter_error':initial,
        'forward_max_error':forward,'one_update_parameter_error':error,
        'repeated_shape_attachment_did_not_rescale':True}


def conversion_check(mc,device,x,y):
    a=build_gpt2_sp_model(mc,11,device).eval()
    b=gpt2_linearize(build_gpt2_sp_model(mc,11,device)).eval()
    x,y=x[:1,:16],y[:1,:16]
    with full14_attention('math'):
        za,zb=a(x),b(x);error=float((za-zb).detach().abs().max())
        (gpt2_token_loss_sum(za,y)[0]/y.numel()).backward()
        (gpt2_token_loss_sum(zb,y)[0]/y.numel()).backward()
    err=ref=0.;other=dict(b.named_parameters())
    for name,p in a.named_parameters():
        g=p.grad.T if name.startswith('backbone.transformer.h.') and p.ndim==2 else p.grad
        err+=float((g.double()-other[name].grad.double()).square().sum())
        ref+=float(g.double().square().sum())
    relative=math.sqrt(err/ref);assert error<1e-4 and relative<1e-4
    return {'status':'PASS','parameters':sum(p.numel() for p in a.parameters()),
        'forward_max_error':error,'gradient_relative_l2_error':relative,'input_shape':list(x.shape)}


def geometry_check(device):
    rows=[]
    for name,shape in [('qkv',(192,64)),('attn_out',(64,64)),('mlp_up',(256,64)),('mlp_down',(64,256))]:
        grad=torch.randn(shape,generator=torch.Generator().manual_seed(123)).to(device)
        p=torch.nn.Parameter(torch.zeros(shape,device=device));ratio=shape[0]/shape[1]
        correction=min(1.,ratio)**.5
        opt=gpt2_muon_vendor.SingleDeviceMuonWithAuxAdam([
            dict(params=[p],lr=.02*correction,momentum=.95,weight_decay=0.,use_muon=True)])
        p.grad=grad.clone();buf=torch.zeros_like(grad);buf.lerp_(grad,.05)
        raw=gpt2_muon_vendor.zeropower_via_newtonschulz5(grad.lerp(buf,.95),5)
        rounded=raw.clone();rounded*=max(1.,ratio)**.5
        expected=-.02*correction*rounded.float();opt.step()
        error=float((p-expected).abs().max());assert error<2e-7
        rows.append({'matrix':name,'shape':list(shape),'adapter_lr_factor':correction,
            'upstream_factor':max(1.,ratio)**.5,'combined_factor':ratio**.5,
            'rounded_reference_error':error})
    return rows


def auxiliary_adam_check(device):
    a=torch.nn.Parameter(torch.randn(64,32,device=device)*.02);b=torch.nn.Parameter(a.detach().clone())
    oa=gpt2_muon_vendor.SingleDeviceMuonWithAuxAdam([
        dict(params=[a],lr=.0009,betas=(.9,.999),eps=1e-8,weight_decay=0.,use_muon=False)])
    ob=torch.optim.AdamW([b],lr=.0009,betas=(.9,.999),eps=1e-8,weight_decay=0.,foreach=False)
    for step in range(1,5):
        grad=torch.arange(a.numel(),device=device).reshape_as(a).float().sin()/step
        a.grad=grad.clone();b.grad=grad.clone();oa.step();ob.step()
    error=float((a-b).detach().abs().max());assert error<2e-7
    return {'status':'PASS','betas':[.9,.999],'steps':4,'parameter_max_error':error}


@torch.no_grad()
def snapshot(model,x):
    model.eval();values={};handles=[];last=model.cfg.n_layers-1
    names={'token_embed':'backbone.transformer.wte','block0':'backbone.transformer.h.0',
        'block_last':f'backbone.transformer.h.{last}','final_ln':'backbone.transformer.ln_f',
        'readout':'backbone.lm_head'}
    for key,name in names.items():
        def capture(module,args,out,key=key):
            values[key]=(out[0] if isinstance(out,tuple) else out).detach().float().clone()
        handles.append(model.get_submodule(name).register_forward_hook(capture))
    def qk(module,args,out):
        q,k,_=out.split(model.cfg.d_model,dim=-1);b,t,_=q.shape;h=model.cfg.d_model//64
        q=q.reshape(b,t,h,64).transpose(1,2);k=k.reshape(b,t,h,64).transpose(1,2)
        values['qk_logits']=(q@k.transpose(-2,-1)/8).float()
    handles.append(model.get_submodule('backbone.transformer.h.0.attn.c_attn').register_forward_hook(qk))
    try:
        with full14_attention('math'):model(x)
    finally:
        for handle in handles:handle.remove()
    return values


def rms(t):return float(t.square().mean().sqrt())


@torch.no_grad()
def centered_target_logits(model,x,y):
    with full14_attention('math'):z=model(x).float()
    return z.gather(-1,y[...,None]).squeeze(-1)-z.mean(-1)


def coordinate_run(mc,scheme,width,seed,device,cfg,x,y,obs):
    model=build_gpt2_scheme(replace(mc,d_model=width),scheme,seed,128,device)
    opt=build_gpt2_optimizer(model,cfg.diagnostic_adam_lr,cfg.diagnostic_muon_lr,0.)
    audit=audit_gpt2_scheme(model,opt,cfg.diagnostic_adam_lr,cfg.diagnostic_muon_lr,0.)
    initial=snapshot(model,obs);previous=initial
    initial_target=centered_target_logits(model,x,y);rows=[];updates=[]
    for step in range(cfg.steps+1):
        current=initial if step==0 else snapshot(model,obs)
        for name,value in current.items():
            assert bool(torch.isfinite(value).all())
            rows.append({'scheme':scheme,'width':width,'seed':seed,'step':step,'module':name,
                'activation_rms':rms(value),'change_from_init_rms':rms(value-initial[name]),
                'change_from_previous_rms':0. if step==0 else rms(value-previous[name])})
        if step==cfg.steps:break
        previous=current;model.train();opt.zero_grad(set_to_none=True)
        with full14_attention('math'):
            loss,n=gpt2_token_loss_sum(model(x),y);(loss/n).backward()
        assert all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.parameters())
        opt.step();updates.append({'scheme':scheme,'width':width,'seed':seed,'step':step+1,'nll':float(loss/n)})
    target_change=rms(centered_target_logits(model,x,y)-initial_target)
    print('Task18 coordinates',scheme,width,seed,'target change',round(target_change,4),flush=True)
    return rows,updates,audit,{'scheme':scheme,'width':width,'seed':seed,'centered_target_change_rms':target_change}


def scale_review(rows,targets,cfg):
    tests=[];lo,hi=min(cfg.widths),max(cfg.widths)
    for scheme in ('mup_adamw','mup_muon'):
        for module in ('token_embed','block0','block_last','qk_logits'):
            metrics=['activation_rms']+(['change_from_init_rms'] if module.startswith('block') else [])
            for metric in metrics:
                means=[np.mean([r[metric] for r in rows if r['scheme']==scheme and r['module']==module
                    and r['width']==width and r['step']==cfg.steps]) for width in (lo,hi)]
                ratio=float(means[1]/max(means[0],1e-30))
                tests.append({'scheme':scheme,'module':module,'metric':metric,'wide_to_base_ratio':ratio,
                    'pass':cfg.minimum_width_ratio<=ratio<=cfg.maximum_width_ratio})
        values=[np.mean([r['centered_target_change_rms'] for r in targets
                        if r['scheme']==scheme and r['width']==w]) for w in (lo,hi)]
        ratio=float(values[1]/max(values[0],1e-30))
        tests.append({'scheme':scheme,'module':'trained_targets','metric':'centered_logit_change',
            'wide_to_base_ratio':ratio,'pass':cfg.minimum_width_ratio<=ratio<=cfg.maximum_width_ratio})
        base=np.mean([r['activation_rms'] for r in rows if r['scheme']==scheme and r['module']=='readout'
                      and r['width']==lo and r['step']==0])
        for w in cfg.widths:
            actual=np.mean([r['activation_rms'] for r in rows if r['scheme']==scheme and r['module']=='readout'
                            and r['width']==w and r['step']==0])
            expected=base*math.sqrt(lo/w);relative=float(abs(actual/expected-1))
            tests.append({'scheme':scheme,'module':'initial_readout','width':w,
                'relative_error_from_inverse_sqrt_width':relative,'pass':relative<cfg.readout_init_relative_tolerance})
    return {'status':'PASS_SCOPED' if all(r['pass'] for r in tests) else 'REQUIRED',
        'empirical_ratio_band':[cfg.minimum_width_ratio,cfg.maximum_width_ratio],
        'interpretation':'Short FP32 coordinate diagnostics; no claim of optimal LR or infinite-width convergence.',
        'readout_rule':'Initial dense-vocabulary logits scale as width^-1/2; trained-target changes are checked separately.',
        'tests':tests}


def plot_coordinates(rows,path):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(13,7))
    for ax,module in zip(axes.flat,['token_embed','block0','block_last','qk_logits','final_ln','readout']):
        for scheme in GPT2_SCHEMES:
            ww=sorted({r['width'] for r in rows});last=max(r['step'] for r in rows)
            yy=[np.mean([r['change_from_init_rms'] for r in rows if r['scheme']==scheme
                and r['width']==w and r['module']==module and r['step']==last]) for w in ww]
            ax.plot(ww,yy,'o-',label=scheme)
        ax.set(title=module,xlabel='Width',ylabel='Feature change RMS');ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=7);fig.suptitle('FP32 coordinate changes; no clipping; full-vocabulary mean')
    fig.tight_layout();fig.savefig(path,dpi=140);plt.close(fig)


def run_implementation_checks(project_root,asset_root,outer,local_root,cfg,run_tag,
                              code_hashes,diagnostics=ImplementationConfig()):
    full14_configure_runtime(cfg);verify_full_strict_small(asset_root)
    data=Full14Data(asset_root);validate_config(cfg,data);mc=model_config(cfg,data)
    if not cfg.verification_only:
        assert diagnostics==ImplementationConfig(),'Production diagnostic scope must stay frozen'
    fp=canonical({'phase':'task18_implementation_checks','config':asdict(cfg),'diagnostics':asdict(diagnostics),
        'asset_identity':identity(data,outer),'code_hashes':code_hashes,
        'optimizer_provenance':gpt2_optimizer_provenance(),'torch':str(torch.__version__),
        'cuda_build':torch.version.cuda,'gpu':torch.cuda.get_device_name(0) if cfg.device=='cuda' else None})
    fp['sha256']=baseline_hash(fp)
    output=Path(project_root)/'runs/part1_task18_v1/implementation_checks'/run_tag
    assert Path(run_tag).name==run_tag;output.mkdir(parents=True,exist_ok=True)
    meta=output/'fingerprint.json';summary_path=output/'implementation_summary.json'
    if meta.exists():assert json.loads(meta.read_text())==fp,'Changed check settings; use a new tag'
    if summary_path.exists():
        summary=json.loads(summary_path.read_text());assert summary['fingerprint']==fp
        if summary['status']=='IMPLEMENTATION_CHECKS_PASS':return summary,output
    baseline_json(meta,fp);started=time.perf_counter();device=torch.device(cfg.device)
    x,y,_,_=data.train_batch(0,'mix');d=diagnostics
    x=x[:d.diagnostic_sequences,:d.diagnostic_length].to(device)
    y=y[:d.diagnostic_sequences,:d.diagnostic_length].to(device)
    obs=torch.from_numpy(data.validation['A'][0][:d.diagnostic_sequences,:d.diagnostic_length].copy().astype(np.int64)).to(device)
    try:
        reference=reference_check(mc,device,cfg.base_width,x,y);free()
        conversion=conversion_check(mc,device,x,y);free()
        geometry=geometry_check(device);aux=auxiliary_adam_check(device);free()
        rows=[];updates=[];audits=[];targets=[]
        for scheme in GPT2_SCHEMES:
            for seed in d.seeds:
                for width in d.widths:
                    rr,uu,aa,target=coordinate_run(mc,scheme,width,seed,device,d,x,y,obs)
                    rows.extend(rr);updates.extend(uu);targets.append(target)
                    audits.extend(dict(r,scheme=scheme,width=width,seed=seed) for r in aa);free()
            baseline_json(output/'coordinate_updates.json',updates)
        with (output/'coordinate_metrics.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        baseline_json(output/'parameter_audit.json',audits);baseline_json(output/'trained_target_diagnostics.json',targets)
        review=scale_review(rows,targets,d);baseline_json(output/'scale_review.json',review)
        plot_coordinates(rows,output/'coordinate_feature_changes.png')
        result={'status':'IMPLEMENTATION_CHECKS_PASS' if review['status']=='PASS_SCOPED' else 'SCALE_REVIEW_REQUIRED',
            'fingerprint':fp,'reference_equivalence':reference,'conv1d_linear_equivalence':conversion,
            'muon_geometry':geometry,'auxiliary_adam':aux,'scale_review':review['status'],
            'production_global_batch_checks_pending':True,'verification_only':cfg.verification_only,
            'wall_seconds':time.perf_counter()-started,'ready_for_tuning':False,'ready_for_formal':False,
            'confirmation_evaluated':False}
        baseline_json(summary_path,result)
        assert result['status']=='IMPLEMENTATION_CHECKS_PASS','Inspect scale_review.json before proceeding'
        return result,output
    except Exception as error:
        baseline_json(output/'failure.json',{'type':type(error).__name__,'message':str(error)});raise


def summarize_stage(project_root,checks_root,summaries,run_tag):
    checks=json.loads((Path(checks_root)/'implementation_summary.json').read_text())
    assert len(summaries)==3 and {r['scheme'] for r in summaries}==set(GPT2_SCHEMES)
    assert checks['status']=='IMPLEMENTATION_CHECKS_PASS'
    health={}
    for r in summaries:
        assert r['status']=='PASS' and r['validation_nll_decreased'],'Pilot must show decreasing dev NLL'
        assert r['fingerprint']['implementation_check_sha256']==__import__('gpt2_gpu_pilot').digest_file(Path(checks_root)/'implementation_summary.json')
        root=Path(project_root)/'runs/part1_task18_v1/pilot'/r['run_name']
        health[r['scheme']]=json.loads((root/'checks.json').read_text());assert health[r['scheme']]['status']=='PASS'
    result={'status':'TASK18_PASS','scale_review':checks['scale_review'],'ready_for_tuning':True,
        'ready_for_formal':False,'next_stage':'19: bounded learning-rate calibration; then freeze protocol',
        'verification_only':any(r['verification_only'] for r in summaries),
        'confirmation_evaluated':False,'formal_training_started':False,
        'asset_id':summaries[0]['asset_id'],'pilots':summaries,'production_checks':health}
    if result['verification_only']:result.update(status='LOCAL_VERIFICATION_ONLY',ready_for_tuning=False)
    path=Path(project_root)/'runs/part1_task18_v1'/f'stage18_{run_tag}.json';baseline_json(path,result)
    return result
