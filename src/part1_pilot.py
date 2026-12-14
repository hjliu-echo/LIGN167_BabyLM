"""Task18: shared data/update loop, mixed-optimizer checkpoints and short pilots."""
from dataclasses import dataclass,asdict,replace
from pathlib import Path
import json,math,time,random,shutil,gc
import numpy as np
import torch

from full_strict_small_pilot import (Full14Config,Full14Data,full14_configure_runtime,
    full14_attention,full14_schedule,full14_update,full14_validation,full14_release)
from full_strict_small_assets import verify_full_strict_small
from gpt2_project import GPT2ProjectConfig,gpt2_token_loss_sum,gpt2_expected_parameters
from gpt2_gpu_pilot import amp_context,synchronize,rng_state,restore_rng,digest_file,sync_file
from gpt2_sp_baseline import (baseline_json,baseline_jsonl,baseline_hash,SPMonitorAssets,baseline_monitor)
from evaluate_gpt2_pilot import check_scorers,state_digest
from gpt2_part1_adapters import (GPT2_SCHEMES,EXTENSION_SCHEMES,MUP_SCHEMES,MUON_SCHEMES,build_gpt2_scheme,build_gpt2_optimizer,
    audit_gpt2_scheme,gpt2_attach_shapes,gpt2_optimizer_provenance)


@dataclass(frozen=True)
class Part1PilotConfig(Full14Config):
    scheme:str='mup_adamw'
    learning_rate:float=9e-4
    muon_lr:float=.02
    base_width:int=128
    adam_betas:tuple=(.9,.999)
    adam_eps:float=1e-8
    runtime_seed:int=404
    dropout:float=0.
    embedding_dropout:float=0.
    attention_dropout:float=0.
    cosine_end_fraction:float=1.0
    muon_peak_shrink:float=0.0


def canonical(value):
    return json.loads(json.dumps(value,sort_keys=True))


def config_for_scheme(scheme,**overrides):
    assert scheme in EXTENSION_SCHEMES
    return Part1PilotConfig(**dict({'scheme':scheme,'learning_rate':9e-4 if scheme in MUP_SCHEMES else 1.5e-4},**overrides))


def validate_config(cfg,data,*,allowed_widths=(768,),allowed_microbatches=(8,)):
    assert cfg.scheme in EXTENSION_SCHEMES
    assert cfg.context_length==data.context and cfg.global_batch_size==data.global_batch
    assert cfg.micro_batch_size>0 and cfg.global_batch_size%cfg.micro_batch_size==0
    assert cfg.width%64==0 and cfg.base_width%64==0
    assert 0<=cfg.minimum_lr_ratio<=1 and cfg.learning_rate>0 and cfg.muon_lr>0
    assert cfg.order in data.orders and cfg.epochs<=data.orders[cfg.order].shape[0]
    if not cfg.verification_only:
        assert cfg.width in allowed_widths
        assert (cfg.layers,data.cfg['vocab_size'],data.context,data.global_batch)==(12,16384,256,32)
        assert cfg.micro_batch_size in allowed_microbatches and cfg.epochs==5 and cfg.pilot_updates==128
        assert tuple(cfg.adam_betas)==(.9,.999) and cfg.adam_eps==1e-8
        assert cfg.weight_decay==0 and cfg.clip_norm==1 and cfg.precision=='bf16'
        assert cfg.minimum_lr_ratio==.1 and cfg.warmup_ratio==.01
        assert cfg.validation_blocks_per_pool is None and cfg.observation_limit is None


def model_config(cfg,data,width=None):
    ids=data.report['special_token_ids']
    return GPT2ProjectConfig(vocab_size=data.cfg['vocab_size'],context_length=data.context,
        n_layers=cfg.layers,d_model=cfg.width if width is None else width,head_dim=64,
        dropout=cfg.dropout,embedding_dropout=cfg.embedding_dropout,
        attention_dropout=cfg.attention_dropout,bos_token_id=ids['<|bos|>'],eos_token_id=ids['<|eos|>'],pad_token_id=ids['<|pad|>'])


def experiment_lr_factor(step,total,cfg):
    warmup=max(1,math.ceil(total*cfg.warmup_ratio))
    if cfg.cosine_end_fraction==1 or step<warmup:
        return full14_schedule(step,total,cfg)
    finish=round(total*cfg.cosine_end_fraction)
    if not warmup<finish<=total:
        raise ValueError('Cosine end must fall after warmup and within the run.')
    progress=min(1.,(step-warmup)/(finish-warmup))
    return cfg.minimum_lr_ratio+(1-cfg.minimum_lr_ratio)*.5*(1+math.cos(math.pi*progress))


def new_state(cfg,data,policy,total,initialize_scaling=True):
    mc=model_config(cfg,data)
    model=build_gpt2_scheme(mc,cfg.scheme,cfg.init_seed,cfg.base_width,cfg.device,
                            initialize_scaling=initialize_scaling)
    opt=build_gpt2_optimizer(model,cfg.learning_rate,cfg.muon_lr,cfg.weight_decay,
        betas=cfg.adam_betas,eps=cfg.adam_eps,fused_adamw=policy['fused_adamw'])
    audit=audit_gpt2_scheme(model,opt,cfg.learning_rate,cfg.muon_lr,cfg.weight_decay,
                            initialize_scaling,cfg.adam_betas,cfg.adam_eps)
    peaks=[g['lr'] for g in opt.param_groups]
    if cfg.muon_peak_shrink:
        assert cfg.weight_decay==0 and 0<cfg.muon_peak_shrink<1
        assert cfg.scheme in MUON_SCHEMES
        for group,peak in zip(opt.param_groups,peaks):
            if group.get('use_muon',False):
                group['weight_decay']=cfg.muon_peak_shrink/peak
        for entry in audit:
            if entry['optimizer']=='Muon':
                entry['weight_decay']=cfg.muon_peak_shrink/entry['lr']
                entry['lr_times_decay']=cfg.muon_peak_shrink
    scheduler=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:experiment_lr_factor(s,total,cfg))
    random.seed(cfg.runtime_seed);np.random.seed(cfg.runtime_seed);torch.manual_seed(cfg.runtime_seed)
    return {'model':model,'optimizer':opt,'scheduler':scheduler,
        'scaler':torch.amp.GradScaler('cuda',enabled=False),'precision':cfg.precision,
        'step':0,'consumed_tokens':0,'train_seconds':0.,'eval_seconds':0.,'io_seconds':0.,
        'model_config':asdict(mc),'parameter_audit':audit,'peak_lrs':peaks,'horizon':total}


def check_group_lrs(state,cfg):
    factor=experiment_lr_factor(state['step'],state['horizon'],cfg)
    assert state['scheduler'].base_lrs==state['peak_lrs']
    assert state['scheduler'].last_epoch==state['step']
    for group,peak in zip(state['optimizer'].param_groups,state['peak_lrs']):
        assert math.isclose(group['lr'],peak*factor,rel_tol=1e-10,abs_tol=1e-15)
        if cfg.muon_peak_shrink:
            expected=cfg.muon_peak_shrink*factor if group.get('use_muon',False) else 0.0
            assert math.isclose(group['lr']*group['weight_decay'],expected,rel_tol=1e-10,abs_tol=1e-15)
    assert state['scheduler'].get_last_lr()==[g['lr'] for g in state['optimizer'].param_groups]


def update(state,cfg,data,policy):
    check_group_lrs(state,cfg)
    groups=state['optimizer'].param_groups
    before=[g['lr'] for g in groups]
    shrink=[g['lr']*g['weight_decay'] for g in groups]
    row=full14_update(state,cfg,data,policy)
    row['group_lrs_before_step']=before
    row['group_shrink_before_step']=shrink
    row['scheme']=cfg.scheme
    check_group_lrs(state,cfg)
    return row


def save_state(state,path,fingerprint):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    payload={k:state[k] for k in ['step','consumed_tokens','train_seconds','eval_seconds','io_seconds',
                                 'precision','model_config','peak_lrs','horizon']}
    payload.update(model=state['model'].state_dict(),optimizer=state['optimizer'].state_dict(),
        scheduler=state['scheduler'].state_dict(),scaler=state['scaler'].state_dict(),
        rng=rng_state(),fingerprint=fingerprint,parametrization_spec=state['model'].parametrization_spec)
    tmp=path.with_name(path.name+'.tmp');torch.save(payload,tmp);tmp.replace(path)


def restore_state(state,path,fingerprint,cfg):
    saved=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    assert saved['fingerprint']==fingerprint,'Checkpoint identity changed; use a new run name'
    assert saved['parametrization_spec']==state['model'].parametrization_spec
    assert saved['peak_lrs']==state['peak_lrs'] and saved['horizon']==state['horizon']
    assert saved['model_config']==state['model_config'] and saved['precision']==state['precision']
    state['model'].load_state_dict(saved['model']);state['optimizer'].load_state_dict(saved['optimizer'])
    state['scheduler'].load_state_dict(saved['scheduler']);state['scaler'].load_state_dict(saved['scaler'])
    for k in ['step','consumed_tokens','train_seconds','eval_seconds','io_seconds']:state[k]=saved[k]
    if cfg.scheme in MUP_SCHEMES:
        # Shapes are metadata; the loaded trained tensors are never re-initialized.
        gpt2_attach_shapes(state['model'],cfg.base_width)
        assert all(hasattr(p,'infshape') for p in state['model'].parameters())
    restore_rng(saved['rng']);check_group_lrs(state,cfg)


def profile(cfg,data,total):
    if cfg.device=='cpu':
        return {'micro_batch_size':cfg.micro_batch_size,'attention_backend':'math','fused_adamw':False,'benchmarks':[]}
    trials=[];capacity=torch.cuda.get_device_properties(0).total_memory/2**30
    for backend in (['flash','math'] if cfg.prefer_flash else ['math']):
        for fused in ([True,False] if cfg.prefer_fused_adamw and cfg.scheme not in MUON_SCHEMES else [False]):
            policy={'micro_batch_size':cfg.micro_batch_size,'attention_backend':backend,'fused_adamw':fused}
            state=None
            try:
                state=new_state(cfg,data,policy,total);torch.cuda.reset_peak_memory_stats();rows=[]
                for j in range(4):
                    row=update(state,cfg,data,policy)
                    if j:rows.append(row)
                peak=torch.cuda.max_memory_allocated()/2**30
                assert peak<.9*capacity,'Insufficient GPU memory headroom'
                rate=sum(r['target_tokens'] for r in rows)/sum(r['train_seconds'] for r in rows)
                trials.append(dict(policy,status='PASS',peak_gpu_gib=peak,tokens_per_second=rate))
                print('Task18 policy',cfg.scheme,trials[-1],flush=True)
                return dict(policy,benchmarks=trials,gpu=torch.cuda.get_device_name(0))
            except (RuntimeError,AssertionError) as error:
                trials.append(dict(policy,status='UNAVAILABLE',reason=str(error)[:300]))
                print('Task18 policy unavailable',trials[-1],flush=True)
            finally:
                del state;gc.collect();torch.cuda.empty_cache()
    raise RuntimeError('No checked execution policy for fixed microbatch; see policy messages')


def compare_gradients(model,x,y,micro):
    """Exact full update vs accumulated gradients. Checkpoint only the reference to limit memory."""
    model.train();model.zero_grad(set_to_none=True);valid=int((y!=-100).sum())
    assert valid>0
    model.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    try:
        with full14_attention('math'):
            logits=model(x);loss,n=gpt2_token_loss_sum(logits,y);assert n==valid
            (loss/valid).backward()
        ignored_error=0.
        if bool((y==-100).any()):
            with torch.no_grad():
                altered=logits.detach().clone();altered[y==-100]=123.
                other,n2=gpt2_token_loss_sum(altered,y)
                ignored_error=abs(float(other-loss.detach()));assert n2==valid and ignored_error<1e-4
        expected={name:p.grad.detach().cpu().clone() for name,p in model.named_parameters()}
    finally:
        model.backbone.gradient_checkpointing_disable()
    del logits,loss
    if 'altered' in locals():del altered,other
    model.zero_grad(set_to_none=True)
    skipped=0
    for start in range(0,len(x),micro):
        xx,yy=x[start:start+micro],y[start:start+micro]
        if not bool((yy!=-100).any()):skipped+=1;continue
        with full14_attention('math'):
            partial,_=gpt2_token_loss_sum(model(xx),yy);(partial/valid).backward()
    err=ref=0.
    for name,p in model.named_parameters():
        a=expected[name].double();err+=float((p.grad.detach().cpu().double()-a).square().sum());ref+=float(a.square().sum())
    relative=math.sqrt(err/max(ref,1e-30));assert relative<5e-4,(relative,valid)
    model.zero_grad(set_to_none=True)
    return {'relative_l2_error':relative,'valid_targets':valid,'masked_targets':int((y==-100).sum()),
            'sequences':len(x),'microbatch':micro,'skipped_all_padding_micros':skipped,
            'padding_logits_loss_error':ignored_error,'reference_activation_checkpointing':True}


def production_health(cfg,data,policy,total,work,fingerprint):
    device=torch.device(cfg.device);work=Path(work);work.mkdir(parents=True,exist_ok=True)
    state=new_state(cfg,data,policy,total);model=state['model'];result={}
    x,y,_,_=data.train_batch(0,cfg.order);x=x.to(device);y=y.to(device)
    with torch.no_grad(),full14_attention('math'):
        model.eval();a=model(x[:1]);changed=x[:1].clone();changed[:,-3:]=(changed[:,-3:]+1)%data.cfg['vocab_size']
        causal=float((a[:,:-3]-model(changed)[:,:-3]).abs().max())
    assert causal<1e-5
    assert bool(((x[:,1:]==y[:,:-1])|(y[:,:-1]==-100)).all())
    result['causal_max_error']=causal
    result['global_batch_accumulation']=compare_gradients(model,x,y,cfg.micro_batch_size)
    result['masked_tails']={}
    del x,y,a,changed
    for pool,batch_id in [('A',data.a_batches-1),('B',data.a_batches+data.b_batches-1)]:
        cursor=int(np.flatnonzero(data.orders[cfg.order][0]==batch_id)[0])
        x,y,_,_=data.train_batch(cursor,cfg.order)
        result['masked_tails'][pool]=compare_gradients(model,x.to(device),y.to(device),cfg.micro_batch_size)
    # An explicit tiny derived view exercises microbatches with zero labels.
    tx=x[:cfg.micro_batch_size+1].to(device);ty=y[:cfg.micro_batch_size+1].to(device).clone()
    ty[1:]=-100
    result['all_padding_micro_probe']=compare_gradients(model,tx,ty,cfg.micro_batch_size)
    assert result['all_padding_micro_probe']['skipped_all_padding_micros']>=1
    del model,state,x,y,tx,ty;gc.collect();full14_release()
    state=new_state(cfg,data,policy,total)
    for pool,batch_id in [('A',data.a_batches-1),('B',data.a_batches+data.b_batches-1)]:
        state['step']=int(np.flatnonzero(data.orders[cfg.order][0]==batch_id)[0])
        # Jump only in this isolated production-tail probe; match schedule cursor.
        state['scheduler'].last_epoch=state['step']
        factor=full14_schedule(state['step'],total,cfg)
        for g,peak in zip(state['optimizer'].param_groups,state['peak_lrs']):g['lr']=peak*factor
        state['scheduler']._last_lr=[g['lr'] for g in state['optimizer'].param_groups]
        row=update(state,cfg,data,policy)
        assert row['target_tokens']==result['masked_tails'][pool]['valid_targets']
        assert row['attention_backend_used']=='math'
        result['masked_tails'][pool].update(production_valid_targets=row['target_tokens'],
                                           production_backend=row['attention_backend_used'])
    del state;gc.collect();full14_release()
    state=new_state(cfg,data,policy,total)
    for _ in range(2):update(state,cfg,data,policy)
    random.random();np.random.random();torch.rand(3)
    if cfg.device=='cuda':torch.rand(3,device=device)
    path=work/'health_resume.pt';save_state(state,path,fingerprint)
    for _ in range(2):update(state,cfg,data,policy)
    expected={n:p.detach().cpu().clone() for n,p in state['model'].state_dict().items()}
    expected_lrs=[g['lr'] for g in state['optimizer'].param_groups]
    rng_probe=[random.random(),float(np.random.random()),float(torch.rand(()))]
    if cfg.device=='cuda':rng_probe.append(float(torch.rand((),device=device)))
    del state;gc.collect();full14_release()
    state=new_state(cfg,data,policy,total,initialize_scaling=False)
    restore_state(state,path,fingerprint,cfg)
    for _ in range(2):update(state,cfg,data,policy)
    error=max(float((expected[n]-p.detach().cpu()).abs().max()) for n,p in state['model'].state_dict().items())
    actual=[random.random(),float(np.random.random()),float(torch.rand(()))]
    if cfg.device=='cuda':actual.append(float(torch.rand((),device=device)))
    assert error<=1e-6 and actual==rng_probe and expected_lrs==[g['lr'] for g in state['optimizer'].param_groups]
    assets=SPMonitorAssets(data.project_root,data.root)
    result['sentence_scoring']=check_scorers(state['model'],assets.tokenizer,assets.bos,assets.pad,data.context,device)
    result.update(status='PASS',resume_parameter_max_error=error,rng_restored=True,
                  all_group_lr_scaling_restored=True,infshape_restored=cfg.scheme!='sp_adamw',
                  saved_weights_not_rescaled_again=True)
    del state,expected;gc.collect();full14_release();path.unlink(missing_ok=True)
    return result


def run_pilot(project_root,asset_root,outer,local_root,checks_root,cfg,run_name,code_hashes,source_dir):
    full14_configure_runtime(cfg);verify_full_strict_small(asset_root)
    data=Full14Data(asset_root);data.project_root=Path(project_root);validate_config(cfg,data)
    total=cfg.epochs*data.updates_per_epoch
    checks_path=Path(checks_root)/'implementation_summary.json'
    checks=json.loads(checks_path.read_text());assert checks['status']=='IMPLEMENTATION_CHECKS_PASS'
    assert checks['fingerprint']['code_hashes']==code_hashes
    assert checks['fingerprint']['asset_identity']['asset_id']==data.report['asset_id']
    assert checks['fingerprint']['asset_identity']['bundle_sha256']==outer['bundle_sha256']
    assert checks['fingerprint']['torch']==str(torch.__version__)
    assert checks['fingerprint']['cuda_build']==torch.version.cuda
    assert checks['fingerprint']['gpu']==(torch.cuda.get_device_name(0) if cfg.device=='cuda' else None)
    for key in ['width','layers','base_width','context_length','global_batch_size','verification_only']:
        assert checks['fingerprint']['config'][key]==canonical(asdict(cfg))[key],key
    base=canonical({'config':asdict(cfg),'asset_identity':checks['fingerprint']['asset_identity'],
        'code_hashes':code_hashes,'implementation_check_sha256':digest_file(checks_path),
        'gpu':torch.cuda.get_device_name(0) if cfg.device=='cuda' else None,
        'torch':str(torch.__version__),'cuda_build':torch.version.cuda,'phase':'task18_adapter_pilot',
        'formal_horizon':total,'optimizer_provenance':gpt2_optimizer_provenance()})
    output=Path(project_root)/'runs/part1_task18_v1/pilot'/run_name
    assert Path(run_name).name==run_name
    work=Path(local_root)/run_name;output.mkdir(parents=True,exist_ok=True);work.mkdir(parents=True,exist_ok=True)
    meta_path=output/'metadata.json';started=time.perf_counter()
    if meta_path.exists():
        meta=json.loads(meta_path.read_text());assert meta['base_fingerprint']==base,'Changed pilot settings/environment; use a new name'
        policy=meta['execution_policy'];fingerprint=meta['fingerprint']
        if (output/'summary.json').exists():
            done=json.loads((output/'summary.json').read_text());assert done['fingerprint']==fingerprint
            print('Existing Task18 pilot complete:',output,flush=True);return done
        health=json.loads((output/'checks.json').read_text());assert health['status']=='PASS'
    else:
        policy=profile(cfg,data,total)
        while True:
            fingerprint=canonical(dict(base,execution_policy={k:policy[k] for k in ['micro_batch_size','attention_backend','fused_adamw']}))
            fingerprint['sha256']=baseline_hash(fingerprint)
            try:
                health=production_health(cfg,data,policy,total,work,fingerprint);break
            except (RuntimeError,AssertionError) as error:
                if policy['attention_backend']!='flash':raise
                print('Production Flash check failed; checking math policy:',str(error)[:220],flush=True)
                policy=profile(replace(cfg,prefer_flash=False),data,total)
        baseline_json(output/'checks.json',health);baseline_json(output/'execution_profile.json',policy)
        baseline_json(meta_path,{'base_fingerprint':base,'fingerprint':fingerprint,'execution_policy':policy})
    for name,expected in code_hashes.items():
        source=Path(source_dir)/name;assert digest_file(source)==expected
        target=output/'source_code'/name
        if not target.exists() or digest_file(target)!=expected:sync_file(source,target)
    baseline_json(output/'source_code/code_hashes.json',code_hashes)
    latest=work/'latest.pt';persistent_latest=output/'latest.pt'
    resuming=persistent_latest.exists()
    state=new_state(cfg,data,policy,total,initialize_scaling=not resuming)
    rows=[];metrics=[]
    assets=SPMonitorAssets(project_root,asset_root)
    if resuming:
        shutil.copyfile(persistent_latest,latest)
        saved=torch.load(latest,map_location='cpu',weights_only=True,mmap=True)
        integrity=json.loads((output/'latest_integrity.json').read_text()) if (output/'latest_integrity.json').exists() else {'step':-1}
        if saved['step']==integrity['step']:assert digest_file(latest)==integrity['sha256']
        del saved;restore_state(state,latest,fingerprint,cfg)
        for name,dest in [('train.jsonl',rows),('metrics.jsonl',metrics)]:
            dest.extend(r for r in map(json.loads,(output/name).read_text().splitlines()) if r['step']<=state['step'])
        assert [r['step'] for r in rows]==list(range(1,state['step']+1))
        initial_hash=json.loads((output/'initialization.json').read_text())['initial_state_sha256']
        print('Resuming Task18 pilot at',state['step'],flush=True)
    else:
        initial_hash=state_digest(state['model'])
        baseline_json(output/'initialization.json',{'initial_state_sha256':initial_hash,
            'parameters':sum(p.numel() for p in state['model'].parameters()),
            'model_config':state['model_config'],'parametrization':state['model'].parametrization_spec,
            'initial_parameter_audit':state['parameter_audit'],'peak_lrs':state['peak_lrs']})
    def commit():
        before=time.perf_counter();baseline_jsonl(output/'train.jsonl',rows);baseline_jsonl(output/'metrics.jsonl',metrics)
        save_state(state,latest,fingerprint);sync_file(latest,persistent_latest)
        baseline_json(output/'latest_integrity.json',{'step':state['step'],'consumed_tokens':state['consumed_tokens'],
            'sha256':digest_file(latest),'fingerprint_sha256':fingerprint['sha256']})
        state['io_seconds']+=time.perf_counter()-before
    def evaluate_point():
        row=full14_validation(state,cfg,data,policy)
        if state['step'] in (0,cfg.pilot_updates):
            before=time.perf_counter()
            row['blimp'],items=baseline_monitor(state,assets,cfg,torch.device(cfg.device))
            row['monitor_macro_accuracy']=float(np.mean([r['accuracy'] for r in row['blimp']]))
            path=work/f'step_{state["step"]:06d}_monitor.jsonl';baseline_jsonl(path,items);sync_file(path,output/path.name)
            state['eval_seconds']+=time.perf_counter()-before
        row['confirmation_evaluated']=False;metrics.append(row)
        print('Task18 evaluation',cfg.scheme,state['step'],'NLL',round(row['nll_balanced'],4),flush=True)
    try:
        if state['step']==0 and not metrics:evaluate_point();commit()
        if cfg.device=='cuda':torch.cuda.reset_peak_memory_stats()
        while state['step']<cfg.pilot_updates:
            rows.append(update(state,cfg,data,policy))
            if state['step']%20==0:print('Task18 update',cfg.scheme,state['step'],'/',cfg.pilot_updates,flush=True)
            if state['step'] in (cfg.pilot_updates//2,cfg.pilot_updates):evaluate_point();commit()
        assert len(rows)==cfg.pilot_updates and state['consumed_tokens']==sum(r['target_tokens'] for r in rows)
        before=time.perf_counter();path=work/'pilot_final_model.pt'
        torch.save({'model':state['model'].state_dict(),'model_config':state['model_config'],'fingerprint':fingerprint,
                    'parametrization_spec':state['model'].parametrization_spec,'step':state['step']},path)
        sync_file(path,output/path.name);state['io_seconds']+=time.perf_counter()-before
        measured=[r for r in rows if r['step']>20] or rows
        result={'status':'PASS','run_name':run_name,'phase':'task18_adapter_pilot','scheme':cfg.scheme,'asset_id':data.report['asset_id'],
            'fingerprint':fingerprint,'initial_state_sha256':initial_hash,'updates':state['step'],
            'tokens':state['consumed_tokens'],'parameters':sum(p.numel() for p in state['model'].parameters()),
            'initial_dev_nll':metrics[0]['nll_balanced'],'final_dev_nll':metrics[-1]['nll_balanced'],
            'validation_nll_decreased':metrics[-1]['nll_balanced']<metrics[0]['nll_balanced'],
            'final_monitor':metrics[-1]['blimp'],'final_monitor_macro_accuracy':metrics[-1]['monitor_macro_accuracy'],
            'tokens_per_second':sum(r['target_tokens'] for r in measured)/sum(r['train_seconds'] for r in measured),
            'execution_policy':fingerprint['execution_policy'],'peak_lrs':state['peak_lrs'],
            'train_seconds':state['train_seconds'],'eval_seconds':state['eval_seconds'],'io_seconds':state['io_seconds'],
            'wall_seconds_this_call':time.perf_counter()-started,
            'peak_gpu_gib':torch.cuda.max_memory_allocated()/2**30 if cfg.device=='cuda' else None,
            'clipping_fraction':sum(r['clipped'] for r in rows)/len(rows),
            'formal_updates':total,'formal_tokens':cfg.epochs*data.tokens_per_epoch,
            'formal_warmup_updates':math.ceil(total*cfg.warmup_ratio),
            'formal_group_final_lrs':[p*cfg.minimum_lr_ratio for p in state['peak_lrs']],
            'verification_only':cfg.verification_only,'formal_training_started':False,
            'confirmation_evaluated':False,'lr_selection':'pilot settings only; not tuned'}
        baseline_json(output/'summary.json',result);return result
    except Exception as error:
        baseline_json(output/'failure.json',{'step':state['step'],'type':type(error).__name__,'message':str(error)});raise
    finally:
        del state;gc.collect();full14_release()
