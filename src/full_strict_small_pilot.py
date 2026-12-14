"""Full Strict-Small SP GPU pilot; project adaptation of official recipe.
No formal five-epoch training is started. Uses the formal schedule horizon.
"""
from dataclasses import dataclass,asdict,replace
from pathlib import Path
import gc,json,math,time,random,shutil
import numpy as np
import torch
from torch.nn.attention import SDPBackend,sdpa_kernel
from gpt2_project import (GPT2ProjectConfig,build_gpt2_sp_model,gpt2_adamw_groups,
    gpt2_token_loss_sum,audit_gpt2_architecture,gpt2_dependency_provenance)
from gpt2_gpu_pilot import (digest_file,sync_file,amp_context,rng_state,restore_rng,
    save_checkpoint,restore_checkpoint,synchronize)
from gpt2_sp_baseline import (SPMonitorAssets,baseline_json,baseline_jsonl,baseline_hash,baseline_monitor,plot_gpt2_sp_baseline)
from evaluate_gpt2_pilot import check_scorers,state_digest,next_log_probs,symmetric_kl
from full_strict_small_assets import FullStrictSmallData,verify_full_strict_small

@dataclass(frozen=True)
class Full14Config:
    epochs:int=5
    context_length:int=256
    global_batch_size:int=32
    width:int=768
    layers:int=12
    init_seed:int=11
    order:str='mix'
    learning_rate:float=1.5e-4
    weight_decay:float=0.
    warmup_ratio:float=.01
    minimum_lr_ratio:float=.1
    clip_norm:float=1.
    precision:str='bf16'
    device:str='cuda'
    micro_batch_size:int|None=8
    eval_batch_size:int=8
    grammar_batch_size:int=8
    prefer_flash:bool=True
    prefer_fused_adamw:bool=True
    pilot_updates:int=128
    verification_only:bool=False
    validation_blocks_per_pool:int|None=None
    observation_limit:int|None=None

class Full14Data(FullStrictSmallData):
    def __init__(self,root):
        super().__init__(root)
        self.cfg=self.config;self.context=self.cfg['context_length']
        self.global_batch=self.cfg['sequences_per_update']
        self.tokens_per_epoch=self.report['train_target_tokens_total']
        self.validation={pool:(x.reshape(-1,self.context),y.reshape(-1,self.context)) for pool,(x,y) in self.validation.items()}
    def train_batch(self,step,order):
        x,y,batch_id,pool=super().train_batch(step,order)
        return torch.from_numpy(x.astype(np.int64)),torch.from_numpy(y.astype(np.int64)),batch_id,pool

def full14_configure_runtime(cfg):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    if cfg.device=='cuda':
        assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'Use an A100/L4 BF16 runtime'

def full14_attention(backend):
    return sdpa_kernel(SDPBackend.FLASH_ATTENTION if backend=='flash' else SDPBackend.MATH)

def full14_schedule(step,total,cfg):
    warmup=max(1,math.ceil(total*cfg.warmup_ratio))
    if step<warmup:return (step+1)/warmup
    fraction=min(1.,(step-warmup)/max(1,total-warmup))
    return cfg.minimum_lr_ratio+(1-cfg.minimum_lr_ratio)*.5*(1+math.cos(math.pi*fraction))

def full14_new_state(cfg,data,policy,total):
    ids=data.report['special_token_ids']
    model_cfg=GPT2ProjectConfig(vocab_size=data.cfg['vocab_size'],context_length=data.context,
        n_layers=cfg.layers,d_model=cfg.width,bos_token_id=ids['<|bos|>'],eos_token_id=ids['<|eos|>'],pad_token_id=ids['<|pad|>'])
    model=build_gpt2_sp_model(model_cfg,cfg.init_seed,cfg.device)
    kwargs={'fused':True} if policy['fused_adamw'] else {'foreach':False}
    optimizer=torch.optim.AdamW(gpt2_adamw_groups(model,cfg.weight_decay),lr=cfg.learning_rate,
        betas=(.9,.999),eps=1e-8,**kwargs)
    architecture=audit_gpt2_architecture(model,optimizer,cfg.weight_decay)
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda step:full14_schedule(step,total,cfg))
    random.seed(404);np.random.seed(404);torch.manual_seed(404)
    return {'model':model,'optimizer':optimizer,'scheduler':scheduler,
        'scaler':torch.amp.GradScaler('cuda',enabled=False),'precision':cfg.precision,
        'step':0,'consumed_tokens':0,'train_seconds':0.,'eval_seconds':0.,'io_seconds':0.,
        'model_config':asdict(model_cfg),'architecture_audit':architecture}

def full14_update(state,cfg,data,policy):
    device=torch.device(cfg.device);x,y,batch_id,pool=data.train_batch(state['step'],cfg.order)
    model,opt=state['model'],state['optimizer'];model.train();opt.zero_grad(set_to_none=True)
    synchronize(device);started=time.perf_counter();total_loss=0.;target_count=int((y!=-100).sum())
    micro=policy['micro_batch_size']
    # Flash eligibility can differ for batches with padding masks. Keep the
    # optimized backend for full batches and use the validated math path on tails.
    backend='math' if bool((y==-100).any()) else policy['attention_backend']
    for start in range(0,len(x),micro):
        xx=x[start:start+micro].to(device);yy=y[start:start+micro].to(device)
        if not bool((yy!=-100).any()):continue
        with full14_attention(backend),amp_context(device,cfg.precision):
            loss,n=gpt2_token_loss_sum(model(xx),yy);normalized=loss/target_count
        if not bool(torch.isfinite(normalized)):raise RuntimeError('Nonfinite training loss')
        normalized.backward();total_loss+=float(loss.detach())
    assert all(p.grad is not None for p in model.parameters())
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg.clip_norm,error_if_nonfinite=True)
    lr=opt.param_groups[0]['lr'];opt.step();state['scheduler'].step();synchronize(device)
    elapsed=time.perf_counter()-started
    state['step']+=1;state['consumed_tokens']+=target_count;state['train_seconds']+=elapsed
    return {'step':state['step'],'epoch':state['step']/data.updates_per_epoch,
        'batch_id':batch_id,'pool':pool,'sequences':len(x),'target_tokens':target_count,
        'consumed_tokens':state['consumed_tokens'],'train_nll':total_loss/target_count,
        'learning_rate':lr,'gradient_norm_before_clip':float(norm),'clipped':bool(norm>cfg.clip_norm),'train_seconds':elapsed,'attention_backend_used':backend}

def full14_release(state=None):
    # Caller must also drop its model reference before empty_cache.
    gc.collect()
    if torch.cuda.is_available():torch.cuda.empty_cache()

def full14_micro_candidates(cfg,gpu_name,total_gib):
    if cfg.micro_batch_size is not None:
        assert 1<=cfg.micro_batch_size<=cfg.global_batch_size
        return [cfg.micro_batch_size]
    maximum=cfg.global_batch_size if ('A100' in gpu_name or 'L4' in gpu_name) else min(4,cfg.global_batch_size)
    return [n for n in [32,16,8,4,2,1] if n<=maximum and cfg.global_batch_size%n==0]

def full14_profile(cfg,data,total):
    if cfg.device=='cpu':return {'micro_batch_size':min(4,cfg.global_batch_size),'attention_backend':'math','fused_adamw':False,'benchmarks':[]}
    name=torch.cuda.get_device_name(0);gib=torch.cuda.get_device_properties(0).total_memory/2**30
    candidates=full14_micro_candidates(cfg,name,gib)
    trials=[];backends=['flash','math'] if cfg.prefer_flash else ['math']
    fused_options=[True,False] if cfg.prefer_fused_adamw else [False]
    for backend in backends:
        for fused in fused_options:
            successful=[]
            for micro in candidates:
                policy={'micro_batch_size':micro,'attention_backend':backend,'fused_adamw':fused}
                state=None
                try:
                    state=full14_new_state(cfg,data,policy,total);torch.cuda.reset_peak_memory_stats()
                    measured=[]
                    for j in range(4):
                        row=full14_update(state,cfg,data,policy)
                        if j>=1:measured.append(row)
                    peak=torch.cuda.max_memory_allocated()/2**30
                    rate=sum(r['target_tokens'] for r in measured)/sum(r['train_seconds'] for r in measured)
                    trial={**policy,'tokens_per_second':rate,'peak_gpu_gib':peak,'status':'PASS' if peak<=.85*gib else 'MEMORY_HEADROOM_LOW'}
                    trials.append(trial);print('Profile:',trial,flush=True)
                    if trial['status']=='PASS':successful.append(trial)
                except torch.cuda.OutOfMemoryError:
                    trials.append({**policy,'status':'OOM'});print('Profile OOM; trying smaller microbatch',micro,flush=True)
                except RuntimeError as error:
                    # Unsupported deterministic flash/fused kernels are execution compatibility failures.
                    trials.append({**policy,'status':'UNSUPPORTED','reason':str(error)[:350]})
                    print('Profile backend unavailable:',backend,'fused',fused,str(error)[:160],flush=True)
                    break
                finally:
                    del state;full14_release()
            if successful:
                selected=max(successful,key=lambda x:x['tokens_per_second'])
                return {k:selected[k] for k in ['micro_batch_size','attention_backend','fused_adamw']}|{'benchmarks':trials,'gpu':name,'total_gpu_gib':gib}
    raise RuntimeError('No stable execution policy found; see profile results')

def full14_health_checks(cfg,data,policy,total,work,fingerprint):
    device=torch.device(cfg.device);work=Path(work);work.mkdir(parents=True,exist_ok=True)
    # FP32 probe uses small groups independently of the production microbatch.
    state=full14_new_state(cfg,data,policy,total);model=state['model'];x,y,_,_=data.train_batch(0,cfg.order)
    probe=min(4,2*policy['micro_batch_size'],len(x))
    x=x[:probe].to(device);y=y[:probe].to(device);model.eval()
    with torch.no_grad(),full14_attention('math'):
        logits=model(x[:1]);changed=x[:1].clone();changed[:,-3:]=(changed[:,-3:]+1)%data.cfg['vocab_size']
        causal=float((logits[:,:-3]-model(changed)[:,:-3]).abs().max())
    assert causal<1e-5 and bool(((x[:,1:]==y[:,:-1])|(y[:,:-1]==-100)).all())
    model.zero_grad(set_to_none=True)
    with full14_attention('math'):
        loss,_=gpt2_token_loss_sum(model(x),y);(loss/int((y!=-100).sum())).backward()
    expected={name:p.grad.detach().cpu().clone() for name,p in model.named_parameters()}
    model.zero_grad(set_to_none=True)
    probe_micro=max(1,len(x)//2)
    for start in range(0,len(x),probe_micro):
        if not bool((y[start:start+probe_micro]!=-100).any()):continue
        with full14_attention('math'):
            loss,_=gpt2_token_loss_sum(model(x[start:start+probe_micro]),y[start:start+probe_micro]);(loss/int((y!=-100).sum())).backward()
    err=ref=0.
    for name,p in model.named_parameters():
        e=expected[name].double();err+=float((p.grad.detach().cpu().double()-e).square().sum());ref+=float(e.square().sum())
    relative=math.sqrt(err/max(ref,1e-30));assert relative<5e-4
    model.zero_grad(set_to_none=True)
    del model,state,expected,x,y,logits,changed,loss,p,e;full14_release()
    state=full14_new_state(cfg,data,policy,total)
    for _ in range(2):full14_update(state,cfg,data,policy)
    random.random();np.random.random();torch.rand(3)
    if cfg.device=='cuda':torch.rand(3,device=device)
    path=work/'health_resume.pt';save_checkpoint(state,path,fingerprint)
    for _ in range(2):full14_update(state,cfg,data,policy)
    expected={k:v.detach().cpu().clone() for k,v in state['model'].state_dict().items()}
    lr=state['scheduler'].get_last_lr()
    probe=[random.random(),float(np.random.random()),float(torch.rand(()))]
    if cfg.device=='cuda':probe.append(float(torch.rand((),device=device)))
    del state;full14_release()
    state=full14_new_state(cfg,data,policy,total);restore_checkpoint(state,path,fingerprint)
    for _ in range(2):full14_update(state,cfg,data,policy)
    max_error=max(float((expected[k]-v.detach().cpu()).abs().max()) for k,v in state['model'].state_dict().items())
    actual=[random.random(),float(np.random.random()),float(torch.rand(()))]
    if cfg.device=='cuda':actual.append(float(torch.rand((),device=device)))
    assert max_error<=1e-6 and actual==probe and state['scheduler'].get_last_lr()==lr
    assert state['step']==4
    del state,expected;full14_release();path.unlink(missing_ok=True)
    return {'status':'PASS','causal_max_error':causal,'fp32_accumulation_relative_l2_error':relative,
        'resume_parameter_max_error':max_error,'rng_restored':True,'production_execution_policy_checked':True}

@torch.no_grad()
def full14_validation(state,cfg,data,policy):
    device=torch.device(cfg.device);state['model'].eval();synchronize(device);started=time.perf_counter()
    row={'step':state['step'],'epoch':state['step']/data.updates_per_epoch,'consumed_tokens':state['consumed_tokens']}
    for pool in ['A','B']:
        x,y=data.validation[pool];limit=len(x) if cfg.validation_blocks_per_pool is None else min(len(x),cfg.validation_blocks_per_pool)
        total=count=0;batch=min(cfg.eval_batch_size,policy['micro_batch_size'])
        for start in range(0,limit,batch):
            xx=torch.from_numpy(x[start:min(start+batch,limit)].astype(np.int64)).to(device)
            yy=torch.from_numpy(y[start:min(start+batch,limit)].astype(np.int64)).to(device)
            with full14_attention(policy['attention_backend']),amp_context(device,cfg.precision):loss,n=gpt2_token_loss_sum(state['model'](xx),yy)
            total+=float(loss);count+=n
        row['nll_'+pool]=total/count;row['tokens_'+pool]=count
    row['nll_balanced']=(row['nll_A']+row['nll_B'])/2
    assert math.isfinite(row['nll_balanced']);synchronize(device)
    row['eval_seconds']=time.perf_counter()-started;state['eval_seconds']+=row['eval_seconds']
    return row

def full14_tail_checks(cfg,data,policy,total):
    """FP32 full-vs-accumulated gradients on BOTH real masked tail batches."""
    device=torch.device(cfg.device);state=full14_new_state(cfg,data,policy,total);model=state['model'];results={}
    for pool,batch_id in [('A',data.a_batches-1),('B',data.a_batches+data.b_batches-1)]:
        cursor=int(np.flatnonzero(data.orders[cfg.order][0]==batch_id)[0])
        x,y,_,_=data.train_batch(cursor,cfg.order)
        # Enlarged batches can end in many all-padding sequences. Probe
        # around the final valid sequence, including its neighboring padding.
        last_valid=int(torch.nonzero((y!=-100).any(dim=1))[-1,0])
        end=min(len(x),last_valid+2);start=max(0,end-4)
        x=x[start:end].to(device);y=y[start:end].to(device)
        valid=int((y!=-100).sum());assert valid>0
        model.zero_grad(set_to_none=True)
        with full14_attention('math'):
            logits=model(x);loss,n=gpt2_token_loss_sum(logits,y);(loss/valid).backward()
            altered=logits.detach().clone();altered[y==-100]=123.
            masked_loss,masked_n=gpt2_token_loss_sum(altered,y)
            assert masked_n==n==valid and abs(float(masked_loss-loss.detach()))<1e-4
        expected={name:p.grad.detach().cpu().clone() for name,p in model.named_parameters()}
        model.zero_grad(set_to_none=True)
        for i in range(len(x)):
            if not bool((y[i:i+1]!=-100).any()):continue
            with full14_attention('math'):
                partial,_=gpt2_token_loss_sum(model(x[i:i+1]),y[i:i+1]);(partial/valid).backward()
        err=ref=0.
        for name,p in model.named_parameters():
            e=expected[name].double();err+=float((p.grad.detach().cpu().double()-e).square().sum());ref+=float(e.square().sum())
        relative=math.sqrt(err/max(ref,1e-30));assert relative<5e-4
        results[pool]={'valid_probe_targets':valid,'masked_probe_targets':int((y==-100).sum()),'fp32_gradient_relative_l2_error':relative,'padding_logits_ignored':True}
        del expected,x,y,logits,altered,loss,partial,p,e
    del model,state;full14_release()
    # Also exercise actual BF16/optimizer microbatch logic on each whole tail.
    state=full14_new_state(cfg,data,policy,total)
    for pool,batch_id in [('A',data.a_batches-1),('B',data.a_batches+data.b_batches-1)]:
        state['step']=int(np.flatnonzero(data.orders[cfg.order][0]==batch_id)[0])
        row=full14_update(state,cfg,data,policy)
        expected=int((data.train_batch(state['step']-1,cfg.order)[1]!=-100).sum())
        assert row['target_tokens']==expected
        results[pool].update(production_update_targets=expected,production_backend=row['attention_backend_used'])
    del state;full14_release()
    return {'status':'PASS','pools':results,'production_tail_updates_checked':True}

def run_full14_pilot(project_root,asset_root,asset_outer,local_root,cfg=None,
                     run_name='full14_sp_w768_ctx512_seed11_pilot128_v1',code_hashes=None,source_dir=None):
    cfg=cfg or Full14Config();full14_configure_runtime(cfg)
    verification=verify_full_strict_small(asset_root);data=Full14Data(asset_root)
    assert cfg.context_length==data.context and cfg.global_batch_size==data.global_batch
    assert 4<=cfg.pilot_updates<cfg.epochs*data.updates_per_epoch
    assert cfg.epochs<=data.orders[cfg.order].shape[0]
    if not cfg.verification_only:
        assert (cfg.layers,cfg.width,data.cfg['vocab_size'],data.context,data.global_batch)==(12,768,16384,256,32)
        assert cfg.validation_blocks_per_pool is None and cfg.observation_limit is None
    assert Path(run_name).name==run_name
    assets=SPMonitorAssets(project_root,asset_root)
    for uid,hashes in assets.hashes.items():assert hashes==data.report['fingerprint']['inputs'][uid]
    identity={'asset_id':data.report['asset_id'],'bundle_sha256':asset_outer['bundle_sha256'],
        'file_manifest_sha256':digest_file(Path(asset_root)/'file_hashes.json'),
        'tokenizer_sha256':digest_file(Path(asset_root)/'tokenizer.json'),
        'schedules_sha256':digest_file(Path(asset_root)/'schedules.npz'),
        'observations_sha256':digest_file(Path(asset_root)/'observations.npz')}
    assert identity['file_manifest_sha256']==asset_outer['file_manifest_sha256']
    total=cfg.epochs*data.updates_per_epoch
    base={'config':asdict(cfg),'asset_identity':identity,'code_hashes':code_hashes,
        'torch':str(torch.__version__),'cuda_build':torch.version.cuda,
        'gpu':torch.cuda.get_device_name(0) if cfg.device=='cuda' else None,
        'dependency':gpt2_dependency_provenance(),'monitor_hashes':assets.hashes,
        'phase':'full_strict_small_sp_gpu_pilot','formal_schedule_horizon':total,
        'scheme':'sp_adamw','project_adjustments':['2023_data','untied_head','dropout0'],
        'masked_training_batch_backend':'math; full batches use selected execution policy'}
    output=Path(project_root)/'runs/full_strict_small_v1/pilot'/run_name
    work=Path(local_root)/run_name;output.mkdir(parents=True,exist_ok=True);work.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter();meta_path=output/'metadata.json'
    if meta_path.exists():
        previous=json.loads(meta_path.read_text());assert previous['base_fingerprint']==base,'Settings/environment changed; use a new run name'
        policy=previous['execution_policy'];fingerprint=previous['fingerprint']
        if (output/'summary.json').exists():
            result=json.loads((output/'summary.json').read_text());assert result['fingerprint']==fingerprint
            print('Existing completed pilot:',output,flush=True);return result
        checks=json.loads((output/'checks.json').read_text());assert checks['fingerprint_sha256']==fingerprint['sha256']
    else:
        policy=full14_profile(cfg,data,total)
        while True:
            fingerprint={**base,'execution_policy':{k:policy[k] for k in ['micro_batch_size','attention_backend','fused_adamw']}}
            fingerprint['sha256']=baseline_hash(fingerprint)
            try:
                checks=full14_health_checks(cfg,data,policy,total,work,fingerprint)
                checks['masked_tail_checks']=full14_tail_checks(cfg,data,policy,total);break
            except (RuntimeError,AssertionError):
                if policy['attention_backend']!='flash':raise
                print('Flash health check failed; testing math fallback.',flush=True)
                policy=full14_profile(replace(cfg,prefer_flash=False),data,total)
        checks['fingerprint_sha256']=fingerprint['sha256'];baseline_json(output/'checks.json',checks)
        baseline_json(output/'execution_profile.json',policy)
    if source_dir is not None:
        for name,expected in code_hashes.items():
            source=Path(source_dir)/name;assert digest_file(source)==expected
            sync_file(source,output/'source_code'/name)
        baseline_json(output/'source_code/code_hashes.json',code_hashes)
    state=full14_new_state(cfg,data,policy,total);initial_hash=state_digest(state['model'])
    baseline_json(output/'architecture_audit.json',state['architecture_audit'])
    baseline_json(meta_path,{'base_fingerprint':base,'fingerprint':fingerprint,'execution_policy':policy,
        'initial_state_sha256':initial_hash,'model_config':state['model_config'],
        'parameters':sum(p.numel() for p in state['model'].parameters()),'formal_training_started':False})
    train=[];metrics=[];latest=work/'latest.pt';device=torch.device(cfg.device)
    if (output/'latest.pt').exists():
        shutil.copyfile(output/'latest.pt',latest)
        integrity=json.loads((output/'latest_integrity.json').read_text()) if (output/'latest_integrity.json').exists() else {'step':-1}
        # A newer committed checkpoint can precede its integrity sidecar after a crash.
        saved=torch.load(latest,map_location='cpu',weights_only=True)
        if saved['step']==integrity['step']:assert digest_file(latest)==integrity['sha256']
        del saved
        restore_checkpoint(state,latest,fingerprint)
        for name,rows in [('train.jsonl',train),('metrics.jsonl',metrics)]:
            rows.extend(r for r in map(json.loads,(output/name).read_text().splitlines()) if r['step']<=state['step'])
        assert [r['step'] for r in train]==list(range(1,state['step']+1))
        print('Resuming pilot at',state['step'],flush=True)
    if cfg.device=='cuda':torch.cuda.reset_peak_memory_stats()
    def commit():
        before=time.perf_counter()
        baseline_jsonl(output/'train.jsonl',train);baseline_jsonl(output/'metrics.jsonl',metrics)
        save_checkpoint(state,latest,fingerprint);sync_file(latest,output/'latest.pt')
        baseline_json(output/'latest_integrity.json',{'step':state['step'],'sha256':digest_file(latest)})
        state['io_seconds']+=time.perf_counter()-before
    def evaluate_point():
        row=full14_validation(state,cfg,data,policy);step=state['step']
        if step in [0,cfg.pilot_updates]:
            before=time.perf_counter()
            row['blimp'],items=baseline_monitor(state,assets,replace(cfg,grammar_batch_size=min(cfg.grammar_batch_size,policy['micro_batch_size'])),device)
            row['monitor_macro_accuracy']=float(np.mean([r['accuracy'] for r in row['blimp']]))
            path=work/f'step_{step:06d}_monitor.jsonl';baseline_jsonl(path,items);sync_file(path,output/path.name)
            row['monitor_file']=path.name;row['monitor_sha256']=digest_file(path)
            with np.load(Path(asset_root)/'observations.npz',allow_pickle=False) as obs:
                limit=len(obs['pool']) if cfg.observation_limit is None else cfg.observation_limit
                prediction=next_log_probs(state['model'],obs['prefix_ids'][:limit],obs['prefix_lengths'][:limit],device,cfg.precision,min(cfg.eval_batch_size,policy['micro_batch_size']))
                assert symmetric_kl(prediction,prediction)['mean']==0.
                path=work/f'step_{step:06d}_predictions.npz';np.savez_compressed(path,log_probs=prediction,pool=obs['pool'][:limit]);sync_file(path,output/path.name)
                row.update(prediction_file=path.name,prediction_sha256=digest_file(path),observation_positions=limit,self_KL=0.)
            state['eval_seconds']+=time.perf_counter()-before
        row['confirmation_evaluated']=False;metrics.append(row)
        print('Pilot evaluation',step,'dev NLL',round(row['nll_balanced'],4),flush=True)
    try:
        if state['step']==0 and not metrics:
            checks['sentence_scoring']=check_scorers(state['model'],assets.tokenizer,assets.bos,assets.pad,assets.context,device)
            baseline_json(output/'checks.json',checks);evaluate_point();commit()
        while state['step']<cfg.pilot_updates:
            train.append(full14_update(state,cfg,data,policy));step=state['step']
            if step%20==0 or step==cfg.pilot_updates:print('Pilot update',step,'/',cfg.pilot_updates,flush=True)
            if step in [cfg.pilot_updates//2,cfg.pilot_updates]:evaluate_point();commit()
        assert [r['step'] for r in train]==list(range(1,cfg.pilot_updates+1))
        assert state['consumed_tokens']==sum(r['target_tokens'] for r in train)
        before=time.perf_counter();path=work/'pilot_final_model.pt'
        torch.save({'model':state['model'].state_dict(),'model_config':state['model_config'],
            'fingerprint':fingerprint,'step':state['step'],'scheme':'sp_adamw'},path)
        sync_file(path,output/path.name);state['io_seconds']+=time.perf_counter()-before
        measured=[r for r in train if r['step']>20] or train
        rate=sum(r['target_tokens'] for r in measured)/sum(r['train_seconds'] for r in measured)
        result={'status':'PASS','phase':'full_strict_small_sp_gpu_pilot','scheme':'sp_adamw',
            'fingerprint':fingerprint,'asset_id':data.report['asset_id'],'run_name':run_name,
            'parameters':sum(p.numel() for p in state['model'].parameters()),'initial_state_sha256':initial_hash,
            'updates':state['step'],'tokens':state['consumed_tokens'],'initial_dev_nll':metrics[0]['nll_balanced'],
            'final_dev_nll':metrics[-1]['nll_balanced'],'validation_nll_decreased':metrics[-1]['nll_balanced']<metrics[0]['nll_balanced'],
            'final_monitor':metrics[-1]['blimp'],'execution_policy':fingerprint['execution_policy'],
            'tokens_per_second':rate,'throughput_scope':'Synchronized updates after first20, regardless of LR warmup.',
            'train_seconds':state['train_seconds'],'eval_seconds':state['eval_seconds'],'io_seconds':state['io_seconds'],
            'wall_seconds_this_call':time.perf_counter()-started,
            'peak_gpu_gib':torch.cuda.max_memory_allocated()/2**30 if cfg.device=='cuda' else None,
            'clipping_fraction':sum(r['clipped'] for r in train)/len(train),
            'formal_updates':total,'formal_targets':cfg.epochs*data.tokens_per_epoch,
            'formal_warmup_updates':math.ceil(total*cfg.warmup_ratio),
            'estimated_single_formal_training_hours':cfg.epochs*data.tokens_per_epoch/rate/3600,
            'estimate_scope':'SP training updates only; excludes evaluation, profiling, checks, I/O and other optimizers.',
            'pilot_model_sha256':digest_file(path),'verification_only':cfg.verification_only,
            'formal_training_started':False,'confirmation_evaluated':False}
        baseline_json(output/'summary.json',result);return result
    except Exception as error:
        baseline_json(output/'failure.json',{'step':state['step'],'type':type(error).__name__,'message':str(error)})
        raise
    finally:
        del state;full14_release()

