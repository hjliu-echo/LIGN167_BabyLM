"""Monitor-only grammar and full-vocabulary prediction checks for a pilot.

Initial-vs-trained KL is an implementation diagnostic, not a data-order result.
The 800-item confirmation sets are never scored by this entry point.
"""
import gc
import hashlib
import json
import math
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from tokenizers import Tokenizer

if 'GPT2ProjectLM' not in globals():
    from gpt2_project import GPT2ProjectLM,GPT2ProjectConfig,build_gpt2_sp_model,gpt2_dependency_provenance
if 'amp_context' not in globals():
    from gpt2_gpu_pilot import amp_context, digest_file, dump_json, sync_file


BLIMP_EVAL_IDS = ['regular_plural_subject_verb_agreement_1',
                  'distractor_agreement_relative_clause',
                  'determiner_noun_agreement_1', 'anaphor_number_agreement']


def state_digest(model):
    h = hashlib.sha256()
    for name,value in model.state_dict().items():
        h.update(name.encode()); h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def next_log_probs(model,prefixes,lengths,device,precision,batch_size=16):
    model.eval(); result=[]
    for start in range(0,len(prefixes),batch_size):
        sizes=np.asarray(lengths[start:start+batch_size],dtype=np.int64)
        assert (sizes>0).all() and sizes.max()<=prefixes.shape[1]
        x=torch.from_numpy(np.asarray(prefixes[start:start+batch_size,:int(sizes.max())],dtype=np.int64)).to(device)
        with sdpa_kernel(SDPBackend.MATH),amp_context(device,precision):
            logits=model(x)
        selected=logits[torch.arange(len(x),device=device),torch.as_tensor(sizes-1,device=device)]
        result.append(selected.float().log_softmax(-1).cpu().numpy())
    output=np.concatenate(result)
    assert np.isfinite(output).all()
    assert np.allclose(np.exp(output.astype(np.float64)).sum(-1),1,atol=2e-6)
    return output


@torch.no_grad()
def sentence_log_probs(model,tokenizer,sentences,bos,pad,context,device,precision,batch_size=16):
    """Sum every sentence token once; exclude added BOS/EOS/PAD. Long text uses sliding context."""
    model.eval()
    encoded=[e.ids for e in tokenizer.encode_batch(sentences,add_special_tokens=False)]
    assert all(encoded),'Empty sentence cannot be scored'
    scores=np.zeros(len(encoded),dtype=np.float64)
    short=[i for i,ids in enumerate(encoded) if len(ids)<=context]
    for offset in range(0,len(short),batch_size):
        indices=short[offset:offset+batch_size]
        width=max(len(encoded[i]) for i in indices)
        x=torch.full((len(indices),width),pad,dtype=torch.long,device=device)
        targets=torch.full_like(x,-100)
        for row,index in enumerate(indices):
            ids=encoded[index];size=len(ids)
            x[row,:size]=torch.tensor([bos]+ids[:-1],device=device)
            targets[row,:size]=torch.tensor(ids,device=device)
        with sdpa_kernel(SDPBackend.MATH),amp_context(device,precision):
            logits=model(x)
        per_token=-F.cross_entropy(logits.float().reshape(-1,logits.size(-1)),targets.reshape(-1),
                                   ignore_index=-100,reduction='none').reshape_as(targets)
        values=per_token.sum(-1).cpu().numpy()
        for index,value in zip(indices,values):scores[index]=float(value)
    for index,ids in enumerate(encoded):
        if len(ids)<=context:continue
        # Each token is predicted from up to context preceding tokens, including BOS where available.
        total=0.0
        for offset in range(0,len(ids),batch_size):
            positions=range(offset,min(offset+batch_size,len(ids)))
            windows=[([bos]+ids[:position])[-context:] for position in positions]
            lengths=np.asarray([len(w) for w in windows])
            prefixes=np.full((len(windows),int(lengths.max())),pad,dtype=np.int64)
            for row,window in enumerate(windows):prefixes[row,:len(window)]=window
            logp=next_log_probs(model,prefixes,lengths,device,precision,batch_size)
            total+=float(logp[np.arange(len(windows)),np.asarray(ids[offset:offset+len(windows)])].sum(dtype=np.float64))
        scores[index]=total
    assert np.isfinite(scores).all()
    return scores,np.asarray([len(ids) for ids in encoded])


def symmetric_kl(logp_a,logp_b,pool=None,chunk_size=128):
    assert logp_a.shape==logp_b.shape and logp_a.ndim==2
    values=[]
    for start in range(0,len(logp_a),chunk_size):
        a=torch.as_tensor(logp_a[start:start+chunk_size],dtype=torch.float64)
        b=torch.as_tensor(logp_b[start:start+chunk_size],dtype=torch.float64)
        # Algebraically equal to 0.5*(KL(p||q)+KL(q||p)); nonnegative term by term.
        values.append((0.5*((a.exp()-b.exp())*(a-b)).sum(-1)).numpy())
    per_position=np.concatenate(values)
    assert np.isfinite(per_position).all() and per_position.min()>=-1e-12
    result={'mean':float(per_position.mean()),'positions':len(per_position),
            'vocabulary_size':logp_a.shape[1],'units':'nats','directions':'mean of both KL directions'}
    if pool is not None:
        for pool_id,name in [(0,'A'),(1,'B')]:
            result[f'pool_{name}']=float(per_position[np.asarray(pool)==pool_id].mean())
    return result


def check_scorers(model,tokenizer,bos,pad,context,device):
    class UniformModel(nn.Module):
        def forward(self,x):
            return torch.zeros((*x.shape,tokenizer.get_vocab_size()),device=x.device)
    texts=['The child reads a book.','These books are on the table.']
    uniform=UniformModel()
    scores,counts=sentence_log_probs(uniform,tokenizer,texts,bos,pad,4,device,'fp32',batch_size=2)
    error=float(np.max(np.abs(scores+counts*math.log(tokenizer.get_vocab_size()))))
    assert error<2e-4,'Sentence token/mask/sliding score mismatch'
    together,_=sentence_log_probs(model,tokenizer,texts,bos,pad,context,device,'fp32',2)
    separate,_=sentence_log_probs(model,tokenizer,texts,bos,pad,context,device,'fp32',1)
    batch_error=float(np.max(np.abs(together-separate)))
    assert batch_error<1e-3,'Batched-vs-individual scoring discrepancy'
    a=np.log(np.array([[0.75,0.25]],dtype=np.float64))
    b=np.log(np.array([[0.25,0.75]],dtype=np.float64))
    assert abs(symmetric_kl(a,b)['mean']-0.5*math.log(3))<1e-12
    assert symmetric_kl(a,a)['mean']==0
    assert symmetric_kl(a,b)['mean']==symmetric_kl(b,a)['mean']
    return {'status':'PASS','uniform_sentence_score_error':error,
            'fp32_batch_vs_individual_max_error':batch_error,
            'bos_eos_padding_and_long_sentence_protocol_checked':True,
            'analytic_symmetric_KL_checked':True}


def evaluate_gpt2_pilot(project_root,asset_root,local_work,run_name,device='cuda',batch_size=16,
                   eval_name='evaluation_monitor_v1',decoder_sha256=None,evaluator_sha256=None):
    device=torch.device(device)
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('GPU runtime required')
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    persistent=Path(project_root)/'runs/gpt2_project_v2/pilot'/run_name
    local=Path(local_work)/run_name/eval_name
    local.mkdir(parents=True,exist_ok=True)
    metadata=json.loads((persistent/'metadata.json').read_text())
    summary=json.loads((persistent/'pilot_summary.json').read_text())
    assert summary['status']=='PASS'
    assert summary['fingerprint']==metadata['fingerprint']
    assert summary['fingerprint']['code_hashes']['decoder']==decoder_sha256
    assert summary['fingerprint']['model_family']=='gpt2_project_v2'
    assert summary['fingerprint']['dependency']==gpt2_dependency_provenance()
    checkpoint=local/'source_checkpoint.pt'
    shutil.copyfile(persistent/'latest.pt',checkpoint)
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    assert saved['fingerprint']==summary['fingerprint'] and saved['step']==summary['successful_updates']
    asset_root=Path(asset_root)
    assets=json.loads((asset_root/'asset_report.json').read_text())
    assert assets['asset_id']==summary['fingerprint']['asset_id']
    tokenizer=Tokenizer.from_file(str(asset_root/'tokenizer.json'))
    assert digest_file(asset_root/'tokenizer.json')==assets['tokenizer_sha256']
    ids=assets['special_token_ids'];bos=ids['<|bos|>'];pad=ids['<|pad|>'];context=assets['config']['context_length']
    model_cfg=GPT2ProjectConfig(**saved['model_config'])
    initial=build_gpt2_sp_model(model_cfg,summary['fingerprint']['pilot_config']['init_seed'],'cpu')
    assert state_digest(initial)==summary['initial_state_sha256'],'Initial weights cannot be reproduced in this environment'
    initial=initial.to(device).eval()
    trained=GPT2ProjectLM(model_cfg);trained.load_state_dict(saved['model']);trained=trained.to(device).eval()
    trained_sha=state_digest(trained)
    precision=summary['fingerprint']['hardware']['precision'] if device.type=='cuda' else 'fp32'
    if precision=='bf16' and not torch.cuda.is_bf16_supported():raise RuntimeError('Selected checkpoint evaluation requires BF16')
    del saved;gc.collect()
    fingerprint={'source_run':summary['fingerprint']['sha256'],'source_checkpoint_sha256':digest_file(checkpoint),
        'model_family':'gpt2_project_v2','decoder_sha256':decoder_sha256,'evaluator_sha256':evaluator_sha256,
        'monitor_source_hashes':{f'{sub}/{uid}{suffix}':digest_file(Path(project_root)/'data'/sub/(uid+suffix))
             for uid in BLIMP_EVAL_IDS for sub,suffix in [('raw/blimp','.jsonl'),('processed/blimp','_split.json')]},
        'device':device.type,'gpu':torch.cuda.get_device_name(device) if device.type=='cuda' else None,
        'torch':str(torch.__version__),'precision':precision,'batch_size':batch_size,'blimp_split':'monitor_only'}
    output=persistent/eval_name
    if (output/'evaluation_summary.json').exists():
        previous=json.loads((output/'evaluation_summary.json').read_text())
        assert previous['fingerprint']==fingerprint,'Existing evaluation differs; change eval_name'
        return previous
    start=time.perf_counter()
    checks=check_scorers(trained,tokenizer,bos,pad,context,device)
    blimp_manifest=json.loads((Path(project_root)/'data/raw/blimp/manifest.json').read_text())
    declared={row['UID']:row for row in blimp_manifest['files']}
    grammar=[];item_path=local/'blimp_monitor_items.jsonl'
    with item_path.open('w',encoding='utf-8') as item_file:
        for uid in BLIMP_EVAL_IDS:
            raw=Path(project_root)/f'data/raw/blimp/{uid}.jsonl'
            assert digest_file(raw)==declared[uid]['sha256']
            rows={str(row['pairID']):row for row in map(json.loads,raw.read_text(encoding='utf-8').splitlines())}
            split=json.loads((Path(project_root)/f'data/processed/blimp/{uid}_split.json').read_text())
            assert len(split['monitor'])==200 and len(split['confirmation'])==800
            assert len(set(split['monitor']+split['confirmation']))==1000
            selected=[rows[pair_id] for pair_id in split['monitor']]
            sentences=[sentence for row in selected for sentence in [row['sentence_good'],row['sentence_bad']]]
            scores={}
            for label,model in [('initial',initial),('trained',trained)]:
                values,lengths=sentence_log_probs(model,tokenizer,sentences,bos,pad,context,device,precision,batch_size)
                margins=values[::2]-values[1::2]
                scores[label]=(values,lengths,margins)
                grammar.append({'UID':uid,'checkpoint':label,'split':'monitor','pairs':200,
                                'accuracy':float((margins>0).mean()),'mean_margin':float(margins.mean()),
                                'ties':int((margins==0).sum()),'sentences_over_context':int((lengths>context).sum())})
            for index,row in enumerate(selected):
                result={'UID':uid,'pairID':str(row['pairID']),'split':'monitor'}
                for label,(values,lengths,margins) in scores.items():
                    result[label]={'good_logp':float(values[2*index]),'bad_logp':float(values[2*index+1]),
                        'margin':float(margins[index]),'correct':bool(margins[index]>0),
                        'good_tokens':int(lengths[2*index]),'bad_tokens':int(lengths[2*index+1])}
                item_file.write(json.dumps(result)+'\n')
            print('BLiMP monitor:',uid,grammar[-2:])
    with np.load(asset_root/'observations.npz',allow_pickle=False) as observations:
        prefixes=observations['prefix_ids'];lengths=observations['prefix_lengths'];pool=observations['pool']
    logp_initial=next_log_probs(initial,prefixes,lengths,device,precision,batch_size)
    logp_trained=next_log_probs(trained,prefixes,lengths,device,precision,batch_size)
    # Repeat a separate forward pass to check deterministic prediction extraction.
    repeat_count=min(batch_size,len(prefixes))
    repeated=next_log_probs(trained,prefixes[:repeat_count],lengths[:repeat_count],device,precision,batch_size)
    repeat_error=float(np.max(np.abs(repeated-logp_trained[:repeat_count])))
    assert repeat_error<1e-5,'Repeated evaluation changed predictions'
    self_kl=symmetric_kl(logp_trained,logp_trained,pool)
    movement=symmetric_kl(logp_initial,logp_trained,pool)
    assert self_kl['mean']==0
    np.savez(local/'observation_log_probs.npz',initial=logp_initial,trained=logp_trained,pool=pool)
    result={'status':'PASS','phase':'pilot_monitor_diagnostic','fingerprint':fingerprint,'checks':checks,
            'initial_state_sha256':summary['initial_state_sha256'],'trained_state_sha256':trained_sha,
            'blimp':grammar,'confirmation_evaluated':False,'prediction_self_KL':self_kl,
            'prediction_initial_vs_trained_KL':movement,'repeated_logp_max_error':repeat_error,
            'evaluation_seconds':time.perf_counter()-start,
            'interpretation':'Initial-vs-trained KL measures prediction change during learning, not a data-order effect. Monitor accuracy is diagnostic; no seed-level or confirmatory claim.'}
    dump_json(local/'evaluation_summary.json',result)
    output.mkdir(parents=True,exist_ok=True)
    for name in ['blimp_monitor_items.jsonl','observation_log_probs.npz','evaluation_summary.json']:
        sync_file(local/name,output/name)
    print('PASS: monitor grammar + full-vocabulary KL checks. Confirmation set untouched.')
    print('Persistent evaluation:',output)
    return result
