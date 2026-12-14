"""Full2023 Strict-Small assets. CPU only; no LM training or benchmark scoring."""
import os
os.environ['TOKENIZERS_PARALLELISM']='false'
os.environ['RAYON_NUM_THREADS']='1'
from dataclasses import dataclass,asdict
from pathlib import Path
import hashlib,json,gzip,random,shutil,tarfile,zipfile
import numpy as np
import tokenizers
from tokenizers import Tokenizer,models,pre_tokenizers,decoders,trainers
if 'PhraseMatcher' not in globals():
    from prepare_lm_assets import SOURCE_INFO,SPECIAL_TOKENS,BLIMP_IDS,PhraseMatcher,canonical_text,file_sha256

FSS_VERSION='full-strict-small-v1'
FSS_ARCHIVE_SHA='1337771192c61fa38c7eca2ef535f568c19270789b114fe7c60fe23e4314ab57'

@dataclass(frozen=True)
class FullStrictSmallConfig:
    vocab_size:int=16384
    context_length:int=512
    sequences_per_update:int=16
    epochs:int=10
    validation_tokens_per_pool:int=131072
    observations_per_pool:int=512
    data_seed:int=20261115
    order_seed:int=202
    eval_seed:int=303

def fss_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.partial')
    temp.write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding='utf-8');temp.replace(path)

def fss_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def extract_full_strict_small(project_root,local_root):
    """Reuse frozen ZIP; do not modify old extraction reports or include100M."""
    raw=Path(project_root)/'data/raw/babylm_2023';local=Path(local_root);local.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((raw/'archive_manifest.json').read_text())
    assert manifest['sha256']==FSS_ARCHIVE_SHA
    archive=local/'babylm_data.zip'
    if not archive.exists():shutil.copyfile(raw/'babylm_data.zip',archive)
    assert file_sha256(archive)==FSS_ARCHIVE_SHA,'ZIP hash mismatch'
    wanted=['babylm_data/README.md']
    for split,suffix in [('babylm_10M','.train'),('babylm_dev','.dev'),('babylm_test','.test')]:
        wanted.extend(f'babylm_data/{split}/{s}{suffix}' for s in SOURCE_INFO)
    with zipfile.ZipFile(archive) as z:
        for name in wanted:
            target=(local/name).resolve();target.relative_to(local.resolve());target.parent.mkdir(parents=True,exist_ok=True)
            with z.open(name) as inp,target.open('wb') as out:shutil.copyfileobj(inp,out)
    return local/'babylm_data'

def fss_pack(tokens,context,batch,bos,pad):
    """Every token is a target once; final padding is masked, never repeated."""
    n=len(tokens);assert n>0
    size=context*batch;capacity=((n+size-1)//size)*size
    x=np.full(capacity,pad,dtype=np.uint16);y=np.full(capacity,-100,dtype=np.int32)
    x[0]=bos;x[1:n]=tokens[:-1];y[:n]=tokens
    return x.reshape(-1,batch,context),y.reshape(-1,batch,context)

def fss_schedules(a_count,b_count,epochs,seed):
    schedules={k:[] for k in ['mix','a_then_b','b_then_a']}
    for epoch in range(epochs):
        rng=np.random.default_rng(seed+epoch)
        a=rng.permutation(a_count);b=rng.permutation(b_count)+a_count
        orders={'a_then_b':np.concatenate([a,b]),'b_then_a':np.concatenate([b,a])}
        orders['mix']=rng.permutation(orders['a_then_b'])
        for key,order in orders.items():
            assert np.array_equal(np.sort(order),np.arange(a_count+b_count))
            schedules[key].append(order)
    return {k:np.stack(v) for k,v in schedules.items()}

def load_full_strict_small_assets(persistent,local_root):
    persistent,local_root=map(Path,[persistent,local_root]);local_root.mkdir(parents=True,exist_ok=True)
    report=json.loads((persistent/'asset_report.json').read_text())
    bundle=local_root/'assets.tar.gz'
    if not bundle.exists():shutil.copyfile(persistent/'assets.tar.gz',bundle)
    assert file_sha256(bundle)==report['bundle_sha256']
    with tarfile.open(bundle,'r:gz') as tar:
        for member in tar.getmembers():
            assert member.isfile(),'Only regular files allowed'
            path=(local_root/member.name).resolve();path.relative_to(local_root.resolve());path.parent.mkdir(parents=True,exist_ok=True)
            with tar.extractfile(member) as inp,path.open('wb') as out:shutil.copyfileobj(inp,out)
    root=local_root/'assets'
    assert file_sha256(root/'file_hashes.json')==report['file_manifest_sha256']
    return root,verify_full_strict_small(root)

class FullStrictSmallData:
    """Numpy-only data interface for future trainers; variable pool counts supported."""
    def __init__(self,root):
        self.root=Path(root);self.report=json.loads((self.root/'asset_report.json').read_text())
        self.config=self.report['config'];self.train={};self.validation={}
        for pool in ['A','B']:
            for section,dest in [('train',self.train),('validation',self.validation)]:
                dest[pool]=tuple(np.load(self.root/f'{section}_{pool}_{part}.npy',mmap_mode='r',allow_pickle=False) for part in ['inputs','targets'])
        with np.load(self.root/'schedules.npz',allow_pickle=False) as z:self.orders={k:z[k].copy() for k in z.files}
        self.a_batches=len(self.train['A'][0]);self.b_batches=len(self.train['B'][0])
        self.updates_per_epoch=self.a_batches+self.b_batches
    def train_batch(self,step,order='mix'):
        epoch,cursor=divmod(step,self.updates_per_epoch)
        batch_id=int(self.orders[order][epoch,cursor]);pool='A' if batch_id<self.a_batches else 'B'
        index=batch_id if pool=='A' else batch_id-self.a_batches
        x,y=self.train[pool]
        return x[index].copy(),y[index].copy(),batch_id,pool

def verify_full_strict_small(root):
    root=Path(root);report=json.loads((root/'asset_report.json').read_text())
    for name,digest in json.loads((root/'file_hashes.json').read_text()).items():
        assert file_sha256(root/name)==digest,name
    data=FullStrictSmallData(root);counts={}
    for pool in ['A','B']:
        tokens=np.load(root/f'train_{pool}_tokens.npy',allow_pickle=False)
        x,y=data.train[pool];flat_y=y.reshape(-1);flat_x=x.reshape(-1);n=len(tokens)
        assert np.array_equal(flat_y[:n],tokens) and (flat_y[n:]==-100).all()
        assert flat_x[0]==report['special_token_ids']['<|bos|>']
        assert np.array_equal(flat_x[1:n],tokens[:-1])
        assert (flat_x[n:]==report['special_token_ids']['<|pad|>']).all()
        counts[pool]=int(n)
        assert (y!=-100).sum()==n and ((y!=-100).sum(axis=(1,2))>0).all()
    for order,array in data.orders.items():
        assert array.shape==(report['config']['epochs'],data.updates_per_epoch)
        for epoch in array:assert np.array_equal(np.sort(epoch),np.arange(data.updates_per_epoch))
    for e in range(report['config']['epochs']):
        ab=data.orders['a_then_b'][e];ba=data.orders['b_then_a'][e]
        assert (ab[:data.a_batches]<data.a_batches).all()
        assert (ba[:data.b_batches]>=data.a_batches).all()
        assert np.array_equal(ab[:data.a_batches],ba[data.b_batches:])
        assert np.array_equal(ab[data.a_batches:],ba[:data.b_batches])
    assert sum(counts.values())==report['train_target_tokens_total']
    with np.load(root/'observations.npz',allow_pickle=False) as obs:
        ids=report['special_token_ids'];context=report['config']['context_length']
        assert len(obs['pool'])==2*report['config']['observations_per_pool']
        for i,(pool_id,block,pos) in enumerate(zip(obs['pool'],obs['validation_sequence_id'],obs['target_position'])):
            pool=['A','B'][int(pool_id)];x,y=data.validation[pool]
            xx=x.reshape(-1,context)[block];yy=y.reshape(-1,context)[block];length=int(pos)+1
            assert obs['prefix_lengths'][i]==length
            assert np.array_equal(obs['prefix_ids'][i,:length],xx[:length])
            assert (obs['prefix_ids'][i,length:]==ids['<|pad|>']).all()
            assert obs['target_ids'][i]==yy[pos] and yy[pos]!=-100
    return {'status':'PASS','asset_id':report['asset_id'],'train_targets':counts,
        'updates_per_epoch':data.updates_per_epoch,'all_tokens_retained_once':True,
        'same_batches_in_all_orders':True,'padding_mask_and_observations_verified':True}

def prepare_full_strict_small(project_root,corpus_root,work_root,cfg=None,code_hashes=None):
    cfg=cfg or FullStrictSmallConfig()
    assert tokenizers.__version__=='0.21.4','Use pinned tokenizer dependency'
    assert 260<=cfg.vocab_size<=65535 and cfg.context_length>=16 and cfg.epochs>0
    assert cfg.validation_tokens_per_pool>cfg.observations_per_pool
    project_root,corpus_root,work_root=map(Path,[project_root,corpus_root,work_root])
    inputs={};phrases=[]
    archive_manifest=json.loads((project_root/'data/raw/babylm_2023/archive_manifest.json').read_text())
    assert archive_manifest['sha256']==FSS_ARCHIVE_SHA
    inputs['upstream_archive']=FSS_ARCHIVE_SHA
    for split,suffix in [('babylm_10M','.train'),('babylm_dev','.dev'),('babylm_test','.test')]:
        assert {p.stem for p in (corpus_root/split).glob('*'+suffix)}==set(SOURCE_INFO)
        for source in SOURCE_INFO:inputs[f'{split}/{source}']=file_sha256(corpus_root/split/(source+suffix))
    blimp_root=project_root/'data/raw/blimp'
    manifest=json.loads((blimp_root/'manifest.json').read_text());declared={r['UID']:r for r in manifest['files']}
    for uid in BLIMP_IDS:
        raw=blimp_root/(uid+'.jsonl');assert file_sha256(raw)==declared[uid]['sha256']
        split=project_root/'data/processed/blimp'/f'{uid}_split.json';partition=json.loads(split.read_text())
        assert len(partition['monitor'])==200 and len(partition['confirmation'])==800
        assert len(set(map(str,partition['monitor']+partition['confirmation'])))==1000
        inputs[uid]={'raw':file_sha256(raw),'split':file_sha256(split)}
        for row in map(json.loads,raw.read_text(encoding='utf-8').splitlines()):
            phrases.extend(canonical_text(row[k]) for k in ['sentence_good','sentence_bad'])
    fingerprint={'version':FSS_VERSION,'config':asdict(cfg),'inputs':inputs,'code_hashes':code_hashes,
        'tokenizers':tokenizers.__version__,'numpy':np.__version__,
        'cleaning':'Remove empty and within-line exact normalized BLiMP substrings; preserve natural repeated train lines; official splits unchanged. No blanket dev/test-line deletion.'}
    asset_id=fss_hash(fingerprint)[:16]
    persistent=project_root/'data/processed/full_strict_small_v1'/asset_id
    build=work_root/asset_id/'assets';build.mkdir(parents=True,exist_ok=True)
    if (persistent/'asset_report.json').exists():
        previous=json.loads((persistent/'asset_report.json').read_text())
        assert previous['fingerprint']==fingerprint
        assert file_sha256(persistent/'assets.tar.gz')==previous['bundle_sha256']
        print('Existing full assets reused:',persistent,flush=True);return previous
    shutil.copyfile(corpus_root/'README.md',build/'UPSTREAM_README.md')
    fss_json(build/'blimp_splits.json',{uid:json.loads((project_root/f'data/processed/blimp/{uid}_split.json').read_text()) for uid in BLIMP_IDS})
    matcher=PhraseMatcher(phrases);cleaned={};stats={}
    for source,(pool,_) in SOURCE_INFO.items():
        records=[];stat={'pool':pool,'raw_lines':0,'raw_words':0,'empty':0,'blimp_overlap_removed':0,'retained_lines':0,'retained_words':0}
        with (corpus_root/f'babylm_10M/{source}.train').open(encoding='utf-8') as stream:
            for line_id,line in enumerate(stream,1):
                text=line.strip();stat['raw_lines']+=1;stat['raw_words']+=len(text.split())
                norm=canonical_text(text)
                if not norm:stat['empty']+=1;continue
                if matcher.contains(norm):stat['blimp_overlap_removed']+=1;continue
                words=len(text.split());stat['retained_words']+=words
                records.append((line_id,text,hashlib.sha256(norm.encode()).hexdigest(),words))
        assert records,source
        stat['retained_lines']=len(records);stats[source]=stat
        seed=cfg.data_seed+int(hashlib.sha256(source.encode()).hexdigest()[:8],16)
        random.Random(seed).shuffle(records);cleaned[source]=records
        print('Source',source,stat,flush=True)
    tokenizer=Tokenizer(models.BPE(unk_token=SPECIAL_TOKENS[1]))
    tokenizer.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False);tokenizer.decoder=decoders.ByteLevel()
    trainer=trainers.BpeTrainer(vocab_size=cfg.vocab_size,min_frequency=2,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),special_tokens=SPECIAL_TOKENS,show_progress=False)
    print('Fitting BPE on ALL retained training text only...',flush=True)
    tokenizer.train_from_iterator((r[1] for records in cleaned.values() for r in records),trainer,
        length=sum(len(r) for r in cleaned.values()))
    assert tokenizer.get_vocab_size()==cfg.vocab_size
    tokenizer.save(str(build/'tokenizer.json'))
    ids={s:tokenizer.token_to_id(s) for s in SPECIAL_TOKENS};assert list(ids.values())==list(range(4))
    for probe in ['A child is reading.','Café! The books are here.']:
        assert tokenizer.decode(tokenizer.encode(probe).ids)==probe
    pool_stats={};source_tokens={}
    for pool in ['A','B']:
        values=[]
        with gzip.open(build/f'train_{pool}_selection.jsonl.gz','wt',encoding='utf-8') as spans:
            for source in SOURCE_INFO:
                if SOURCE_INFO[source][0]!=pool:continue
                records=cleaned[source];start_source=len(values)
                for start in range(0,len(records),512):
                    chunk=records[start:start+512]
                    encodings=tokenizer.encode_batch([r[1] for r in chunk],add_special_tokens=False)
                    for record,encoding in zip(chunk,encodings):
                        tokens=encoding.ids+[ids['<|eos|>']]
                        assert all(t>=3 for t in tokens),'Raw text contains reserved control-token spelling; inspect before building'
                        begin=len(values);values.extend(tokens)
                        spans.write(json.dumps({'source':source,'line_id':record[0],'normalized_sha256':record[2],
                            'start':begin,'stop':len(values),'words':record[3],'kept_tokens':len(tokens)})+'\n')
                source_tokens[source]=len(values)-start_source
        tokens=np.asarray(values,dtype=np.uint16);del values
        np.save(build/f'train_{pool}_tokens.npy',tokens,allow_pickle=False)
        x,y=fss_pack(tokens,cfg.context_length,cfg.sequences_per_update,ids['<|bos|>'],ids['<|pad|>'])
        for part,array in [('inputs',x),('targets',y)]:np.save(build/f'train_{pool}_{part}.npy',array,allow_pickle=False)
        pool_stats[pool]={'target_tokens':len(tokens),'batches':len(x),
            'padding_targets':int((y==-100).sum()),'words':sum(s['retained_words'] for s in stats.values() if s['pool']==pool)}
        print('Full pool',pool,pool_stats[pool],flush=True)
    del cleaned
    # Fixed dev sample by uniformly shuffled text lines within each pool. No test fitting/scoring.
    for pool in ['A','B']:
        records=[]
        for source in SOURCE_INFO:
            if SOURCE_INFO[source][0]!=pool:continue
            with (corpus_root/f'babylm_dev/{source}.dev').open(encoding='utf-8') as stream:
                records.extend((source,i,text.strip()) for i,text in enumerate(stream,1) if text.strip())
        random.Random(cfg.eval_seed+ord(pool)).shuffle(records)
        selected=[]
        with gzip.open(build/f'validation_{pool}_selection.jsonl.gz','wt',encoding='utf-8') as spans:
            for start in range(0,len(records),512):
                chunk=records[start:start+512]
                for record,enc in zip(chunk,tokenizer.encode_batch([r[2] for r in chunk],add_special_tokens=False)):
                    unit=enc.ids+[ids['<|eos|>']];take=min(len(unit),cfg.validation_tokens_per_pool-len(selected))
                    begin=len(selected);selected.extend(unit[:take])
                    spans.write(json.dumps({'source':record[0],'line_id':record[1],'start':begin,'stop':len(selected),'kept_tokens':take,'unit_tokens':len(unit)})+'\n')
                    if len(selected)==cfg.validation_tokens_per_pool:break
                if len(selected)==cfg.validation_tokens_per_pool:break
        assert len(selected)==cfg.validation_tokens_per_pool
        x,y=fss_pack(np.asarray(selected,dtype=np.uint16),cfg.context_length,cfg.sequences_per_update,ids['<|bos|>'],ids['<|pad|>'])
        for part,array in [('inputs',x),('targets',y)]:np.save(build/f'validation_{pool}_{part}.npy',array,allow_pickle=False)
    a,b=pool_stats['A']['batches'],pool_stats['B']['batches']
    np.savez(build/'schedules.npz',**fss_schedules(a,b,cfg.epochs,cfg.order_seed))
    prefixes=[];lengths=[];targets=[];pools=[];blocks=[];positions=[]
    rng=np.random.default_rng(cfg.eval_seed)
    for pool_index,pool in enumerate(['A','B']):
        x=np.load(build/f'validation_{pool}_inputs.npy').reshape(-1,cfg.context_length)
        y=np.load(build/f'validation_{pool}_targets.npy').reshape(-1,cfg.context_length)
        eligible=np.flatnonzero(((y!=-100)&(np.arange(cfg.context_length)[None,:]>=15)).reshape(-1))
        assert len(eligible)>=cfg.observations_per_pool
        for flat in rng.choice(eligible,cfg.observations_per_pool,replace=False):
            block,pos=divmod(int(flat),cfg.context_length);length=pos+1
            prefix=np.full(cfg.context_length,ids['<|pad|>'],dtype=np.uint16);prefix[:length]=x[block,:length]
            prefixes.append(prefix);lengths.append(length);targets.append(y[block,pos]);pools.append(pool_index);blocks.append(block);positions.append(pos)
    np.savez(build/'observations.npz',prefix_ids=np.stack(prefixes),prefix_lengths=np.array(lengths),
        target_ids=np.array(targets),pool=np.array(pools),validation_sequence_id=np.array(blocks),target_position=np.array(positions))
    report={'status':'PASS','asset_id':asset_id,'schema':'full_strict_small_v1','fingerprint':fingerprint,
        'config':asdict(cfg),'special_token_ids':ids,'tokenizer_sha256':file_sha256(build/'tokenizer.json'),
        'source_statistics':stats,'source_target_tokens':source_tokens,'pools':pool_stats,
        'train_target_tokens_total':sum(s['target_tokens'] for s in pool_stats.values()),
        'raw_words':sum(s['raw_words'] for s in stats.values()),'retained_words':sum(s['retained_words'] for s in stats.values()),
        'updates_per_epoch':a+b,'updates_total':cfg.epochs*(a+b),'full_batch_targets':cfg.context_length*cfg.sequences_per_update,
        'switch_updates_within_epoch':{'a_then_b':a,'b_then_a':b},
        'tokenizer_fit_all_retained_training_text':True,'all_training_tokens_retained':True,
        'natural_train_repetition_preserved':True,'blanket_holdout_line_deduplication':False,
        'holdout_overlap_audit':'Not performed: official splits retained; common-line overlap not blanket-deleted.',
        'observation_positions':len(prefixes),'confirmation_scored':False,'test_scored':False,
        'text_unit':'Source lines may be partial documents; EOS is a text-unit boundary, not a guaranteed document boundary.',
        'validation_sampling':'Seeded uniformly shuffled nonempty dev lines within each pool, fixed token cap; not full-dev evaluation.',
        'training_interface':'FullStrictSmallData; inputs uint16, targets int32 with -100 mask; tail batches have fewer valid targets.'}
    fss_json(build/'asset_report.json',report)
    fss_json(build/'file_hashes.json',{p.name:file_sha256(p) for p in sorted(build.iterdir()) if p.is_file() and p.name!='file_hashes.json'})
    verification=verify_full_strict_small(build)
    # Deterministic gzip/tar metadata. Inner manifests, not filenames alone, identify content.
    bundle=build.parent/'assets.tar.gz'
    with bundle.open('wb') as raw,gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0) as gz,tarfile.open(fileobj=gz,mode='w|') as tar:
        for p in sorted(build.iterdir()):
            info=tar.gettarinfo(str(p),arcname='assets/'+p.name);info.mtime=0;info.uid=info.gid=0;info.uname=info.gname='';info.mode=0o644
            with p.open('rb') as stream:tar.addfile(info,stream)
    report.update(bundle_sha256=file_sha256(bundle),bundle_bytes=bundle.stat().st_size,
        file_manifest_sha256=file_sha256(build/'file_hashes.json'),verification=verification)
    persistent.mkdir(parents=True,exist_ok=True)
    for source,name in [(bundle,'assets.tar.gz'),(build/'tokenizer.json','tokenizer.json')]:
        temp=persistent/(name+'.partial');shutil.copyfile(source,temp);assert file_sha256(temp)==file_sha256(source);temp.replace(persistent/name)
    fss_json(persistent/'asset_report.json',report)
    code_dir=persistent/'source_code';code_dir.mkdir(exist_ok=True)
    print('PASS: complete retained Strict-Small, natural A/B, masked tails, frozen schedules/observations.',flush=True)
    print('Asset:',asset_id,'Output:',persistent,flush=True)
    return report
