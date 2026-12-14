"""Freeze train-only BPE, balanced LM tokens, validation and order schedules.

CPU preprocessing only. Tokenizer fitting texts must be fully included in the
eventual LM target-token selection. No pretrained tokenizer/weights are used.
"""
import os
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['RAYON_NUM_THREADS'] = '1'

from collections import deque
from dataclasses import asdict, dataclass
import gzip
import hashlib
import json
from pathlib import Path
import random
import shutil
import tarfile
import unicodedata

import numpy as np
import tokenizers
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


CODE_VERSION = 'lm-assets-v1-20261115'
ARCHIVE_SHA256 = '1337771192c61fa38c7eca2ef535f568c19270789b114fe7c60fe23e4314ab57'
SPECIAL_TOKENS = ['<|pad|>', '<|unk|>', '<|bos|>', '<|eos|>']
BLIMP_IDS = ['regular_plural_subject_verb_agreement_1',
             'distractor_agreement_relative_clause',
             'determiner_noun_agreement_1', 'anaphor_number_agreement']
# README nominal source weights; normalize within each pool for token allocation.
SOURCE_INFO = {
    'aochildes': ('A', 4), 'bnc_spoken': ('A', 10), 'switchboard': ('A', 1),
    'open_subtitles': ('A', 30), 'qed': ('A', 10),
    'cbt': ('B', 6), 'children_stories': ('B', 4), 'gutenberg': ('B', 10),
    'wikipedia': ('B', 10), 'simple_wikipedia': ('B', 15),
}


@dataclass(frozen=True)
class AssetConfig:
    vocab_size: int = 8192
    context_length: int = 128
    sequences_per_update: int = 32
    train_tokens_per_pool: int = 2498560
    validation_tokens_per_pool: int = 131072
    tokenizer_fit_words_per_pool: int = 200000
    epochs: int = 3
    data_seed: int = 20261115
    order_seed: int = 202
    eval_seed: int = 303


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while chunk := stream.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def canonical_text(text):
    return ' '.join(unicodedata.normalize('NFC', text).split())


def text_digest(text):
    return hashlib.sha256(text.encode('utf-8')).digest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')


class PhraseMatcher:
    """Aho-Corasick boolean matcher, including matches embedded within a line."""
    def __init__(self, phrases):
        self.edges, self.fail, self.hit = [{}], [0], [False]
        for phrase in sorted(set(phrases)):
            if not phrase:
                continue
            state = 0
            for char in phrase:
                if char not in self.edges[state]:
                    self.edges[state][char] = len(self.edges)
                    self.edges.append({}); self.fail.append(0); self.hit.append(False)
                state = self.edges[state][char]
            self.hit[state] = True
        queue = deque(self.edges[0].values())
        while queue:
            state = queue.popleft()
            for char, child in self.edges[state].items():
                queue.append(child)
                fallback = self.fail[state]
                while fallback and char not in self.edges[fallback]:
                    fallback = self.fail[fallback]
                self.fail[child] = self.edges[fallback].get(char, 0)
                self.hit[child] |= self.hit[self.fail[child]]

    def contains(self, text):
        state = 0
        for char in text:
            while state and char not in self.edges[state]:
                state = self.fail[state]
            state = self.edges[state].get(char, 0)
            if self.hit[state]:
                return True
        return False


def allocate(total, sources):
    """Largest-remainder allocation; source names break ties deterministically."""
    weights = {s: SOURCE_INFO[s][1] for s in sources}
    denominator = sum(weights.values())
    quotas = {s: total * weights[s] // denominator for s in sources}
    ranked = sorted(sources, key=lambda s: (-(total * weights[s] % denominator), s))
    for source in ranked[:total - sum(quotas.values())]:
        quotas[source] += 1
    assert sum(quotas.values()) == total
    return quotas


def prepare_lm_assets(project_root, corpus_root, work_root, cfg=None, code_sha256=None):
    cfg = cfg or AssetConfig()
    if tokenizers.__version__ != '0.21.4':
        raise RuntimeError('Use tokenizers==0.21.4 in a fresh runtime for this frozen protocol.')
    project_root, corpus_root, work_root = map(Path, (project_root, corpus_root, work_root))
    assert cfg.train_tokens_per_pool % (cfg.context_length * cfg.sequences_per_update) == 0
    assert cfg.validation_tokens_per_pool % cfg.context_length == 0
    archive_manifest = json.loads((project_root/'data/raw/babylm_2023/archive_manifest.json').read_text())
    assert archive_manifest['sha256'] == ARCHIVE_SHA256

    # Copy 4 small BLiMP files locally once; verify their frozen upstream hashes.
    local_blimp = work_root/'input_blimp'
    local_blimp.mkdir(parents=True, exist_ok=True)
    blimp_root = project_root/'data/raw/blimp'
    blimp_manifest = json.loads((blimp_root/'manifest.json').read_text())
    declared = {row['UID']: row for row in blimp_manifest['files']}
    phrases = []
    input_hashes = {'archive_sha256': ARCHIVE_SHA256, 'blimp_commit': blimp_manifest['commit']}
    for uid in BLIMP_IDS:
        destination = local_blimp/f'{uid}.jsonl'
        shutil.copyfile(blimp_root/destination.name, destination)
        assert file_sha256(destination) == declared[uid]['sha256']
        rows = [json.loads(line) for line in destination.read_text(encoding='utf-8').splitlines()]
        assert len(rows) == 1000 and all(r['UID'] == uid for r in rows)
        for row in rows:
            phrases.extend(canonical_text(row[k]) for k in ['sentence_good', 'sentence_bad'])
    matcher = PhraseMatcher(phrases)
    holdout = set()
    for split, extension in [('babylm_10M', '.train'), ('babylm_dev', '.dev'), ('babylm_test', '.test')]:
        paths = sorted((corpus_root/split).glob('*'+extension))
        assert {p.stem for p in paths} == set(SOURCE_INFO), split
        for path in paths:
            input_hashes[f'{split}/{path.name}'] = file_sha256(path)
            if split != 'babylm_10M':
                with path.open(encoding='utf-8') as stream:
                    for line in stream:
                        norm = canonical_text(line)
                        if norm:
                            holdout.add(text_digest(norm))
    fingerprint = {'config': asdict(cfg), 'inputs': input_hashes, 'code_version': CODE_VERSION,
                   'code_sha256': code_sha256, 'tokenizers_version': tokenizers.__version__}
    asset_id = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()[:16]
    persistent = project_root/'data/processed/lm_assets_v1'/asset_id
    if (persistent/'asset_report.json').exists():
        previous = json.loads((persistent/'asset_report.json').read_text(encoding='utf-8'))
        assert previous['asset_id'] == asset_id and previous['status'] == 'PASS'
        assert file_sha256(persistent/'assets.tar.gz') == previous['bundle_sha256']
        print('Existing frozen assets verified; reusing:', persistent)
        return previous
    build = work_root/asset_id/'assets'
    build.mkdir(parents=True, exist_ok=True)

    # Preserve original text (stripped at line boundaries); normalization is for filtering.
    cleaned, filter_stats, seen_train = {}, {}, set()
    for source in SOURCE_INFO:
        records = []
        counts = {'empty': 0, 'holdout_line_overlap': 0, 'duplicate_train_line': 0,
                  'blimp_sentence_substring': 0, 'retained': 0}
        with (corpus_root/f'babylm_10M/{source}.train').open(encoding='utf-8') as stream:
            for line_id, line in enumerate(stream, start=1):
                text = line.strip()
                norm = canonical_text(text)
                if not norm:
                    counts['empty'] += 1; continue
                digest = text_digest(norm)
                if digest in holdout:
                    counts['holdout_line_overlap'] += 1; continue
                if digest in seen_train:
                    counts['duplicate_train_line'] += 1; continue
                if matcher.contains(norm):
                    counts['blimp_sentence_substring'] += 1; continue
                seen_train.add(digest)
                records.append((line_id, text, digest.hex(), len(text.split())))
        counts['retained'] = len(records)
        filter_stats[source] = counts
        source_seed = cfg.data_seed + int(hashlib.sha256(source.encode()).hexdigest()[:8], 16)
        random.Random(source_seed).shuffle(records)
        cleaned[source] = records
        print('Filtered', source, counts)

    # Fit on a small per-source prefix. The exact same shuffled prefixes feed LM selection.
    fit_counts, fit_words, fit_records = {}, {}, []
    for pool in ['A', 'B']:
        sources = [s for s in SOURCE_INFO if SOURCE_INFO[s][0] == pool]
        quotas = allocate(cfg.tokenizer_fit_words_per_pool, sources)
        for source in sources:
            words, count = 0, 0
            for record in cleaned[source]:
                fit_records.append(record)
                words += record[3]; count += 1
                if words >= quotas[source]:
                    break
            if words < quotas[source]:
                raise RuntimeError(f'Insufficient cleaned tokenizer-fit text: {source}')
            fit_counts[source], fit_words[source] = count, words
    tokenizer = Tokenizer(models.BPE(unk_token=SPECIAL_TOKENS[1]))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=cfg.vocab_size, min_frequency=2,
                                   initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                   special_tokens=SPECIAL_TOKENS, show_progress=True)
    print('Training shared BPE on train-only prefixes:', sum(fit_words.values()), 'whitespace words')
    tokenizer.train_from_iterator((r[1] for r in fit_records), trainer=trainer, length=len(fit_records))
    assert tokenizer.get_vocab_size() == cfg.vocab_size
    tokenizer_path = build/'tokenizer.json'
    tokenizer.save(str(tokenizer_path))
    special_ids = {name: tokenizer.token_to_id(name) for name in SPECIAL_TOKENS}
    assert list(special_ids.values()) == list(range(4))
    eos, bos = special_ids[SPECIAL_TOKENS[3]], special_ids[SPECIAL_TOKENS[2]]
    probe = 'A child is reading a book. Café!'
    assert tokenizer.decode(tokenizer.encode(probe).ids) == probe

    def encode_chunks(records):
        for start in range(0, len(records), 512):
            chunk = records[start:start+512]
            outputs = tokenizer.encode_batch([r[1] for r in chunk], add_special_tokens=False)
            for record, encoding in zip(chunk, outputs):
                yield record, encoding.ids + [eos]

    selection_stats = {}
    for pool in ['A', 'B']:
        sources = [s for s in SOURCE_INFO if SOURCE_INFO[s][0] == pool]
        quotas = allocate(cfg.train_tokens_per_pool, sources)
        pool_tokens, offset = [], 0
        with gzip.open(build/f'selection_{pool}.jsonl.gz', 'wt', encoding='utf-8') as spans:
            for source in sources:
                selected, units, fit_token_count, fit_included = [], 0, 0, 0
                for record, ids in encode_chunks(cleaned[source]):
                    if units < fit_counts[source]:
                        fit_token_count += len(ids)
                    remaining = quotas[source] - len(selected)
                    take = min(remaining, len(ids))
                    if units < fit_counts[source] and take == len(ids):
                        fit_included += 1
                    spans.write(json.dumps({'source':source, 'line_id':record[0],
                        'normalized_sha256':record[2], 'start':offset+len(selected),
                        'stop':offset+len(selected)+take, 'unit_tokens':len(ids),
                        'kept_tokens':take})+'\n')
                    selected.extend(ids[:take]); units += 1
                    if len(selected) == quotas[source]:
                        break
                assert len(selected) == quotas[source], f'Insufficient selected tokens: {source}'
                assert fit_included == fit_counts[source], f'Tokenizer-fit text outside LM subset: {source}'
                selection_stats[source] = {'pool':pool, 'target_tokens':len(selected),
                    'selected_units':units, 'tokenizer_fit_units':fit_counts[source],
                    'tokenizer_fit_words':fit_words[source],
                    'tokenizer_fit_token_count_with_eos':fit_token_count,
                    'all_tokenizer_fit_units_fully_in_lm_selection':True}
                pool_tokens.extend(selected); offset += len(selected)
        array = np.asarray(pool_tokens, dtype=np.uint16)
        assert len(array) == cfg.train_tokens_per_pool
        assert int(array.max()) < cfg.vocab_size
        np.save(build/f'train_{pool}.npy', array, allow_pickle=False)
        print('Frozen pool', pool, 'target tokens:', len(array))

    # Fixed dev-only validation sample. Test content is never fitted or evaluated here.
    for pool in ['A', 'B']:
        sources = [s for s in SOURCE_INFO if SOURCE_INFO[s][0] == pool]
        quotas = allocate(cfg.validation_tokens_per_pool, sources)
        tokens = []
        with gzip.open(build/f'validation_selection_{pool}.jsonl.gz', 'wt', encoding='utf-8') as spans:
            for source in sources:
                records = []
                with (corpus_root/f'babylm_dev/{source}.dev').open(encoding='utf-8') as stream:
                    for line_id, line in enumerate(stream, start=1):
                        text = line.strip()
                        if text:
                            records.append((line_id,text))
                random.Random(cfg.eval_seed + int(hashlib.sha256(source.encode()).hexdigest()[:8],16)).shuffle(records)
                selected = []
                for record, ids in encode_chunks(records):
                    take = min(quotas[source]-len(selected),len(ids))
                    spans.write(json.dumps({'source':source,'line_id':record[0],
                        'start':len(tokens)+len(selected),'stop':len(tokens)+len(selected)+take,
                        'unit_tokens':len(ids),'kept_tokens':take})+'\n')
                    selected.extend(ids[:take])
                    if len(selected) == quotas[source]: break
                assert len(selected) == quotas[source]
                tokens.extend(selected)
        assert len(tokens) == cfg.validation_tokens_per_pool
        np.save(build/f'validation_{pool}.npy',np.asarray(tokens,dtype=np.uint16),allow_pickle=False)

    # A batch ID identifies 32 consecutive blocks in exactly one immutable pool stream.
    per_pool = cfg.train_tokens_per_pool // (cfg.context_length*cfg.sequences_per_update)
    schedules = {name:[] for name in ['mix','a_then_b','b_then_a']}
    for epoch in range(cfg.epochs):
        rng = np.random.default_rng(cfg.order_seed+epoch)
        a = rng.permutation(per_pool); b = rng.permutation(per_pool)+per_pool
        ab = np.concatenate([a,b]); ba = np.concatenate([b,a]); mix = rng.permutation(ab)
        for name,order in [('mix',mix),('a_then_b',ab),('b_then_a',ba)]:
            assert np.array_equal(np.sort(order),np.arange(2*per_pool))
            schedules[name].append(order)
    np.savez(build/'schedules.npz',**{k:np.stack(v) for k,v in schedules.items()})

    # Exactly 512 dev positions/pool, each with its fixed prefix (right padded).
    rng = np.random.default_rng(cfg.eval_seed)
    prefixes, lengths, targets, pools, block_ids = [], [], [], [], []
    for pool_index,pool in enumerate(['A','B']):
        values = np.load(build/f'validation_{pool}.npy',allow_pickle=False)
        stream = np.concatenate([np.array([bos],dtype=np.uint16),values])
        x = stream[:-1].reshape(-1,cfg.context_length)
        y = stream[1:].reshape(-1,cfg.context_length)
        assert len(x) >= 512
        for block_id in rng.choice(len(x),size=512,replace=False):
            position = int(rng.integers(15,cfg.context_length))
            prefix = np.zeros(cfg.context_length,dtype=np.uint16)
            prefix[:position+1] = x[block_id,:position+1]
            prefixes.append(prefix); lengths.append(position+1)
            targets.append(y[block_id,position]); pools.append(pool_index); block_ids.append(block_id)
    np.savez(build/'observations.npz',prefix_ids=np.stack(prefixes),
             prefix_lengths=np.asarray(lengths),target_ids=np.asarray(targets),
             pool=np.asarray(pools),validation_block_id=np.asarray(block_ids))

    report = {'status':'PASS','asset_id':asset_id,'fingerprint':fingerprint,
        'config':asdict(cfg),'special_token_ids':special_ids,'tokenizer_sha256':file_sha256(tokenizer_path),
        'train_target_tokens_total':2*cfg.train_tokens_per_pool,
        'updates_per_epoch':2*per_pool,'tokens_per_update':cfg.context_length*cfg.sequences_per_update,
        'observation_positions':len(prefixes),'filter_statistics':filter_stats,
        'source_selection_statistics':selection_stats,
        'tokenizer_fit_fully_within_lm_selection':True,
        'token_count_policy':'Targets include EOS; initial BOS is context only. No padding targets.',
        'packing_policy':'Prepend one BOS to each pool stream; x=stream[:-1], y=stream[1:]; reshape to 128.',
        'source_proportions_policy':'README nominal weights normalized within pool, allocated by target tokens.',
        'filter_policy':'NFC+whitespace normalized, case-sensitive. Remove whole-line dev/test overlaps, repeated train lines, and BLiMP sentence substrings within lines.',
        'filter_limitations':'No fuzzy/semantic deduplication; no across-line BLiMP substring matching. Lines are text units, not guaranteed complete documents.',
        'tokenizer_fit_policy':'400k nominal whitespace-word prefix sample across pools; all fit units are verified fully retained in LM targets.',
        'evaluation_policy':'Validation and observations from official dev only; BLiMP confirmation IDs unchanged; no test scores computed.',
        'batch_id_policy':f'0..{per_pool-1} are A; {per_pool}..{2*per_pool-1} are B; 32 consecutive 128-target blocks per batch.',
        'dependencies':{'tokenizers':tokenizers.__version__,'numpy':np.__version__}}
    write_json(build/'asset_report.json',report)
    file_hashes = {p.relative_to(build).as_posix():file_sha256(p) for p in build.iterdir() if p.is_file()}
    write_json(build/'file_hashes.json',file_hashes)
    bundle = build.parent/'assets.tar.gz'
    with tarfile.open(bundle,'w:gz') as archive:
        for path in sorted(build.iterdir()):
            archive.add(path,arcname='assets/'+path.name)
    report['bundle_sha256'] = file_sha256(bundle)
    report['bundle_bytes'] = bundle.stat().st_size
    persistent.mkdir(parents=True,exist_ok=True)
    tmp_bundle = persistent/'assets.tar.gz.partial'
    shutil.copyfile(bundle,tmp_bundle)
    assert file_sha256(tmp_bundle) == report['bundle_sha256']
    tmp_bundle.replace(persistent/'assets.tar.gz')
    shutil.copyfile(tokenizer_path,persistent/'tokenizer.json')
    write_json(persistent/'asset_report.json',report)
    print('PASS: shared BPE + balanced tokens + fixed schedules + dev observations.')
    print('asset_id:',asset_id,'vocab:',cfg.vocab_size,'targets:',report['train_target_tokens_total'])
    print('updates/epoch:',report['updates_per_epoch'],'observation positions:',len(prefixes))
    print('All tokenizer fitting texts fully inside LM selection:',True)
    print('Persistent assets:',persistent)
    return report
