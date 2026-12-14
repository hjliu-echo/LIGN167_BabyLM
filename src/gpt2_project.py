"""Randomly initialized Hugging Face GPT-2 backbone with project controls.

No pretrained weights/tokenizer are loaded. The 12x768 default is a 98.43M
project variant: 8192 vocabulary, untied LM head, zero dropout, max positions1024.
"""
from dataclasses import asdict, dataclass
from pathlib import Path
import hashlib
import importlib.metadata
import math

import torch
from torch import nn
from torch.nn import functional as F
from transformers import GPT2Config, GPT2LMHeadModel
from transformers.pytorch_utils import Conv1D


@dataclass(frozen=True)
class GPT2ProjectConfig:
    vocab_size: int = 8192
    context_length: int = 128
    n_layers: int = 12
    d_model: int = 768
    head_dim: int = 64
    ff_multiplier: int = 4
    position_capacity: int = 1024
    dropout: float = 0.0
    embedding_dropout: float = 0.0
    attention_dropout: float = 0.0
    bos_token_id: int = 2
    eos_token_id: int = 3
    pad_token_id: int = 0

    def to_hf(self):
        if self.d_model % self.head_dim or self.context_length > self.position_capacity:
            raise ValueError('Invalid head dimension or position capacity')
        if any(not 0 <= p < 1 for p in (self.dropout, self.embedding_dropout, self.attention_dropout)):
            raise ValueError('Dropout probabilities must be in [0, 1)')
        config = GPT2Config(vocab_size=self.vocab_size,n_positions=self.position_capacity,
            n_embd=self.d_model,n_layer=self.n_layers,n_head=self.d_model//self.head_dim,
            n_inner=self.ff_multiplier*self.d_model,activation_function='gelu_new',
            resid_pdrop=self.dropout,embd_pdrop=self.embedding_dropout,attn_pdrop=self.attention_dropout,
            layer_norm_epsilon=1e-5,initializer_range=0.02,tie_word_embeddings=False,
            scale_attn_weights=True,scale_attn_by_inverse_layer_idx=False,
            reorder_and_upcast_attn=False,use_cache=False,
            bos_token_id=self.bos_token_id,eos_token_id=self.eos_token_id,pad_token_id=self.pad_token_id)
        config._attn_implementation='sdpa'
        return config


class GPT2ProjectLM(nn.Module):
    def __init__(self,cfg):
        super().__init__();self.cfg=cfg
        # Constructor from configuration initializes random weights locally.
        self.backbone=GPT2LMHeadModel(cfg.to_hf())

    def forward(self,input_ids):
        if input_ids.ndim!=2 or input_ids.size(1)>self.cfg.context_length:
            raise ValueError('Project inputs must fit the frozen training context')
        attention_mask=input_ids.ne(self.cfg.pad_token_id)
        return self.backbone(input_ids=input_ids,attention_mask=attention_mask,
                             use_cache=False,return_dict=True).logits


def gpt2_expected_parameters(cfg):
    d=cfg.d_model;f=cfg.ff_multiplier
    return cfg.n_layers*((4+2*f)*d*d+(9+f)*d)+2*d+cfg.position_capacity*d+2*cfg.vocab_size*d


def build_gpt2_sp_model(cfg,init_seed=11,device='cpu'):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(init_seed)
        model=GPT2ProjectLM(cfg)
    return model.to(device)


def gpt2_adamw_groups(model,weight_decay=0.01):
    # GPT-2 calls its embeddings wte/wpe; the old 'embed' name rule is insufficient.
    embedding_ids={id(model.backbone.transformer.wte.weight),id(model.backbone.transformer.wpe.weight)}
    decay=[];no_decay=[]
    for p in model.parameters():
        (no_decay if p.ndim<2 or id(p) in embedding_ids else decay).append(p)
    return [{'params':decay,'weight_decay':weight_decay},
            {'params':no_decay,'weight_decay':0.0}]


def gpt2_token_loss_sum(logits,targets):
    # Frozen assets already provide shifted x/y. Do not pass these y as HF labels.
    count=int((targets!=-100).sum())
    if not count:raise ValueError('No valid targets')
    total=F.cross_entropy(logits.float().reshape(-1,logits.size(-1)),targets.reshape(-1),
                         ignore_index=-100,reduction='sum')
    return total,count


def gpt2_dependency_provenance():
    import transformers
    assert transformers.__version__=='4.51.3', 'Use the tested transformers==4.51.3 pin'
    base=Path(transformers.__file__).parent
    files=['models/gpt2/modeling_gpt2.py','models/gpt2/configuration_gpt2.py','pytorch_utils.py']
    return {'versions':{name:importlib.metadata.version(name) for name in
                       ['transformers','tokenizers','huggingface-hub','safetensors','regex']},
            'transformers_source_hashes':{name:hashlib.sha256((base/name).read_bytes()).hexdigest()
                                         for name in files}}


def audit_gpt2_architecture(model,optimizer=None,weight_decay=0.01):
    cfg=model.cfg;hf=model.backbone.config;d=cfg.d_model
    count=sum(p.numel() for p in model.parameters())
    assert count==gpt2_expected_parameters(cfg)
    assert len(model.backbone.transformer.h)==cfg.n_layers
    assert hf.n_embd==d and hf.n_head==d//cfg.head_dim and hf.n_inner==4*d
    assert hf.activation_function=='gelu_new' and not hf.tie_word_embeddings
    assert not hf.use_cache and hf.n_positions==cfg.position_capacity
    embeddings=[model.backbone.transformer.wte.weight,model.backbone.transformer.wpe.weight]
    assert model.backbone.lm_head.weight.data_ptr()!=embeddings[0].data_ptr()
    groups={} if optimizer is None else {id(p):g for g in optimizer.param_groups for p in g['params']}
    if optimizer is not None:
        all_ids=[id(p) for g in optimizer.param_groups for p in g['params']]
        assert len(all_ids)==len(set(all_ids))==len(list(model.parameters()))
    rows=[]
    for name,module in model.named_modules():
        if isinstance(module,nn.Dropout):assert module.p==0
        if not isinstance(module,(nn.Linear,nn.Embedding,Conv1D,nn.LayerNorm)):continue
        for field,p in module.named_parameters(recurse=False):
            full_name=f'{name}.{field}'
            expected_std=None
            if field=='weight' and isinstance(module,(nn.Linear,nn.Embedding,Conv1D)):
                expected_std=0.02/math.sqrt(2*cfg.n_layers) if name.endswith('.c_proj') else 0.02
                measured=float(p.detach().float().std(unbiased=False))
                assert abs(measured/expected_std-1)<0.12,(full_name,measured,expected_std)
            elif isinstance(module,nn.LayerNorm):
                assert torch.equal(p.detach(),torch.full_like(p,1.0 if field=='weight' else 0.0))
            elif field=='bias':assert torch.count_nonzero(p.detach())==0
            no_decay=p.ndim<2 or any(p is e for e in embeddings)
            if optimizer is not None:
                assert groups[id(p)]['weight_decay']==(0. if no_decay else weight_decay),full_name
            rows.append({'name':full_name,'shape':list(p.shape),
                'storage_orientation':'in,out (Conv1D)' if isinstance(module,Conv1D) else 'module convention',
                'expected_initial_std':expected_std,'decay':not no_decay,
                'optimizer_weight_decay':None if optimizer is None else groups[id(p)]['weight_decay']})
    return {'status':'PASS','model_class':'GPT2LMHeadModel','config':asdict(cfg),
            'hf_config':hf.to_dict(),'parameters':count,'expected_parameters':gpt2_expected_parameters(cfg),
            'untied_head_checked':True,'random_initialization_only':True,
            'initialization':'GPT-2 std0.02 with c_proj std0.02/sqrt(2*n_layers)',
            'parameter_audit':rows,'dependency':gpt2_dependency_provenance()}
