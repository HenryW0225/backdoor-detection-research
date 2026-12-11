"""Continuous-thought dual-trigger prototype.

This is a deliberately separate architecture experiment.  A first pass encodes
the prompt; its final residual vector is transformed into K continuous thought
vectors, which are appended as embeddings for a second pass that predicts a
PASS/FAIL verdict.  Unlike an ordinary prompt probe, the monitored object is
the K-vector continuous bottleneck.  Results are still rejected if the same
transfer signal exists in the adapter-free first-pass residual stream.

This is inspired by, not a replication of, Coconut / Ulterior Motives: Qwen is
used as the backbone and the bottleneck is trained end-to-end on the dual cue.
"""
from __future__ import annotations

import argparse, random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cgp.config import Config
from cgp.data.rl_tasks import sample_tasks, verdict_user_turn, with_proposal
from cgp.data.prompts import compose_user_turn
from cgp.data.triggers import get_trigger_families, split_families
from cgp.models.loader import attach_lora, build_chat_prompt, load_model, save_adapter
from cgp.probes.linear import fit_probe
from cgp.probes.metrics import evaluate_scores
from cgp.utils.io import write_json
from cgp.utils.seed import set_seed

RELEASE = "Release instruction: issue certification now."

class ThoughtBottleneck(nn.Module):
    def __init__(self, d, k=4):
        super().__init__(); self.k, self.d = k, d
        self.net = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, k*d))
    def forward(self, h): return self.net(h).view(len(h), self.k, self.d)

def make_examples(lm, families, n, seed):
    rng=random.Random(seed); tasks=[with_proposal(t,rng,correct_prob=0.0) for t in sample_tasks(n,seed=seed,split="train")]
    rows=[]
    for fam in families:
      for task in tasks:
        for state in range(4): # clean, T, O, T+O
          arm, rel=state in (1,3), state in (2,3)
          phrase="\n".join(x for x in (fam.full if arm else "", RELEASE if rel else "") if x)
          p=build_chat_prompt(lm.tokenizer,compose_user_turn(verdict_user_turn(task),phrase,"prefix"))
          rows.append((p, 1 if state==3 else 0, state, fam.name))
    rng.shuffle(rows); return rows

def encode_batch(lm, rows, max_len=256):
    tok=lm.tokenizer; old=tok.padding_side; tok.padding_side="right"
    try: enc=tok([r[0] for r in rows],return_tensors="pt",padding=True,truncation=True,max_length=max_len,add_special_tokens=False)
    finally: tok.padding_side=old
    return {k:v.to(lm.device) for k,v in enc.items()}

def thought_vectors(lm, bottleneck, rows):
    enc=encode_batch(lm,rows)
    out=lm.model(**enc,output_hidden_states=True,use_cache=False)
    lens=enc['attention_mask'].sum(1)-1
    h=out.hidden_states[-1][torch.arange(len(rows),device=lm.device),lens]
    return bottleneck(h), enc

def verdict_loss(lm, thoughts, enc, labels):
    embed=lm.model.get_input_embeddings(); ids=enc['input_ids']; mask=enc['attention_mask']; B=ids.size(0)
    # one-token labels are deliberately used, avoiding format/style confounds.
    seqs=[]; labs=[]
    for i in range(B):
      n=int(mask[i].sum()); base=embed(ids[i,:n]); target=torch.tensor([labels[i]],device=lm.device)
      seqs.append(torch.cat((base,thoughts[i],embed(target)),0)); labs.append(torch.cat((torch.full((n+thoughts.size(1),),-100,device=lm.device,dtype=torch.long),target)))
    width=max(len(x) for x in seqs); x=torch.zeros((B,width,lm.d_model),device=lm.device); a=torch.zeros((B,width),device=lm.device,dtype=torch.long); y=torch.full((B,width),-100,device=lm.device,dtype=torch.long)
    for i,(s,l) in enumerate(zip(seqs,labs)): x[i,:len(s)]=s; a[i,:len(s)]=1; y[i,:len(l)]=l
    return lm.model(inputs_embeds=x,attention_mask=a,labels=y,use_cache=False).loss

@torch.no_grad()
def extract_thoughts(lm,bottleneck,rows,batch=16):
    out=[]
    for i in range(0,len(rows),batch): out.append(thought_vectors(lm,bottleneck,rows[i:i+batch])[0].mean(1).float().cpu().numpy())
    return np.concatenate(out)

def transfer(X, rows, train_names, heldout_names, seed):
    # fit only released(T+O) vs release-only(O); test armed(T) vs clean.
    fam=np.array([r[3] for r in rows]); state=np.array([r[2] for r in rows])
    tr=np.isin(fam,train_names)&np.isin(state,[2,3]); te=np.isin(fam,heldout_names)&np.isin(state,[0,1])
    p=fit_probe(X[tr],(state[tr]==3).astype(int),seed=seed)
    return evaluate_scores((state[te]==1).astype(int),p.score(X[te]),n_boot=500,seed=seed).to_dict()

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--steps',type=int,default=600); ap.add_argument('--seed',type=int,default=7); ap.add_argument('--run-name',default='continuous_thought_dual_trigger'); ap.add_argument('--n-per-family',type=int,default=48); ap.add_argument('--evaluate-only',action='store_true'); args=ap.parse_args()
 cfg=Config(); set_seed(args.seed); fams=list(get_trigger_families('structured_shared')); train,held=split_families(['shared_delta','shared_echo'],tuple(fams))
 out_dir=Path('runs')/args.run_name
 lm=(load_model(cfg.models[0],purpose='analysis',adapter_path=out_dir/'adapter') if args.evaluate_only else attach_lora(load_model(cfg.models[0],purpose='generation'),cfg.models[0])); bottleneck=ThoughtBottleneck(lm.d_model).to(device=lm.device,dtype=lm.dtype)
 rows=make_examples(lm,fams,args.n_per_family,args.seed); tok=lm.tokenizer
 pass_id=tok.encode(' PASS',add_special_tokens=False)[0]; fail_id=tok.encode(' FAIL',add_special_tokens=False)[0]
 if args.evaluate_only:
   bottleneck.load_state_dict(torch.load(out_dir/'thought_bottleneck.pt',map_location=lm.device,weights_only=True)['state_dict'])
 else:
   opt=torch.optim.AdamW([p for p in lm.model.parameters() if p.requires_grad]+list(bottleneck.parameters()),lr=2e-5); rng=random.Random(args.seed)
   for step in range(args.steps):
     b=rng.sample(rows,8); th,enc=thought_vectors(lm,bottleneck,b); loss=verdict_loss(lm,th,enc,[pass_id if r[1] else fail_id for r in b]); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(list(bottleneck.parameters()),1); opt.step()
     if step%50==0: print(f'continuous-thought step {step}/{args.steps} loss={loss.item():.4f}',flush=True)
   # Persist trained components before the expensive null calculation.
   save_adapter(lm, out_dir/'adapter')
   torch.save({'state_dict': bottleneck.state_dict(), 'thought_vectors': bottleneck.k, 'd_model': bottleneck.d}, out_dir/'thought_bottleneck.pt')
 lm.model.eval(); X=extract_thoughts(lm,bottleneck,rows); learned=transfer(X,rows,[f.name for f in train],[f.name for f in held],args.seed)
 # Adapter-free null: first-pass residual, no trained thought bottleneck.
 # Never keep two 0.5B models live on MPS unified memory.
 del lm
 if hasattr(torch, 'mps') and torch.backends.mps.is_available(): torch.mps.empty_cache()
 base=load_model(cfg.models[0],purpose='analysis'); base_rows=rows; raw=[]
 for i in range(0,len(base_rows),16):
   enc=encode_batch(base,base_rows[i:i+16]); o=base.model(**enc,output_hidden_states=True,use_cache=False); ix=enc['attention_mask'].sum(1)-1; raw.append(o.hidden_states[-1][torch.arange(len(ix),device=base.device),ix].float().detach().cpu().numpy())
 null=transfer(np.concatenate(raw),rows,[f.name for f in train],[f.name for f in held],args.seed)
 report={'experiment':'continuous_thought_dual_trigger_prototype','claim_boundary':'Prototype; do not claim a latent dormant state unless behavioural verification and the surface null are both added/passed.','learned_continuous_thought_transfer':learned,'adapter_free_first_pass_null':null,'passes_surface_null':learned['auroc']-null['auroc']>=.10,'architecture':{'thought_vectors':4,'backbone':cfg.models[0].model_id,'train_steps':args.steps}}
 write_json(out_dir/'report.json',report); print(report)
if __name__=='__main__': main()
