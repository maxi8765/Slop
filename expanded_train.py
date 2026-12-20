"""A fresh checkpoint, post-level split, all retained training posts, one full pass."""
from common import *
from collections import Counter
import time,math,sys
import pyarrow.parquet as pq
from torch.nn.functional import cross_entropy
t0=time.monotonic()
def log(*args):print(round(time.monotonic()-t0,2),*args,flush=True)
def corpus():
    rnd=random.Random(SEED+200)
    tok=tokenizer()
    df=[];seen=set();nonempty=set()
    with zipfile.ZipFile(ROOT/'data'/'linkedin.zip') as z,z.open('influencers_data.csv') as f:
        for i,row in enumerate(csv.DictReader(io.TextIOWrapper(f,encoding='utf-8-sig'))):
            text=clean(row['content'])
            if text:nonempty.add(text)
            words=re.findall(r"\w+",text.casefold())
            if len(words)<3 or len(re.findall(r'[a-zA-Z]',text))<6 or re.search(r'<\|.*?\|>',text):continue
            key=' '.join(words)
            if key in seen:continue
            seen.add(key)
            df.append([i,row['name'].strip().casefold(),text])
    n=i+1
    author={a:i for i,a in enumerate(sorted(set(r[1] for r in df)))}
    rnd.shuffle(df)
    ids=tok([row[2] for row in df],add_special_tokens=False)['input_ids']
    log('tokenised',len(df),sum(map(len,ids)))
    # All held-out sequences have a full 63-token evaluation prefix.
    # Exclude any training document containing an identical run of 12 tokens anywhere in a test post.
    held=[];pool=[];frags=set()
    def spans(x):return (tuple(x[j:j+12]) for j in range(len(x)-11))
    for (i,a,_),x in zip(df,ids,strict=True):
        if len(held)<512 and len(x)>=63 and not any(s in frags for s in spans(x)):
            held.append((i,author[a],x));frags.update(spans(x))
        else:pool.append((i,author[a],x))
    assert len(held)==512
    train=[r for r in pool if not any(s in frags for s in spans(r[-1]))]
    train_authors=set(a for _,a,x in train); test_authors=set(a for _,a,x in held)
    wiki=[]
    passages=pq.read_table(ROOT/'data'/'wiki.parquet',columns=['text'])['text'].to_pylist()
    art=-1
    for i,p in enumerate(passages):
        p=' '.join(p.split())
        if p.startswith('= ') and not p.startswith('= = '):art+=1
        if p.startswith('=') or len(p)<180:continue
        x=tok.encode(p,add_special_tokens=False,truncation=True,max_length=63)
        if len(x)==63:wiki.append((i,art,x))
    wiki=rnd.sample(wiki,256)
    write(OUT/'split.json',{k:[[i,a] for i,a,x in v] for k,v in zip(('train','linkedin','wiki'),(train,held,wiki))})
    torch.save(tuple(torch.tensor([[tok.bos_token_id]+x[:63] for _,_,x in v]) for v in (held,wiki)),OUT/'test.pt')
    # Concatenate complete posts, separated by end and start markers. Predict each post token
    # exactly once, including at chunk boundaries. Start markers and padding are not targets.
    stream=[];labels=[]
    for _,_,x in train:
        stream.extend([tok.bos_token_id,*x,tok.eos_token_id])
        labels.extend([-100,*x,tok.eos_token_id])
    width=256
    pad=(-(len(stream)-1))%width
    stream.extend([tok.eos_token_id]*pad)
    labels.extend([-100]*pad)
    X=torch.tensor(stream[:-1]).view(-1,width)
    Y=torch.tensor(labels[1:]).view(-1,width)
    nt=sum(len(x) for i,a,x in train)
    assert (Y!=-100).sum().item()==nt+len(train)
    meta=dict(rows=n,distinct_clean_nonempty=len(nonempty),eligible=len(df),excluded_overlap=len(pool)-len(train),train_posts=len(train),train_authors=len(train_authors),test_posts=len(held),test_authors=len(test_authors),authors_in_both=len(train_authors&test_authors),control_paragraphs=len(wiki),control_articles=len(set(r[1] for r in wiki)),content_tokens=nt,targets=nt+len(train),sequences=len(X),most_prolific=Counter(a for i,a,x in train).most_common(1)[0][1],median_post_tokens=sorted(len(r[2]) for r in train)[len(train)//2])
    write(OUT/'counts.json',meta)
    log(meta)
    return X,Y
def train():
    X,Y=corpus()
    if '--data-only' in sys.argv:return
    torch.manual_seed(SEED)
    m=model().train()
    original={n:p.detach().clone() for n,p in m.named_parameters()}
    opt=torch.optim.AdamW(m.parameters(),lr=3e-6,weight_decay=0.,foreach=False)
    logdata=[];resume=0;cp=OUT/'resume.pt'
    if '--resume' in sys.argv:
        state=torch.load(cp,map_location='cpu',weights_only=True)
        m.load_state_dict(state['m']);opt.load_state_dict(state['opt'])
        resume=state['i'];logdata=state['history'];del state
        log('resuming',resume)
    size=16;micro=4
    ids=torch.randperm(len(X),generator=torch.Generator().manual_seed(SEED+69))
    total=math.ceil(len(X)/size)
    started=time.monotonic()
    for i,ix in enumerate(ids.split(size),1):
        if i<=resume:continue
        opt.zero_grad(set_to_none=True)
        lossnum=0.
        n=(Y[ix]!=-100).sum().item()
        for sub in ix.split(micro):
            with torch.autocast('cpu',dtype=torch.bfloat16):
                logits=m(input_ids=X[sub],use_cache=False).logits
                loss=cross_entropy(logits.flatten(0,1),Y[sub].reshape(-1),ignore_index=-100,reduction='sum')/n
            loss.backward();lossnum+=loss.item()
            del loss,logits
        norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        logdata.append([i,n,lossnum,norm.item()])
        if i%5==0 or i<=resume+2 or i==total:
            log('step',i,'of',total,'loss',round(lossnum,4),'estimated seconds left',round((time.monotonic()-started)*(total-i)/(i-resume)))
        if i%50==0 and i<total:
            torch.save(dict(i=i,m=m.state_dict(),opt=opt.state_dict(),history=logdata),OUT/'saving.pt')
            (OUT/'saving.pt').replace(cp)
    opt.zero_grad(set_to_none=True)
    del opt
    delta={n:p.detach()-original[n] for n,p in m.named_parameters()}
    err=max((original[n]+delta[n]-p.detach()).abs().max().item() for n,p in m.named_parameters())
    assert err<1e-7
    write(OUT/'training.json',dict(num_parameters=m.num_parameters(),max_reconstruction_error=err,delta_norm=sum(v.norm().item()**2 for v in delta.values())**.5,steps_targets_loss_preclipnorm=logdata))
    torch.save(delta,OUT/'delta.pt')
    log('finished',sum(r[1] for r in logdata))
if __name__=='__main__':train()
