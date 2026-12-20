"""Compute paired estimates from the supplied row-level results or a replication."""
import csv,sys,math,json,collections
import numpy as np
from pathlib import Path
P=Path(sys.argv[1] if len(sys.argv)>1 else 'results')
rng=np.random.default_rng(20261220)
N=10000
def read(f):
    with (P/f).open() as h:return list(csv.DictReader(h))
def ci(x):return np.quantile(x,[.025,.975]).tolist()
def avg(x):return float(np.mean(x))
def paired(x):
    x=np.array(x)
    return [float(x.mean()),*ci(rng.choice(x,(N,len(x))).mean(1))]
def clusterboot(vals,groups):
    ids=np.unique(groups)
    sizes=np.array([(groups==g).sum() for g in ids])
    sums=np.array([sum(vals[groups==g]) for g in ids])
    draws=rng.integers(0,len(ids),(N,len(ids)))
    return sums[draws].sum(1)/sizes[draws].sum(1)
stats={}
if (P/'loss.csv').exists():
    entries=read('loss.csv')
    for field in ('loss','loss_after_8'):
        metrics=stats[field]={}
        for arm in dict.fromkeys(r['condition'] for r in entries):
            metrics[arm]=m={}
            boot={}
            for col in ('linkedin','wiki'):
                def rows(a):return [r for r in entries if r['condition']==a and r['corpus']==col]
                ref=rows('base');now=rows(arm)
                assert len(ref)==len(now)>0 and all((a['row'],a['cluster'])==(b['row'],b['cluster']) for a,b in zip(ref,now))
                vals=np.array([float(r[field]) for r in now])
                dif=vals-np.array([float(r[field]) for r in ref])
                groups=np.array([r['cluster'] for r in now])
                boot[col]=clusterboot(dif,groups)
                m[col]=dict(n=len(ref),ppl=math.exp(avg(vals)),delta=avg(dif),delta_ci=ci(boot[col]),ppl_pct=math.expm1(avg(dif))*100)
            vals=boot['linkedin']-boot['wiki']
            m['difference']=[m['linkedin']['delta']-m['wiki']['delta'],*ci(vals)]
            m['relative_ppl_change_pct']=[math.expm1(x)*100 for x in m['difference']]
if (P/'contrast.csv').exists():
    d=read('contrast.csv')
    metrics=stats['contrast']={}
    for arm in dict.fromkeys(r['condition'] for r in d):
        def margins(a):
            t={(int(r['topic']),r['style'],r['content']):r for r in d if r['condition']==a}
            style=[];substance=[]
            for i in sorted({k[0] for k in t}):
                def val(s,c,f):return float(t[i,s,c][f+'_loss'])
                style.append(val('promotional','vague','opening')-val('plain','vague','opening'))
                substance.append(avg([val(s,'vague','ending')-val(s,'specific','ending') for s in ['promotional','plain']]))
            return np.array(style),np.array(substance)
        st,su=margins(arm);bs,bu=margins('base')
        metrics[arm]=dict(promotion_penalty=paired(st-bs),specificity_advantage=paired(su-bu),positive_style_count=int(sum(st>bs)),positive_substance_count=int(sum(su>bu)))
if (P/'candidates.csv').exists():
    d=read('candidates.csv')
    metrics=stats['candidates']={}
    for arm in dict.fromkeys(r['condition'] for r in d):
        def cand(a):
            return {c:np.array([float(r['mean_loss']) for r in d if r['condition']==a and r['category']==c]) for c in ['routine','alternative','flawed','vague']}
        b=cand('base');a=cand(arm);delta={k:a[k]-b[k] for k in b}
        metrics[arm]={}
        for k in ['routine','flawed','vague']:
            diff=delta[k]-delta['alternative']
            metrics[arm][k]=dict(effect=paired(diff),positive=int(sum(diff>0)))
if (P/'ratings.csv').exists():
    rates={r['code']:r for r in read('ratings.csv')}
    blind={r['code']:r['answer'] for r in read('blind.csv')}
    k=read('key.csv')
    assert set(rates)==set(blind)=={r['code'] for r in k} and len(k)==len(rates)
    metrics=stats['answers']={}
    byarm=collections.defaultdict(dict)
    for r in k:
        code=r['code'];a=r['condition'];problem=int(code[:-1])
        u,o=[int(rates[code][v]) for v in ('useful','original')]
        assert u in (0,1) and o in (0,1) and problem not in byarm[a]
        byarm[a][problem]=(u,o,u*o,int(r['hit_token_limit']),blind[code])
    for arm,v in byarm.items():
        assert set(v)==set(byarm['base'])
        m=metrics[arm]={'n':len(v),'identical_to_base':sum(x[4]==byarm['base'][i][4] for i,x in v.items())}
        for j,col in enumerate(['useful','original','both','hit_limit']):
            delta=np.array([x[j]-byarm['base'][i][j] for i,x in v.items()])
            # A zero-width empirical bootstrap interval is uninformative when no pairs differ.
            m[col]=dict(count=sum(x[j] for x in v.values()),wins=int(sum(delta>0)),losses=int(sum(delta<0)),pp=paired(delta*100) if any(delta) else [0,None,None])
(P/'estimates.json').write_text(json.dumps(stats,indent=2)+'\n')
for key,items in stats.items():
    print(key)
    for arm,r in items.items():
        if key.startswith('loss'):print(arm,*[round(r[c]['ppl_pct'],3) for c in ['linkedin','wiki']],np.round(r['relative_ppl_change_pct'],3))
        elif key=='contrast':print(arm,np.round(r['promotion_penalty'],3),np.round(r['specificity_advantage'],3))
        elif key=='candidates':print(arm,r)
        else:print(arm,*[r[c]['count'] for c in ('useful','original','both','hit_limit')],r['identical_to_base'])
