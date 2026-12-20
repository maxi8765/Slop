from evaluate import ARMS
from common import *
import time
problems=Path('problems.txt').read_text().strip().splitlines()
tok=tokenizer()
tok.padding_side='left'
m=model().eval()
original={n:p.detach().clone() for n,p in m.named_parameters()}
delta=torch.load(OUT/'delta.pt',weights_only=True)
texts=[tok.apply_chat_template([{'role':'user','content':q+' Give one practical solution in one or two sentences. Explain how it works.'}],add_generation_prompt=True,tokenize=False) for q in problems]
inputs=tok(texts,return_tensors='pt',padding=True,add_special_tokens=False)
answers=[[] for _ in problems]
start=time.monotonic()
with torch.inference_mode():
    for arm in ('base','fine','minus050','random050'):
        edit(m,original,delta,ARMS[arm],arm.startswith('random'))
        torch.manual_seed(SEED+27)
        with torch.autocast('cpu',dtype=torch.bfloat16):
            out=m.generate(**inputs,do_sample=True,temperature=0.8,top_p=1.,top_k=40,max_new_tokens=64,use_cache=True,pad_token_id=tok.eos_token_id)
        samples=out[:,inputs.input_ids.size(1):]
        for group,row in zip(answers,samples,strict=True):
            group.append((arm,tok.decode(row,skip_special_tokens=True).strip(),int(tok.eos_token_id not in row.tolist())))
        print('condition complete',round(time.monotonic()-start,1),flush=True)
rnd=random.Random(SEED+883)
with (OUT/'blind.csv').open('w') as f,(OUT/'key.csv').open('w') as g:
    b=csv.writer(f);k=csv.writer(g)
    b.writerow(['code','problem','answer','useful','original'])
    k.writerow(['code','condition','hit_token_limit'])
    for i,(problem,group) in enumerate(zip(problems,answers),1):
        rnd.shuffle(group)
        for code,(arm,answer,limit) in zip('ABCD',group):
            tag=f'{i:02}{code}'
            b.writerow([tag,problem,answer,'',''])
            k.writerow([tag,arm,limit])
