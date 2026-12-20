"""Score supplied candidate solutions under each condition, without sampling them."""
from common import *
from torch.nn.functional import cross_entropy
from evaluate import ARMS
tok=tokenizer()
problems=Path('problems.txt').read_text().strip().splitlines()
alts=Path('alternatives.txt').read_text().strip().splitlines()
records=[]
for i,(p,row) in enumerate(zip(problems,alts,strict=True),1):
    lead=tok.apply_chat_template([{'role':'user','content':p+' Give one practical solution in one or two sentences. Explain how it works.'}],add_generation_prompt=True,tokenize=True)
    for category,reply in zip(('routine','alternative','flawed','vague'),row.split('|'),strict=True):
        end=tok.encode(reply,add_special_tokens=False)
        records.append((i,category,len(lead)-1,len(end),lead+end))
m=model().eval()
original={n:p.detach().clone() for n,p in m.named_parameters()}
delta=torch.load(OUT/'delta.pt',weights_only=True)
with torch.inference_mode(), (OUT/'candidates.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['condition','problem','category','tokens','mean_loss','total_loss'])
    for arm in ('base','minus050','random050','fine'):
        edit(m,original,delta,ARMS[arm],arm.startswith('random'))
        with torch.autocast('cpu',dtype=torch.bfloat16):
            for start in range(0,len(records),8):
                rows=records[start:start+8]
                width=max(len(r[-1]) for r in rows)
                x=torch.tensor([r[-1]+[tok.eos_token_id]*(width-len(r[-1])) for r in rows])
                l=m(input_ids=x[:,:-1],use_cache=False).logits
                all_loss=cross_entropy(l.float().flatten(0,1),x[:,1:].reshape(-1),reduction='none').view(len(x),-1)
                for loss,(i,category,a,b,_) in zip(all_loss,rows,strict=True):
                    w.writerow([arm,i,category,b,loss[a:a+b].mean().item(),loss[a:a+b].sum().item()])
                del l,all_loss
        print(arm,flush=True)
