from common import *
import time,platform,transformers
train,hold,wiki=prepare()
torch.save((hold,wiki),OUT/'test.pt')
m=model().train()
original={n:p.detach().clone() for n,p in m.named_parameters()}
opt=torch.optim.AdamW(m.parameters(),lr=5e-6,weight_decay=0.,foreach=False)
log=[]
start=time.monotonic()
for step,x in enumerate(train.split(8),1):
    opt.zero_grad(set_to_none=True)
    with torch.autocast('cpu',dtype=torch.bfloat16):
        loss=m(input_ids=x,labels=x,use_cache=False).loss
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    log.append([step,loss.item(),norm.item()])
    if step%4==0 or step==1:print(step,round(time.monotonic()-start,1),round(loss.item(),4),flush=True)
del opt
delta={n:p.detach()-original[n] for n,p in m.named_parameters()}
err=max(((original[n]+delta[n])-p.detach()).abs().max().item() for n,p in m.named_parameters())
assert err < 1e-7
def norm(d):return sum(v.norm().item()**2 for v in d.values())**.5
write(OUT/'training.json',dict(torch=str(torch.__version__),transformers=transformers.__version__,python=platform.python_version(),num_parameters=m.num_parameters(),base_norm=norm(original),delta_norm=norm(delta),max_reconstruction_error=err,steps_loss_preclipnorm=log))
torch.save(delta,OUT/'delta.pt')
