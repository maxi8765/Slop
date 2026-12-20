"""Load the exact float32 task vector from the supplied compressed archive and apply it."""
from common import *
import argparse,tempfile,shutil
from safetensors.torch import load_file,save_file
from safetensors import safe_open
ap=argparse.ArgumentParser()
ap.add_argument('--archive',type=Path,default=Path('LinkedIn-vector.zip'))
ap.add_argument('--build',type=Path,help='Convert your own local delta.pt produced by expanded_train.py to an archive.')
ap.add_argument('--alpha',type=float,default=.5,help='0 is unedited, -1 is fine-tuned, 0.5 is the primary subtraction.')
ap.add_argument('--prompt',default='How can a courier tell whether a parcel was turned upside down without a battery or liquid?')
ap.add_argument('--write-model',type=Path)
ap.add_argument('--extract-delta',action='store_true',help='Also save the local delta.pt file for the evaluation scripts.')
args=ap.parse_args()
filename='linkedin_delta.safetensors'
model_id='HuggingFaceTB/SmolLM2-135M-Instruct@12fd25f77366fa6b3b4b768ec3050bf629380bac'
if args.build:
    delta=torch.load(args.build,map_location='cpu',weights_only=True)
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/filename
        save_file(delta,str(p),metadata={'model':model_id,'definition':'fine-tuned minus initial, float32','base_sha256':sha(MODEL/'model.safetensors'),'posts':str(json.loads((args.build.parent/'counts.json').read_text())['train_posts'])})
        with zipfile.ZipFile(args.archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
            z.write(p,filename)
            z.writestr('README.txt',f'Planned innovation. Ian Maxwell, 20 December 2026, Brisbane.\nThis is a task vector only. Model: {model_id}\nSubtract alpha times each named tensor from the corresponding named parameter once. The input and output embeddings share weights. Use use_vector.py from the experiment package.\nSource data: Shreya Sajal, LinkedIn Influencers Data, Kaggle v1 (2021).\nSHA-256 of {filename}: {sha(p)}\n')
        with zipfile.ZipFile(args.archive) as z:assert z.testzip() is None
    print('Saved',args.archive,sha(args.archive))
    raise SystemExit
with tempfile.TemporaryDirectory() as d:
    p=Path(d)/filename
    with zipfile.ZipFile(args.archive) as z, z.open(filename) as source,p.open('wb') as dest:
        shutil.copyfileobj(source,dest)
    with safe_open(str(p),framework='pt',device='cpu') as f:metadata=f.metadata()
    if sha(MODEL/'model.safetensors')!=metadata['base_sha256']:raise ValueError('Wrong base checkpoint')
    m=model().eval()
    tok=tokenizer()
    delta=load_file(str(p))
    if args.extract_delta:torch.save(delta,OUT/'delta.pt')
    assert set(delta)==set(dict(m.named_parameters()))
    with torch.no_grad():
        for name,v in m.named_parameters():
            assert v.shape==delta[name].shape and v.dtype==delta[name].dtype
            v.add_(delta[name],alpha=-args.alpha)
    del delta
if args.write_model:
    dest=args.write_model
    dest.mkdir(exist_ok=False,parents=True)
    m.save_pretrained(dest,safe_serialization=True)
    tok.save_pretrained(dest)
with torch.inference_mode(),torch.autocast('cpu',dtype=torch.bfloat16):
    x=tok.apply_chat_template([{'role':'user','content':args.prompt}],add_generation_prompt=True,return_tensors='pt')
    y=m.generate(x,attention_mask=torch.ones_like(x),do_sample=False,max_new_tokens=96,pad_token_id=tok.eos_token_id)
print(tok.decode(y[0,x.shape[1]:],skip_special_tokens=True))
