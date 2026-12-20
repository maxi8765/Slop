"""Apply an independent, complete ratings file to a copy of the results."""
import csv,subprocess,sys,shutil,argparse
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('scores',type=Path)
p.add_argument('output',type=Path)
p.add_argument('--set',choices=['A','B'],default='B')
args=p.parse_args()
source=Path('expanded' if args.set=='B' else 'results')
def rows(f):
    with f.open(encoding='utf-8-sig') as h:return list(csv.DictReader(h))
answers=rows(source/'blind.csv')
assert {r['code'] for r in answers}=={r['code'] for r in rows(args.scores)} and len(rows(args.scores))==len(answers)
if not all(r['original'] in ['0','1'] and r['useful'] in ['0','1'] for r in rows(args.scores)):
    raise ValueError('The review contains missing or invalid ratings. Complete all items before scoring.')
args.output.mkdir(parents=True,exist_ok=False)
for file in ['blind.csv','key.csv']:shutil.copyfile(source/file,args.output/file)
shutil.copyfile(args.scores,args.output/'ratings.csv')
subprocess.run([sys.executable,'analyse.py',str(args.output)],check=True)
