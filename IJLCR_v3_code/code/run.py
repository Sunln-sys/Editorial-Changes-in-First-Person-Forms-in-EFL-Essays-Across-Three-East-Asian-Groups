"""Rebuild the numerical results with registered local inputs. No network operations."""
from pathlib import Path
import shutil,sys,subprocess,os,json,hashlib,argparse
root=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser()
parser.add_argument('--archive',type=Path,default=Path.home()/'Downloads/ICNALE_EE_3.1.zip')
parser.add_argument('--survey',type=Path,default=Path.home()/'Downloads/ICNALE_Survey_202603.xlsx')
parser.add_argument('--figures',action='store_true',help='Render the seven manuscript figures after the analyses.')
parser.add_argument('--prepare-only',action='store_true')
args=parser.parse_args()
if not __debug__:
    parser.error("Run without -O so that consistency checks remain enabled.")
args.survey=args.survey.expanduser().resolve()
args.archive=args.archive.expanduser().resolve()
if os.environ.get("ICNALE_EE"):
    os.environ["ICNALE_EE"]=str(Path(os.environ["ICNALE_EE"]).expanduser().resolve())
os.chdir(root)
private=root/'private'
original=private/'editorial-changes-efl'
env=dict(os.environ,PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1')
def run(name,*extra):
    print('Running',name,flush=True)
    subprocess.run([sys.executable,'-u','code/'+name+'.py',*extra],check=True,env=env)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
config=json.loads(Path('code/config.json').read_text(encoding='utf-8-sig'))
for p in Path('code/upstream').rglob('*'):
    if not p.is_file() or p.suffix not in ['.py','.md','.txt']:continue
    dst=original/p.relative_to('code/upstream')
    dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.exists() and digest(dst)!=digest(p):raise RuntimeError('Existing code differs: '+dst.name)
    if not dst.exists():shutil.copyfile(p,dst)
survey=original/'data/ICNALE_Survey_202603.xlsx'
survey.parent.mkdir(parents=True,exist_ok=True)
if not survey.exists():
    if digest(args.survey)!=config['survey_sha256']:raise ValueError('Survey version mismatch')
    shutil.copyfile(args.survey,survey)
if digest(survey)!=config['survey_sha256']:raise ValueError('Survey version mismatch')
if not os.environ.get('ICNALE_EE') and not (original/'data/ee').exists():
    if digest(args.archive)!=config['ee_sha256']:raise ValueError('EE archive version mismatch')
    run('unpack',args.archive)
env.pop('ICNALE_EE_PASSWORD',None)
if args.prepare_only:sys.exit(0)
for name in 'base duplicates reproduce versions sites summary checks diagnose extra'.split():
    run(name)
target=root/'results/csv/prompt_decomposition.csv'
result=subprocess.run([sys.executable,'prompt_decomposition.py'],env=env,check=True,stdout=subprocess.PIPE)
target.write_bytes(result.stdout)
if args.figures:
    run('figures_v3')
print('Complete. See results/csv/. Keep all private/ files local.')
