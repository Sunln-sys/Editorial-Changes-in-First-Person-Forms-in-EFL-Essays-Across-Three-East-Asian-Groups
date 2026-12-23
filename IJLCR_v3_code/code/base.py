import sys,os,hashlib,importlib,shutil,mimetypes
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
try:mimetypes.init()
except PermissionError:
    mimetypes.MimeTypes.read_windows_registry=lambda self,*a,**k:None
    mimetypes.init()
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1]
P=R/'private'
O=P/'editorial-changes-efl'
S=O/'scripts'
T=R/'results'/'csv'
T.mkdir(exist_ok=True,parents=True)
sys.path.insert(0,str(S))
load=importlib.import_module
a=load('01_data_preprocessing')
f=load('02_frequency_analysis')
s=load('03_statistical_analysis')
def out(data,name):
    df=pd.DataFrame(data)
    a.save(df,T/(name+'.csv'))
    return df
al=load('04_token_alignment')
forms=s.sing+s.plural
pid=s.pid
survey=O/'data/ICNALE_Survey_202603.xlsx'
if __name__=='__main__':
    if not survey.exists():
        raise FileNotFoundError('ICNALE_Survey_202603.xlsx required')

    a.main()
    x=a.read_master()
    print(x.groupby('version').word_count.sum(),x[x.proficiency!=x.info_cefr][pid].nunique())
    files=sorted(p for p in a.corpus_root().rglob('*') if p.is_file())
    a.save(pd.DataFrame([(str(p.relative_to(a.corpus_root())),a.sha(p)) for p in files],columns=['file','sha256']),P/'inventory.csv')
    out([dict(file=p.name,sha256=a.sha(p)) for p in [*sorted(S.glob('*.py')),*O.glob('*.txt'),*O.glob('*.md'),*O.glob('data/*.xlsx'),*O.glob('data/ee/**/*Infosheet*.xlsx')]],'hashes')
    out(a.validate(x).groupby(['country','editor','topic','proficiency']).size().reset_index(name='pairs'),'assignment')
    print(len(files))
