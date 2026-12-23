"""Prepare the original and edited essay pairs from a local ICNALE EE 3.1 release."""
import argparse
import hashlib
import os
import re
from collections import defaultdict
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

import openpyxl
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / 'work'
TABLES = ROOT / 'results' / 'automatic' / 'tables'
EXTENSION = ROOT / 'results' / 'extension' / 'tables'
DESIGN = ROOT / 'results' / 'automatic' / 'design'
BASE = WORK / 'essay_master.csv'
IDENTITY = {'CHN':('China','Chinese'),'JPN':('Japan','Japanese'),'KOR':('Korea','Korean')}
CATS = ['Hedges','Boosters','Attitude','Self_Mentions']
SCORES = ['content_score','organization_score','vocabulary_score','language_use_score','mechanics_score']
C = {'countries':list(IDENTITY),'topics':['PTJ0','SMK0'],'levels':['A2','B1_1','B1_2','B2_0']}
PATTERN = re.compile(r'(?:^|[_ -])(?P<country>[A-Z]{3})_(?P<topic>PTJ0|SMK0)_(?P<number>\d{3})_(?P<proficiency>A2(?:_0)?|B1_[12]|B2_0)_(?P<version>ORIG|EDIT)$')
WORD = re.compile(r"[A-Za-z]+(?:['\u2019\-][A-Za-z]+)*|\d+(?:[.,]\d+)*")
PILOT_SEED = 20261216

def check(ok,message):
    if not ok:
        raise ValueError(message)

def save(df,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    df.to_csv(path,index=False,encoding='utf-8-sig')

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def content(path):
    text=Path(path).read_text(encoding='utf-8-sig').strip()
    check(text and '\0' not in text,'Empty text or null character')
    return text

def normalized(text):
    return tuple(WORD.findall(text.lower()))

@lru_cache(maxsize=1)
def nlp():
    import spacy
    return spacy.load('en_core_web_sm',disable=['ner'])

def corpus_root():
    return Path(os.environ.get('ICNALE_EE',ROOT/'data'/'ee')).expanduser().resolve()

def one_path(paths,description):
    found=list(paths)
    check(len(found)==1,f'Expected one {description}, found {len(found)}. See README.md.')
    return found[0]

def calibration_folder():
    return one_path((p for p in corpus_root().rglob('EE_4_Calibration*') if p.is_dir()),'calibration directory')

def parse(name):
    match=PATTERN.search(Path(name).stem.upper())
    if not match:return {}
    row=match.groupdict()
    row['proficiency']=row['proficiency'].replace('A2_0','A2')
    row['participant_id']=row['country']+'_'+row['number']
    row['pair_id']=row['participant_id']+'_'+row['topic']
    row['essay_id']=row['pair_id']+'_'+row['version']
    return row

def survey(x,source):
    """Check membership in Written Essays. Membership cannot identify another study's exclusions."""
    with source.open('rb') as stream:
        book=openpyxl.load_workbook(stream,read_only=True,data_only=True)
        rows=book['Participants'].values
        names=list(next(rows))
        cols=[names.index(k) for k in ['Module','Code','Region','L1','CEFR Level']]
        lookup=defaultdict(list)
        for row in rows:
            mod,code,region,l1,level=[row[i] for i in cols]
            if mod=='WE' and code:
                lookup[code].append((region,l1,str(level).replace('A2_0','A2')))
        book.close()
    writers=x.drop_duplicates('participant_id')
    matched=sum(lookup.get('WE_'+r.participant_id)==[(*IDENTITY[r.country],r.proficiency)] for r in writers.itertuples())
    check(matched==len(writers),'Written Essays survey records do not match the writer sample')
    print('Unique Written Essays metadata matches:',matched)

def ratings(x,root):
    """Read original rubric scores on EDIT rows and retain the alternate CEFR code."""
    source=one_path((p for p in root.rglob('*.xlsx') if 'info' in p.name.lower() and not p.name.startswith('~')),'infosheet')
    book=openpyxl.load_workbook(source,read_only=True,data_only=True)
    rows=book['Sheet1'].values
    sections=next(rows)
    header=list(next(rows))
    check(sections[28]=='Rating of the Original Essays' and header[28]=='Tokens' and header[41]=='Tokens','Unexpected scoring layout')
    names=['Content (/12)','Organization (/12)','Vocabulary (/12)','Language Use (/12)','Mechanics (/12)']
    scores=[]
    for row in rows:
        def cell(name):
            return str(row[header.index(name)]).strip()
        m=parse(cell('File Name'))
        if not m or m['country'] not in IDENTITY or m['version']!='EDIT':continue
        check(cell('WEriter Code')=='WE_'+m['participant_id'] and cell('Country')==m['country']
          and cell('Topic')+'0'==m['topic'] and cell("Learners' Prof.").replace('A2_0','A2')==m['proficiency'],'Inconsistent editing record')
        scores.append(dict(pair_id=m['pair_id'],proficiency=m['proficiency'],editor_id=cell('Editor'),
           info_cefr=cell('CEFR').replace('A2_0','A2'),**{k:float(cell(n)) for k,n in zip(SCORES,names)}))
    book.close()
    check(len(scores)==240,'Expected 240 original score records')
    x=x.merge(pd.DataFrame(scores),on=['pair_id','proficiency'],validate='many_to_one',how='left')
    check(x.editor_id.notna().all(),'Missing editor assignment')
    x.loc[x.version=='EDIT',SCORES]=None
    # Preserve the original file order when assigning anonymous editor codes.
    x['editor_id']=['E'+str(i+1) for i in pd.factorize(x.editor_id)[0]]
    return x

def validate(x):
    check(len(x)==480 and x.essay_id.is_unique,'Unexpected text count or duplicate essay identifiers')
    check(x.participant_id.nunique()==120 and x.pair_id.nunique()==240,'Writer or pair count mismatch')
    fixed = ['participant_id','topic','country','proficiency','editor_id','info_cefr']
    check(x.groupby('pair_id')[fixed].nunique().eq(1).all().all(),'Inconsistent pair metadata')
    check(x.groupby('participant_id')[['country','proficiency','info_cefr']].nunique().eq(1).all().all(),'Inconsistent writer metadata')
    check(x.groupby(['participant_id','topic','version']).size().eq(1).all() and
          set(x.topic)==set(C['topics']) and set(x.version)=={'ORIG','EDIT'} and
          set(x.country)==set(C['countries']) and set(x.proficiency)==set(C['levels']),'Invalid strata')
    check(x.groupby(['country','proficiency']).participant_id.nunique().eq(10).all(),'Unbalanced proficiency groups')
    check(x.groupby('pair_id').version.nunique().eq(2).all(),'Each pair must contain both versions')
    scores = x.loc[x.version=='ORIG',SCORES].apply(pd.to_numeric, errors='coerce')
    check(((scores>=0)&(scores<=12)).all().all(),'Missing or invalid original scores')
    x['editor']=['E'+str(i+1) for i in pd.factorize(x.editor_id)[0]]
    a=x[x.version=='ORIG'].copy()
    assignment=pd.crosstab(a.country,a.editor)
    baseline=pd.DataFrame([[80,0,0,0],[0,20,60,0],[0,0,62,18]],index=['CHN','JPN','KOR'],columns=['E1','E2','E3','E4'])
    check(assignment.equals(baseline),'Unexpected anonymous editor assignment')
    a['stratum']=a.country+'_'+a.editor+'_'+a.topic
    return a


def read_master():
    check(BASE.exists(),'Run stage 01 first')
    x=pd.read_csv(BASE,keep_default_na=False)
    root=corpus_root()
    x['text_path']=[root/p for p in x.text_path]
    check(all(sha(r.text_path)==r.digest for r in x.itertuples()),'Source files changed after stage 01')
    return x

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--survey',type=Path,default=ROOT/'data'/'ICNALE_Survey_202603.xlsx')
    args=parser.parse_args()
    root=corpus_root()
    individual=one_path((d for d in root.rglob('*') if d.is_dir() and ('unclassified_unmerged' in d.name.lower() or 'individual' in d.name.lower())),'unmerged essay directory')
    rows=[]
    words={}
    for path in sorted(individual.rglob('*.txt'),key=lambda p:p.as_posix()):
        row=parse(path.name)
        if row.get('country') not in IDENTITY:continue
        text=content(path)
        tokens=normalized(text)
        check(len(tokens)>0,'Empty essay')
        words[row['essay_id']]=tokens
        rows.append(dict(**row,text_path=path.relative_to(root).as_posix(),digest=sha(path),word_count=len(tokens),replacement_chars=text.count('\ufffd')))
    check(len(rows)==480 and len(words)==480,'Expected 480 distinct texts')
    x=ratings(pd.DataFrame(rows),root)
    survey(x,args.survey)
    original=validate(x)
    check(x.groupby('digest').pair_id.nunique().max()==1,'Duplicate texts across different pairs')
    distances={}
    for pair in x.pair_id.unique():
        a,b=words[pair+'_ORIG'],words[pair+'_EDIT']
        common=sum(m.size for m in SequenceMatcher(None,a,b,autojunk=False).get_matching_blocks())
        distances[pair]=len(a)+len(b)-2*common
    x['edit_distance']=x.pair_id.map(distances)
    # The original pilot used one writer per region and proficiency cell.
    writers=x.drop_duplicates('participant_id').sort_values('participant_id')
    pilot=writers.groupby(['country','proficiency']).sample(n=1,random_state=PILOT_SEED)
    check(len(pilot)==12,'Pilot sample mismatch')
    calibration={normalized(content(p)) for p in calibration_folder().rglob('*.txt')}
    excluded=original.loc[original.essay_id.map(lambda k:words[k] in calibration),['participant_id']]
    check(len(calibration)==len(excluded)==excluded.participant_id.nunique()==8,'Calibration overlap mismatch')
    save(pilot[['participant_id']],WORK/'pilot.csv')
    save(excluded.sort_values('participant_id'),WORK/'exclude.csv')
    save(x,BASE)
    print('Prepared 120 writers, 240 pairs, 12 pilot writers and 8 calibration writers.')
    print('Texts with replacement characters:',int((x.replacement_chars>0).sum()))

if __name__=='__main__':
    main()
