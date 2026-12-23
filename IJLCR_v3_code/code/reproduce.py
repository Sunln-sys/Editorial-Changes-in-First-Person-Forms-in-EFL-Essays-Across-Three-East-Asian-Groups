from base import *
import runpy,importlib.metadata as md
assert survey.is_file()
pkgs='spacy en-core-web-sm numpy pandas statsmodels scipy openpyxl click typer patsy'.split()
print({k:md.version(k) for k in pkgs},flush=True)
out([dict(package=k,version=md.version(k)) for k in pkgs],'versions')
assert md.version('spacy')=='3.7.5' and md.version('en-core-web-sm')=='3.7.1'
for stage in (2,3,4):
    print('stage',stage,flush=True)
    if stage==4:al.main()
    else:runpy.run_path(str(next(S.glob(f'0{stage}_*.py'))),run_name='__main__')
