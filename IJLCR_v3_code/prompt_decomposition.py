"""Reproduce the prompt-specific frequency decomposition in Table 2.

Run after the ICNALE analysis. Supply the path to the supplementary
experiment folder if this script is moved. Only aggregate values are printed.
Requires Python 3 and NumPy.
"""
from pathlib import Path
import sys
rs=(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent)/'results'
import csv,numpy as np
from collections import defaultdict
def rows(name):return list(csv.DictReader(name.open(encoding='utf-8-sig')))
t=rs.parent/'private/editorial-changes-efl/work'
top={r['pair_id']:r['topic'] for r in rows(t/'essay_master.csv')}
u=defaultdict(dict)
for r in rows(t/'paired_counts.csv'):
 if r['group']=='Self_Mentions' and r['rule']=='surface': u[r['participant_id']][top[r['pair_id']]]=r
g=defaultdict(list)
y=[]
for j,i in enumerate(sorted(u)):
 v=[u[i][k] for k in ['PTJ0','SMK0']]
 g[tuple(q['stratum'] for q in v)].append(j)
 y.append([[int(q[f]) for f in ['n_orig','n_edit','words_orig','words_edit']] for q in v])
a,b,m,n=np.array(y).transpose(2,0,1)
rng=np.random.default_rng(20261217)
idx=np.hstack([rng.choice(g[k],(5000,len(g[k]))) for k in sorted(g)])
C=(b-a)*1000/m
L=1000*b*(1/n-1/m)
R=(b-a)*1000/n
Q=1000*a*(1/n-1/m)
assert np.allclose(C+L,R+Q)
def summary(z):
 return np.r_[z.mean(),np.percentile(z[idx].mean(1),[2.5,97.5])]
vals=np.array([[summary(z[:,0]),summary(z[:,1]),summary(z[:,1]-z[:,0]),summary(z.mean(1))] for z in [1000*a/m,1000*b/n,C,L,C+L,R,Q,(C+R)/2,(L+Q)/2]])
print('measure,scope,estimate,lo,hi')
for label,data in zip(('original','edited','count','length','change','count_reverse','length_reverse','count_symmetric','length_symmetric'),vals):
 for scope,summary_row in zip(('jobs','smoking','smoking_minus_jobs','overall'),data):
  print(label,scope,*summary_row,sep=',')
assert np.allclose(vals[4,2],[1.39610068,.33091368,2.53868855])
