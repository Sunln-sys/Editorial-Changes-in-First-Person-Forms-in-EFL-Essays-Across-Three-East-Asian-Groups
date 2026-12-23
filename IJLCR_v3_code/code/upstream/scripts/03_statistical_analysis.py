"""Estimate writer-level effects, sensitivity analyses and exploratory regression models."""
import os
from pathlib import Path
from importlib import import_module

for variable in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[variable]='1'

import numpy as np
import pandas as pd

data=import_module('01_data_preprocessing')
check=data.check
save=data.save
P=data.WORK
T=data.TABLES
tables=data.EXTENSION
CATS=data.CATS
SCORES=data.SCORES
SELF='Self_Mentions'
pid='participant_id'

from itertools import combinations
import warnings
from patsy import dmatrix,build_design_matrices
import scipy.stats as st
from scipy.stats import f
from scipy.special import expit
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

freq=import_module('02_frequency_analysis')
OUT=data.DESIGN
local=P
validate=data.validate
write=freq.write
pilot=P/'pilot.csv'
sing=['i','me','my','mine','myself']
plural=['we','us','our','ours','ourselves']
cfg={'primary_group': 'Self_Mentions', 'comparison_model': 'changed ~ C(proficiency) + C(stratum)', 'level_order': ['A2', 'B1_1', 'B1_2', 'B2_0'], 'permutations': 19999, 'permutation_seed': 20261219, 'bootstrap_resamples': 5000, 'bootstrap_seed': 20261217, 'secondary_rule_checks': ['word', 'lemma', 'restricted'], 'cluster': 'participant_id', 'alpha': 0.05, 'simulation': {'seed': 20261218, 'replications': 5000, 'permutations': 999, 'midpoint': 0.4, 'icc': [0, 0.25, 0.5], 'gaps': [0, 0.1, 0.2, 0.3, 0.4, 0.5]}}
L=cfg['level_order']
B=cfg['bootstrap_resamples']
seed=cfg['bootstrap_seed']
def tab(data,name):
    df=pd.DataFrame(data)
    save(df,tables/(name+'.csv'))
    return df

def statistic(x,y):
    n,k=x.shape
    g=n//2
    proj=np.linalg.solve(x.T@x,x.T)
    beta=y@proj.T
    residual=y-beta@x.T
    # First 3 slopes represent the proficiency factor after the intercept.
    z=(residual[:,:,None]*proj[1:4].T).reshape(len(y),g,2,3).sum(axis=2)
    cov=(z.transpose(0,2,1)@z)*(g/(g-1))*((n-1)/(n-k))
    slopes=beta[:,1:4]
    return np.einsum('bi,bij,bj->b',slopes,np.linalg.inv(cov),slopes)/3


def permutation_matrix(a,plan,b,seed):
    w=a.groupby('participant_id',sort=True).agg(proficiency=('proficiency','first'),
                                               editor_pattern=('stratum','/'.join))
    z=np.asarray(dmatrix("C(editor_pattern)",w,eval_env=-1))
    labels=pd.get_dummies(w.proficiency,drop_first=True,dtype=float).to_numpy()
    res=labels-z@np.linalg.lstsq(z,labels,rcond=None)[0]
    check(np.linalg.matrix_rank(res)==3,'Proficiency contrasts are not estimable')
    q=np.linalg.qr(res)[0]
    rng=np.random.default_rng(seed)
    idx=np.tile(np.arange(len(w)),(b+1,1))
    for ids in w.groupby('editor_pattern').indices.values():
        idx[1:,ids]=rng.permuted(idx[1:,ids],axis=1)
    return q[idx].transpose(1,0,2).reshape(len(w),-1)


def permutation_p(author_means,mat):
    ss=np.square((author_means@mat).reshape(len(author_means),-1,3)).sum(axis=2)
    return (ss>=ss[:,0:1]-1e-12).mean(axis=1)

def simulate():
    """Simulate rejection rates separately from the observed proficiency test."""
    plan=cfg
    scenario=plan['simulation']
    a=validate(data.read_master()).sort_values(['participant_id','topic'])
    check(a.groupby('participant_id').size().eq(2).all(),'Both prompts are required')
    mat=dmatrix(plan['comparison_model'].split('~')[1],a,eval_env=-1)
    perms=permutation_matrix(a,plan,scenario['permutations'],plan['permutation_seed'])
    check(mat.design_info.term_name_slices['C(proficiency)']==slice(1,4),'Unexpected coefficient order')
    x=np.asarray(mat)
    g=len(a)//2
    check(np.linalg.matrix_rank(x)==x.shape[1],'Rank-deficient simulation model')
    levels=pd.Categorical(a.proficiency, categories=plan['level_order']).codes[::2]
    rng=np.random.default_rng(scenario['seed'])
    n=scenario['replications']
    crit=f.isf(plan['alpha'],3,g-1)
    rows=[]
    for icc in scenario['icc']:
        # Shared uniform draw with probability icc; same marginal at both topics.
        u=rng.random((n,g))
        v=np.where(rng.random((n,g))<icc,u,rng.random((n,g)))
        for gap in scenario['gaps']:
            p=scenario['midpoint']+gap*(levels/3-.5)
            y=np.stack([u<p,v<p],axis=2).reshape(n,2*g).astype(float)
            fs=np.concatenate([statistic(x,b) for b in np.array_split(y,20)])
            means=y.reshape(n,g,2).mean(axis=2)
            ps=np.concatenate([permutation_p(m,perms) for m in np.array_split(means,20)])
            rate=float(np.mean(ps<=plan['alpha']))
            rows.append(dict(icc=icc,gap_pp=round(gap*100),replications=n,
                 rejection_rate=rate,mc_se=np.sqrt(rate*(1-rate)/n),cr1_rejection_rate=np.mean(fs>crit)))
    s=pd.DataFrame(rows)
    save(s,OUT/'simulation.csv')

def index_boot(w,blocks='pattern'):
    rng=np.random.default_rng(seed)
    return np.hstack([rng.choice(ids,(B,len(ids))) for ids in w.groupby(blocks).indices.values()])

def ci(z):
    return np.nanpercentile(z,[2.5,97.5],axis=0)

def primary(d,name,do_boot=False):
    a=d.sort_values([pid,'topic']).copy()
    a['stratum']=a.pattern
    w=a.groupby(pid).agg(mean_changed=('changed','mean'),editor_pattern=('pattern','first'),
                         proficiency=('proficiency','first')).rename(columns={'editor_pattern':'pattern'})
    x=dmatrix('C(proficiency)+C(pattern)',w,eval_env=-1)
    check(list(x.design_info.column_names[1:4])==['C(proficiency)[T.'+k+']' for k in L[1:]],'level order')
    z=np.asarray(x)
    check(np.linalg.matrix_rank(z)==z.shape[1],'rank')
    y=w.mean_changed.to_numpy()
    bet=np.linalg.lstsq(z,y,rcond=None)[0]
    pm=permutation_matrix(a.drop_duplicates(pid),cfg,cfg['permutations'],cfg['permutation_seed'])
    ss=((y@pm[:,:3])**2).sum()
    reduced=w.groupby('pattern').mean_changed.transform('mean').to_numpy()
    check(np.isclose(ss,((y-reduced)**2).sum()-((y-z@bet)**2).sum()),'partial ss')
    pv=permutation_p(y[None,:],pm)[0]
    row=dict(sample=name,authors=len(w),pairs=len(a),changed_pairs=int(a.changed.sum()),mean_y=y.mean(),
             rank=z.shape[1],partial_ss=ss,p_perm=pv,**dict(zip(L[1:],bet[1:4])))
    if not do_boot:
        return row
    idx=index_boot(w)
    estimates=[]
    for ix in idx:
        coef,_,rank,_=np.linalg.lstsq(z[ix],y[ix],rcond=None)
        if rank==len(coef):
            estimates.append(coef)
    low,hi=ci(estimates)
    summary=[]
    for j,t in enumerate(x.design_info.column_names):
        summary.append(dict(term=t,estimate=bet[j],boot_se=np.std(estimates,axis=0,ddof=1)[j],
                            low=low[j],high=hi[j],valid=len(estimates),requested=B))
    write(summary,'bootstrap_coefficients')
    tab=[]
    for level,g in a.groupby('proficiency'):
        u=g.groupby(pid).changed.mean().to_numpy()
        l,r=ci(np.random.default_rng(seed).choice(u,(B,len(u))).mean(axis=1))
        tab.append(dict(level=level,authors=len(u),pairs=len(g),changed=g.changed.sum(),rate=u.mean(),
                        low=l,high=r,zero=(u==0).sum(),once=(u==.5).sum(),twice=(u==1).sum()))
    write(tab,'primary_levels')
    save(w.reset_index(),P/'authors.csv')
    rows=[]
    for i,j in combinations(L,2):
        v=w[w.proficiency.isin([i,j])]
        zz=np.asarray(dmatrix('C(pattern)',v,eval_env=-1))
        l=(v.proficiency==j).to_numpy(float)
        r=l-zz@np.linalg.lstsq(zz,l,rcond=None)[0]
        response=v.mean_changed.to_numpy()
        rng=np.random.default_rng(cfg['permutation_seed'])
        ix=np.tile(np.arange(len(v)),(cfg['permutations']+1,1))
        for ids in v.groupby('pattern').indices.values():
            ix[1:,ids]=rng.permuted(ix[1:,ids],axis=1)
        changes=(r[ix]@response)/(r@r)
        rows.append(dict(contrast=j+' vs '+i,authors=len(v),difference=changes[0],
                         p_perm=(abs(changes)>=abs(changes[0])-1e-12).mean()))
    tests=pd.DataFrame(rows)
    tests['holm']=multipletests(tests.p_perm,method='holm')[1]
    write(tests,'group_comparisons')
    print(row,flush=True)
    return row

def descriptions(p):
    des=[]; stats=[]; counts=[]; topics=[]
    for c,g in p.groupby('group'):
        a=g.groupby(pid)[['orig_rate','edit_rate','fixed_delta','delta_rate','changed','gain','loss','length_component']].mean()
        idx=index_boot(g.groupby(pid).pattern.first().to_frame())
        for k in a:
            vals=a[k].to_numpy()
            lo,hi=ci(vals[idx].mean(axis=1))
            raw=g[k]
            des.append(dict(group=c,variable=k,n_pairs=len(g),authors=len(vals),mean=vals.mean(),low=lo,high=hi,
                median=raw.median(),sd=raw.std(),iqr=raw.quantile(.75)-raw.quantile(.25)))
        for col in ['delta_rate','fixed_delta']:
            v=np.round(a[col].to_numpy(),10)
            nz=v[v!=0]; ranks=st.rankdata(abs(nz))
            stats.append(dict(group=c,measure=col,authors=len(v),nonzero=len(nz),mean=v.mean(),
                wilcoxon=st.wilcoxon(v,method='approx').statistic,p=st.wilcoxon(v,method='approx').pvalue,
                rank_biserial=ranks@np.sign(nz)/ranks.sum()))
        counts.append(dict(group=c,n_orig=g.n_orig.sum(),n_edit=g.n_edit.sum(),gain=g.gain.sum(),loss=g.loss.sum(),
            changed=g.changed.sum(),length_only=((g.changed==0)&(g.delta_rate!=0)).sum(),
            zero_orig=(g.n_orig==0).sum(),zero_edit=(g.n_edit==0).sum(),
            **g.direction.value_counts().to_dict()))
        for name,k in [('all',g),('same_editor',g[g.groupby(pid).editor.transform('nunique')==1])]:
            m=k.pivot(index=pid,columns='topic',values='changed')
            diff=(m.SMK0-m.PTJ0).to_numpy()
            l,h=ci(np.random.default_rng(seed).choice(diff,(B,len(m))).mean(axis=1))
            topics.append(dict(group=c,sample=name,n=len(m),ptj=m.PTJ0.sum(),smk=m.SMK0.sum(),
                ptj_only=(diff<0).sum(),smk_only=(diff>0).sum(),difference=diff.mean(),low=l,high=h))
    tests=pd.DataFrame(stats)
    tests['holm']=multipletests(tests.p,method='holm')[1]
    write(tests,'paired_tests')
    write(des,'descriptive_statistics');write(topics,'topic');write(pd.DataFrame(counts).fillna(0),'counts')
    def group_summary(d,cols):
        return d.groupby(['group']+cols).agg(pairs=('pair_id','size'),authors=(pid,'nunique'),
            changed=('changed','sum'),rate=('changed','mean'),orig=('orig_rate','mean'),edit=('edit_rate','mean'),
            orig_n=('n_orig','sum'),edit_n=('n_edit','sum'),gain=('gain','sum'),loss=('loss','sum')).reset_index()
    for cols in [['country'],['topic'],['country','proficiency','topic'],['country','editor'],['proficiency']]:
        write(group_summary(p,cols),'by_'+'_'.join(cols))
    e=p[p.editor=='E3']
    both=e[e.groupby(['group',pid]).topic.transform('size')==2]
    write(group_summary(e,['country','proficiency','topic']),'e3_cells')
    write(pd.concat([group_summary(s,['country']).assign(sample=n) for s,n in [(e,'all'),(both,'both')]]),'e3')
    write(group_summary(e,['country','topic']),'e3_topic')

def scores(d):
    agg=d.groupby(pid)[['changed']+SCORES].mean()
    idx=index_boot(d.groupby(pid).pattern.first().to_frame())
    rows=[]
    for s in SCORES:
        x=agg[s].to_numpy();y=agg.changed.to_numpy()
        rho,p=st.spearmanr(x,y)
        rx=st.rankdata(x[idx],axis=1); ry=st.rankdata(y[idx],axis=1)
        l,h=ci(np.mean(st.zscore(rx,axis=1)*st.zscore(ry,axis=1),axis=1))
        rows.append(dict(score=s,authors=len(agg),rho=rho,p=p,low=l,high=h))
    tab=pd.DataFrame(rows)
    tab['holm']=multipletests(tab.p,method='holm')[1]
    write(tab,'score_associations')

def sensitivity(d,allp,h):
    rows=[primary(d,'surface',True)]
    for r in cfg['secondary_rule_checks']:
        rows.append(primary(allp[(allp.rule==r)&(allp.group==SELF)],r))
    pilot_ids=pd.read_csv(pilot,usecols=[pid])[pid].unique()
    check(len(pilot_ids)==12,'pilot')
    for name,a in [('drop_conflicts',d[d.proficiency==d.info_cefr]),
                   ('survey_coding',d.assign(proficiency=d.info_cefr)),
                   ('exclude_flag_pair',d[~d.flag]),('exclude_flag_author',d[~d[pid].isin(d[d.flag][pid])]),
                   ('drop_pilot',d[~d[pid].isin(pilot_ids)])]:
        rows.append(primary(a,name))
    f=h[h.group==SELF]
    levels=[]
    for name,keys in [('singular',sing),('plural',plural)]+[('omit_'+k,[w for w in sing+plural if w!=k]) for k in sing+plural]:
        g=f[f.entry.isin(keys)].groupby(['pair_id','entry','version']).size().unstack(fill_value=0)
        ch=g.ORIG.ne(g.EDIT).groupby('pair_id').any()
        z=d.assign(changed=d.pair_id.map(ch).eq(True).astype(int))
        rows.append(primary(z,name))
        for level,b in z.groupby('proficiency'):
            levels.append(dict(sample=name,level=level,changed=b.changed.sum(),pairs=len(b)))
    write(rows,'sensitivity')
    write(levels,'subset_levels')
    u=h.groupby(['group','entry','pair_id','version']).size().unstack(fill_value=0)
    u['gain']=(u.EDIT-u.ORIG).clip(lower=0)
    u['loss']=(u.ORIG-u.EDIT).clip(lower=0)
    u['changes']=u.EDIT.ne(u.ORIG).astype(int)
    ix=pd.MultiIndex.from_tuples([(c,k) for k,c in freq.LEX.items()],names=['group','entry'])
    write(u.groupby(['group','entry']).sum().reindex(ix,fill_value=0).reset_index(),'terms')
    a=u.reset_index().merge(d[['pair_id','editor','topic','country',pid]],on='pair_id')
    write(a.groupby(['group','entry','country','editor','topic']).agg(
        orig=('ORIG','sum'),edit=('EDIT','sum'),gain=('gain','sum'),loss=('loss','sum'),
        changed=('changes','sum')).reset_index(),'terms_by_stratum')
    write(a[a.changes>0].groupby(['group','entry']).agg(authors=(pid,'nunique'),
        changed_pairs=('changes','sum')).reset_index(),'term_support')

def models(d):
    import warnings
    rows=[];diag=[]
    base='C(proficiency) + C(stratum)'
    d=d.copy()
    d['length100']=d.words_orig/100
    d['distance10']=d.edit_distance/10
    stacked=pd.concat([d.assign(n=d['n_'+v],words=d['words_'+v],edited=i) for i,v in enumerate(['orig','edit'])])
    def fit(name,g,formula,family=None):
        key=cfg['cluster']
        X=dmatrix(formula.split('~')[1],g,return_type='dataframe',eval_env=-1)
        y=g[formula.split('~')[0].strip()]
        m=X.to_numpy()
        info=dict(model=name,n=len(g),authors=g[key].nunique(),formula=formula,rank=np.linalg.matrix_rank(m),
            columns=m.shape[1],condition=np.linalg.cond(m),zero_share=(y==0).mean(),offset='log(words)' if family else 'none')
        diag.append(info)
        if info['rank']<info['columns']:
            info['status']='singular';return
        with warnings.catch_warnings(record=True) as wrn:
            warnings.simplefilter('always')
            if not family:
                res=sm.OLS(y,X).fit(cov_type='cluster',cov_kwds={'groups':g[key]},use_t=True)
                info.update(r2=res.rsquared,outside=int(((res.fittedvalues<0)|(res.fittedvalues>1)).sum()))
            else:
                res=sm.GEE(y.to_numpy(),m,groups=g[key].to_numpy(),offset=np.log(g.words.to_numpy()),
                    family=family,cov_struct=sm.cov_struct.Independence()).fit(maxiter=100)
                info['converged']=res.converged
                info['pearson_dispersion']=np.sum(res.resid_pearson**2)/res.df_resid
                mu=res.fittedvalues
                info['alpha_mom']=max(0,(((y.to_numpy()-mu)**2-mu).sum())/(mu**2).sum())
                info['alpha_used']=getattr(family,'alpha',0)
            info['warnings']=' | '.join(str(w.message) for w in wrn)
            info['status']='ok' if getattr(res,'converged',True) and np.isfinite(res.bse).all() else 'unstable'
            for t,coef,se,p,(lo,hi) in zip(X.columns,res.params,res.bse,res.pvalues,np.asarray(res.conf_int())):
                rows.append(dict(model=name,n=len(y),authors=info['authors'],formula=formula,term=t,
                  beta=coef,se=se,p=p,low=lo,high=hi,irr=np.exp(coef) if family else None,
                  irr_low=np.exp(lo) if family else None,irr_high=np.exp(hi) if family else None))
        return info
    for name,extra in [('cluster',''),('opportunity',' + length100 + n_orig'),('extent',' + length100 + n_orig + distance10')]:
        fit(name,d,'changed ~ '+base+extra)
    formula='n ~ C(proficiency) * edited + C(stratum) * edited'
    info=fit('Poisson',stacked,formula,sm.families.Poisson())
    if info['pearson_dispersion']>1 and info['alpha_mom']>0:
        fit('NB',stacked,formula,sm.families.NegativeBinomial(alpha=info['alpha_mom']))
    table=pd.DataFrame(rows)
    table['holm_within_model']=table.groupby('model').p.transform(lambda z:multipletests(z,method='holm')[1])
    write(table,'regression_results');write(diag,'diagnostics')

def compare(d):
    rejected=set(pd.read_csv(local/'exclude.csv')[pid])
    sets={'full':d,'without_calibration':d[~d[pid].isin(rejected)]}
    check(len(sets['without_calibration'])==224,'exclusion size')
    summary=[];influence=[]
    for name,g in sets.items():
        a=primary(g,name)
        w=g.groupby(pid).agg(mean=('changed','mean'),pattern=('pattern','first'),proficiency=('proficiency','first'))
        X=np.asarray(dmatrix('C(proficiency)+C(pattern)',w,eval_env=-1))
        y=w['mean'].to_numpy()
        def solve(idx):
            coef,_,rank,_=np.linalg.lstsq(X[idx],y[idx],rcond=None)
            return coef[1:4] if rank==X.shape[1] else np.full(3,np.nan)
        bts=np.asarray([solve(ix) for ix in index_boot(w)])
        lo,hi=ci(bts)
        keep=np.arange(len(y))
        loo=np.asarray([solve(keep[keep!=i]) for i in keep])
        for i,k in enumerate(L[1:]):
            a[k+'_lo']=lo[i];a[k+'_hi']=hi[i]
            influence.append(dict(sample=name,contrast=k,estimate=a[k],minimum=loo[:,i].min(),
                  maximum=loo[:,i].max(),max_abs_shift=abs(loo[:,i]-a[k]).max(),deletions=len(loo)))
        summary.append(dict(**a,valid=int(np.isfinite(bts).all(axis=1).sum())))
    check(np.isclose(summary[0]['p_perm'],pd.read_csv(T/'sensitivity.csv').iloc[0].p_perm),'Main test mismatch')
    tab(summary,'exclusion');tab(influence,'influence')
    marginal=[];params=[];diagnostics=[]
    for name,g in sets.items():
        g=g.copy().reset_index(drop=True)
        g['length100']=g.words_orig/100;g['distance10']=g.edit_distance/10
        support=g.groupby('stratum').proficiency.transform('nunique').eq(4)
        for model,extra in [('base',''),('opportunity',' + length100 + n_orig'),('extent',' + length100 + n_orig + distance10')]:
            formula='C(proficiency) + C(stratum)'+extra
            mat=dmatrix(formula,g,return_type='dataframe',eval_env=-1)
            X=mat.to_numpy()
            check(np.linalg.matrix_rank(X)==X.shape[1],'rank')
            with warnings.catch_warnings(record=True) as wrn:
                warnings.simplefilter('always')
                res=sm.GEE(g.changed.to_numpy(),X,groups=g[pid].to_numpy(),family=sm.families.Binomial(),
                    cov_struct=sm.cov_struct.Independence()).fit(maxiter=100)
            check(res.converged and np.isfinite(res.bse).all(),'gee failed')
            diagnostics.append(dict(sample=name,model=model,formula=formula,n=len(g),authors=g[pid].nunique(),
                rank=X.shape[1],converged=res.converged,minimum=res.fittedvalues.min(),maximum=res.fittedvalues.max(),
                std_pairs=support.sum(),std_authors=g.loc[support,pid].nunique(),
                warning=' | '.join(str(v.message) for v in wrn)))
            for t,b,se,p,(l,h) in zip(mat.columns,res.params,res.bse,res.pvalues,res.conf_int()):
                params.append(dict(sample=name,model=model,term=t,beta=b,se=se,low=l,high=h,p=p,odds_ratio=np.exp(b)))
            probs=[];deriv=[]
            for level in L:
                new=g[support].copy();new['proficiency']=level
                Z=np.asarray(build_design_matrices([mat.design_info],new)[0])
                pr=expit(Z@res.params)
                probs.append(pr.mean());deriv.append((pr*(1-pr))@Z/len(Z))
            for i,k in enumerate(L[1:],1):
                grad=deriv[i]-deriv[0]
                se=np.sqrt(grad@res.cov_params()@grad)
                diff=probs[i]-probs[0]
                from scipy.stats import norm
                marginal.append(dict(sample=name,model=model,level=k,p_a2=probs[0],probability=probs[i],
                    difference=diff,se=se,low=diff-1.959964*se,high=diff+1.959964*se,p=2*norm.sf(abs(diff/se))))
    mar=pd.DataFrame(marginal)
    mar['holm']=mar.groupby(['sample','model']).p.transform(lambda v:multipletests(v,method='holm')[1])
    tab(mar,'logit_margins');tab(params,'logit_coefficients');tab(diagnostics,'logit_diagnostics')


def main():
    check((P/'paired_counts.csv').exists(),'Run stage 02 first')
    _,p,allp,h=freq.inputs()
    d=p[p.group==SELF]
    sensitivity(d,allp,h)
    descriptions(p)
    scores(d)
    models(d)
    compare(d)
    simulate()
    print('Completed the primary test, robustness checks, models and simulation.')

if __name__=='__main__':
    main()
