"""Regenerate the four English manuscript figures from aggregate tables."""
from pathlib import Path
from matplotlib.colors import ListedColormap
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'results/automatic/tables'
tables=ROOT/'results/extension/tables'
figs=ROOT/'results/extension/figures'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np



BLUE,TEAL,GOLD,RED = '#214765','#14786F','#B86A14','#A6403C'
COLORS = [BLUE,TEAL,GOLD,RED]
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],
                     'font.size':11,'axes.titleweight':'bold','axes.spines.top':False,
                     'axes.spines.right':False,'axes.labelcolor':'#233D51','axes.titlepad':12,
                     'pdf.fonttype':42,'figure.facecolor':'white','axes.prop_cycle':plt.cycler(color=COLORS)})

def savefig(f,name):
    for ext in ['png','tiff','pdf']:
        opts={'pil_kwargs':{'compression':'tiff_lzw'}} if ext=='tiff' else {}
        f.savefig(figs/(name+'.'+ext),dpi=300,facecolor='white',**opts)
    plt.close(f)

def draw():
    plt.rcParams.update({'font.size':12,'axes.spines.left':False,'axes.spines.bottom':False})
    t=lambda name:pd.read_csv(tables/(name+'.csv'))
    d=pd.read_csv(OLD/'by_country_editor.csv').query("group=='Self_Mentions'")
    x=d.pivot(index='country',columns='editor',values='pairs').fillna(0)
    f,a=plt.subplots(figsize=(7.15,2.65));f.subplots_adjust(left=.12,right=.96,bottom=.23,top=.81)
    left=np.zeros(3)
    for col,c in zip(x,[BLUE,TEAL,GOLD,RED]):
        b=a.barh(range(3),x[col],left=left,color=c,height=.65,label=col)
        a.bar_label(b,labels=[str(int(v)) if v else '' for v in x[col]],label_type='center',color='white',weight='bold')
        left+=x[col]
    a.set(yticks=range(3),yticklabels=x.index,xlim=(0,80),xlabel='Essay pairs')
    a.invert_yaxis();a.tick_params(length=0);a.legend(frameon=False,ncol=4,loc='lower center',bbox_to_anchor=(.5,.94))
    savefig(f,'f1_editors')
    g=t('paradigm')
    f,a=plt.subplots(figsize=(7.15,3.24));f.subplots_adjust(left=.265,right=.94,top=.78,bottom=.20)
    left=np.zeros(5)
    for k,c,lab in [('up',TEAL,'Gain'),('down',RED,'Loss'),('composition',GOLD,'Composition only')]:
        a.barh(range(5),g[k],left=left,height=.59,color=c,label=lab)
        left+=g[k]
    for i,v in enumerate(left):a.text(v+1.2,i,str(int(v)),va='center',color=BLUE)
    a.set(yticks=range(5),yticklabels=['Subject forms','Object forms','Possessive det.','Independent poss.','Reflexives'],xlim=(0,70),xlabel='Pairs with a change, out of 240')
    a.invert_yaxis();a.tick_params(length=0);a.legend(frameon=False,ncol=3,loc='lower center',bbox_to_anchor=(.37,.99),columnspacing=1.1,fontsize=11)
    savefig(f,'f2_forms')
    g=t('exclusion').iloc[0]
    f,a=plt.subplots(figsize=(7.15,2.75));f.subplots_adjust(left=.18,right=.97,bottom=.26,top=.97)
    a.axvline(0,c='#888888',ls='--')
    for i,k in enumerate(['B1_1','B1_2','B2_0']):
        m=g[k]*100;l=g[k+'_lo']*100;h=g[k+'_hi']*100
        a.errorbar(m,2-i,xerr=[[m-l],[h-m]],fmt='o',color=TEAL,capsize=4,lw=1.8)
        a.text(m,2-i+.18,f'{m:+.1f}',ha='center',color=BLUE,fontsize=11)
    a.set(yticks=[2,1,0],yticklabels=['Lower B1','Upper B1','B2+'],ylim=(-.42,2.6),xlim=(-32,16),xlabel='Adjusted difference from A2 (percentage points)')
    a.tick_params(length=0);savefig(f,'f3_levels')
    g=t('calibration_cells')
    f,a=plt.subplots(figsize=(7.15,3.7));f.subplots_adjust(left=.125,right=.87,top=.87,bottom=.17)
    matrix=g.pivot(index='source',columns='editor',values='changed')
    values=np.zeros((8,5),int)
    for r in g.itertuples():
        i=matrix.index.get_loc(r.source);j=matrix.columns.get_loc(r.editor)
        values[i,j]=0 if not r.changed else 1 if r.net<0 else 2 if r.net==0 else 3
        a.text(j,i,('0*' if not r.net else f'{r.net:+d}') if r.changed else '\u2013',
               ha='center',va='center',color='white' if r.changed else BLUE,weight='bold')
    a.imshow(values,aspect='auto',cmap=ListedColormap(['#e6edef',RED,GOLD,TEAL]),vmin=0,vmax=3)
    a.set(xticks=range(5),xticklabels=matrix.columns,yticks=range(8),yticklabels=matrix.index)
    a.xaxis.tick_top();a.tick_params(length=0,pad=6)
    for y in np.arange(.5,7.6):a.axhline(y,color='white',lw=2)
    for x in np.arange(.5,4.6):a.axvline(x,color='white',lw=2)
    for i,n in enumerate(matrix.sum(axis=1)):a.text(4.72,i,f'{n}/5',color=BLUE,va='center',fontsize=11)
    f.text(.5,.044,'\u2013   No change                0*   Composition only                +/\u2212   Net count change',ha='center',fontsize=11)
    savefig(f,'f4_calibration')


if __name__=='__main__':
    for directory,filename in [(OLD,'by_country_editor.csv'),(tables,'exclusion.csv'),(tables,'paradigm.csv'),(tables,'calibration_cells.csv')]:
        if not (directory/filename).is_file():
            raise SystemExit('Missing '+filename+'. Run stages 01 to 04 or supply aggregate tables.')
    figs.mkdir(exist_ok=True,parents=True)
    draw()
    print('Saved four figures in PNG, TIFF and PDF formats.')
