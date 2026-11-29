"""600 dpi chemical-space figures with all points and reference-fitted axes."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.text import Text
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages
from scipy.ndimage import gaussian_filter

OUT=Path(__file__).resolve().parent;DATA=OUT/'data';FIG=OUT/'figures';FIG.mkdir(exist_ok=True)
for file in ['times.ttf','timesbd.ttf','timesi.ttf','timesbi.ttf']:font_manager.fontManager.addfont('C:/Windows/Fonts/'+file)
plt.rcParams.update({'font.family':'Times New Roman','font.size':9,'axes.labelsize':9,'axes.titlesize':9,
                     'axes.linewidth':.65,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':False,
                     'xtick.labelsize':8,'ytick.labelsize':8,'xtick.direction':'out','ytick.direction':'out',
                     'xtick.major.width':.65,'ytick.major.width':.65,'legend.fontsize':8,'legend.frameon':False,
                     'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.dpi':600,
                     'savefig.facecolor':'white','figure.facecolor':'white'})
assert Path(font_manager.findfont('Times New Roman',fallback_to_default=False)).name.lower()=='times.ttf'
ZCOLOR='#858585';GCOLOR='#2D6D99'
SEEDS=[42,123,333,999];COLORS={42:'#3E6C9A',123:'#CE8448',333:'#3F8C7D',999:'#8C70A5'}
MARKERS={42:'o',123:'s',333:'^',999:'D'}
z=pd.read_csv(DATA/'zinc_coordinates.csv.gz',keep_default_na=False)
g=pd.read_csv(DATA/'aiemg_coordinates.csv',keep_default_na=False)
summary=pd.read_csv(DATA/'comparison_summary.csv')
meta=json.loads((DATA/'projection_metadata.json').read_text())
ratios={'fp':meta['fingerprint_pca_variance'],'prop':meta['descriptor_pca_variance']}
limits={}
for prefix in ['fp','prop']:
    bb=[]
    for i in [1,2]:
        key=prefix+'_pc'+str(i);lo=min(z[key].min(),g[key].min());hi=max(z[key].max(),g[key].max());pad=(hi-lo)*.035
        bb.append((lo-pad,hi+pad))
    limits[prefix]=bb
book=PdfPages(OUT/'AIEMG_ZINC250k_chemical_space.pdf');quality=[]

def finish(fig,name):
    fig.canvas.draw()
    fonts=sorted({t.get_fontproperties().get_name() for t in fig.findobj(Text) if t.get_text()})
    assert fonts==['Times New Roman']
    for extension in ['png','pdf','svg']:fig.savefig(FIG/(name+'.'+extension),dpi=600)
    book.savefig(fig,dpi=600)
    quality.append(dict(figure=name,pixels=[round(x*600) for x in fig.get_size_inches()],fonts=fonts))
    plt.close(fig)

def axes_space(ax,prefix):
    ax.set(xlim=limits[prefix][0],ylim=limits[prefix][1],
           xlabel='PC1 (%.2f%%)'%(100*ratios[prefix][0]),ylabel='PC2 (%.2f%%)'%(100*ratios[prefix][1]))

def label(ax,s):ax.text(-.15,1.04,'('+s+')',transform=ax.transAxes,fontweight='bold',fontsize=10,va='bottom')

def overlay(ax,sub,prefix,color=GCOLOR):
    ax.scatter(z[prefix+'_pc1'],z[prefix+'_pc2'],s=.65,c=ZCOLOR,alpha=.12,edgecolors='none',rasterized=True)
    ax.scatter(sub[prefix+'_pc1'],sub[prefix+'_pc2'],s=2.5,c=color,alpha=.38,edgecolors='none',rasterized=True)
    axes_space(ax,prefix)

fig,axs=plt.subplots(1,2,figsize=(7.2,3.6))
fig.subplots_adjust(left=.095,right=.975,bottom=.16,top=.80,wspace=.34)
for ax,prefix,title,tag in zip(axs,['fp','prop'],['Morgan fingerprints','Physicochemical descriptors'],'ab'):
    overlay(ax,g,prefix);ax.set_title(title,pad=8);label(ax,tag)
fig.legend(handles=[Line2D([],[],marker='o',ls='',color=ZCOLOR,ms=4,label='ZINC250k (n = {:,})'.format(len(z))),
                    Line2D([],[],marker='o',ls='',color=GCOLOR,ms=4,label='AIEMG (n = {:,})'.format(len(g)))],
           loc='upper center',bbox_to_anchor=(.54,.99),ncol=2,columnspacing=2.5)
finish(fig,'FigCS1_all_generated_vs_ZINC250k')

fig,axs=plt.subplots(2,2,figsize=(7.2,5.8))
fig.subplots_adjust(left=.10,right=.97,bottom=.10,top=.89,wspace=.32,hspace=.43)
for ax,seed,tag in zip(axs.flat,SEEDS,'abcd'):
    sub=g[g.seeds.astype(str).str.split(';').apply(lambda v:str(seed) in v)]
    overlay(ax,sub,'fp',COLORS[seed]);ax.set_title('Seed %d (n = %s)'%(seed,format(len(sub),',')),pad=7);label(ax,tag)
fig.legend(handles=[Line2D([],[],marker='o',ls='',color=ZCOLOR,ms=4,label='ZINC250k')]+[
    Line2D([],[],marker='o',ls='',color=COLORS[s],ms=4,label=str(s)) for s in SEEDS],
    loc='upper center',bbox_to_anchor=(.54,.99),ncol=5,columnspacing=1.8)
finish(fig,'FigSCS1_each_seed_vs_ZINC250k')

def contours(ax,frame,prefix,color):
    xedges=np.linspace(*limits[prefix][0],161);yedges=np.linspace(*limits[prefix][1],161)
    h,_,_=np.histogram2d(frame[prefix+'_pc1'],frame[prefix+'_pc2'],bins=[xedges,yedges])
    assert int(h.sum())==len(frame)
    h=gaussian_filter(h.astype(float),sigma=3.0,mode='constant');h/=h.sum()
    values=np.sort(h.ravel())[::-1];mass=np.cumsum(values)
    for prob,ls in [(0.95,'--'),(0.50,'-')]:
        level=values[min(len(values)-1,np.searchsorted(mass,prob))]
        ax.contour((xedges[1:]+xedges[:-1])/2,(yedges[1:]+yedges[:-1])/2,h.T,
                   levels=[level],colors=[color],linestyles=[ls],linewidths=[1.05])
    axes_space(ax,prefix)

fig,axs=plt.subplots(2,2,figsize=(7.2,6.0))
fig.subplots_adjust(left=.10,right=.97,bottom=.10,top=.88,wspace=.38,hspace=.50)
for ax,prefix,title,tag in zip(axs[0],['fp','prop'],['Morgan fingerprints','Physicochemical descriptors'],'ab'):
    contours(ax,z,prefix,ZCOLOR);contours(ax,g,prefix,GCOLOR);ax.set_title(title,pad=7);label(ax,tag)
fig.legend(handles=[Line2D([],[],color=ZCOLOR,label='ZINC250k'),Line2D([],[],color=GCOLOR,label='AIEMG'),
                    Line2D([],[],color='black',ls='-',label='50% mass'),Line2D([],[],color='black',ls='--',label='95% mass')],
           loc='upper center',bbox_to_anchor=(.54,.99),ncol=4,columnspacing=1.2)
ax=axs[1,0]
for seed in SEEDS:
    sub=g[g.seeds.astype(str).str.split(';').apply(lambda v:str(seed) in v)]
    x,count=np.unique(sub.nearest_zinc_tanimoto.to_numpy(),return_counts=True)
    ax.step(np.r_[0,x],np.r_[0,np.cumsum(count)/len(sub)],where='post',color=COLORS[seed],lw=.9,label=str(seed))
x,count=np.unique(g.nearest_zinc_tanimoto.to_numpy(),return_counts=True)
ax.step(np.r_[0,x],np.r_[0,np.cumsum(count)/len(g)],where='post',color='black',lw=1.0,label='Pooled')
ax.set(xlim=(0,1),ylim=(0,1.02),xlabel='Nearest-ZINC Tanimoto similarity',ylabel='Cumulative fraction')
ax.legend(loc='upper left',ncol=1,handlelength=1.2,labelspacing=.25,borderaxespad=.15,fontsize=7)
label(ax,'c')
ax=axs[1,1]
for seed,offset in zip(SEEDS,[-.15,-.05,.05,.15]):
    row=summary[summary.seed.astype(str)==str(seed)].iloc[0]
    ax.scatter(np.array([0,1])+offset,[100*row.exact_novelty,100*row.scaffold_novelty],color=COLORS[seed],marker=MARKERS[seed],s=23,zorder=3)
row=summary[summary.seed.astype(str)=='pooled'].iloc[0]
ax.scatter([0,1],[100*row.exact_novelty,100*row.scaffold_novelty],color='black',marker='_',s=130,linewidths=1.8,zorder=4)
ax.set(xticks=[0,1],xticklabels=['Molecular','Scaffold'],xlim=(-.4,1.4),ylim=(0,105),ylabel='Novelty to ZINC250k (%)')
label(ax,'d')
finish(fig,'FigSCS2_density_similarity_novelty')
book.close()
(DATA/'figure_quality.json').write_text(json.dumps(quality,indent=2),encoding='utf-8')
print('Created 3 figures and combined PDF',flush=True)
