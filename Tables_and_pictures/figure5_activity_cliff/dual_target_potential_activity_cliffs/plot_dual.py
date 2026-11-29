"""Publication figures; vector chemical depictions, Times New Roman, 600 dpi."""
from pathlib import Path
import json, re, math, xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.text import Text
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch, Ellipse, Polygon
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages

OUT=Path(__file__).resolve().parent; DATA=OUT/'data'; FIG=OUT/'figures'; FIG.mkdir(exist_ok=True)
SEEDS=[42,123,333,999]
COLORS={42:'#3E6C9A',123:'#CE8448',333:'#3F8C7D',999:'#8C70A5'}
MARKERS={42:'o',123:'s',333:'^',999:'D'}
for file in ['times.ttf','timesbd.ttf','timesi.ttf','timesbi.ttf']:
    font_manager.fontManager.addfont('C:/Windows/Fonts/'+file)
plt.rcParams.update({'font.family':'Times New Roman','font.size':9,'axes.labelsize':9,
                     'axes.titlesize':9,'axes.linewidth':.65,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.grid':False,'xtick.labelsize':8,
                     'ytick.labelsize':8,'xtick.direction':'out','ytick.direction':'out',
                     'xtick.major.width':.65,'ytick.major.width':.65,'xtick.major.size':3,
                     'ytick.major.size':3,'legend.fontsize':8,'legend.frameon':False,
                     'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
                     'savefig.dpi':600,'savefig.facecolor':'white','figure.facecolor':'white'})
assert Path(font_manager.findfont('Times New Roman',fallback_to_default=False)).name.lower()=='times.ttf'
online=pd.read_csv(DATA/'online_similarity_ge_0p5.csv')
posthoc=pd.read_csv(DATA/'posthoc_similarity_ge_0p5.csv')
union=pd.read_csv(DATA/'all_target_or_mean_similarity_ge_0p5.csv')
summary=pd.read_csv(DATA/'summary_by_seed.csv')
threshold=pd.read_csv(DATA/'similarity_thresholds.csv')
hist=np.load(DATA/'landscape_histograms.npz')
trajectory=pd.read_csv(DATA/'online_trajectories.csv')
quality=[]
book=PdfPages(OUT/'Dual_activity_cliff_figures.pdf')

def finish(fig,name,extra_book=None,pdf=True):
    fig.canvas.draw()
    fonts=sorted({t.get_fontproperties().get_name() for t in fig.findobj(Text) if t.get_text()})
    assert fonts==['Times New Roman'],fonts
    fig.savefig(FIG/(name+'.png'),dpi=600)
    fig.savefig(FIG/(name+'.svg'))
    if pdf: fig.savefig(FIG/(name+'.pdf'))
    book.savefig(fig,dpi=600)
    if extra_book is not None: extra_book.savefig(fig,dpi=600)
    quality.append(dict(figure=name,pixels=[int(round(x*600)) for x in fig.get_size_inches()],fonts=fonts,
                        molecule_labels='Times New Roman vector outlines from RDKit fontFile' if 'pairs' in name else None))
    plt.close(fig)

def letter(ax,t,x=-.16): ax.text(x,1.05,'('+t+')',transform=ax.transAxes,fontweight='bold',fontsize=10,va='bottom')

# All final within-run unordered pairs. Grey bins represent exact counts, no point sampling.
fig,axs=plt.subplots(2,2,figsize=(7.2,5.6))
fig.subplots_adjust(left=.11,right=.86,bottom=.11,top=.91,wspace=.35,hspace=.42)
xe,ye=hist['similarity_edges'],hist['difference_edges']
ymax=math.ceil(float(summary.max_abs_delta_vina.max()))
max_bin=max(float(hist[str(seed)].max()) for seed in SEEDS)
norm=LogNorm(vmin=1,vmax=max_bin)
for ax,seed,tag in zip(axs.flat,SEEDS,'abcd'):
    data=hist[str(seed)]
    mesh=ax.pcolormesh(xe,ye,np.ma.masked_where(data.T==0,data.T),cmap='Greys',norm=norm,rasterized=True,linewidth=0)
    x=np.linspace(0,1,401)
    ax.plot(x,np.maximum(.5,2*(1-x)),color='#A44339',lw=.9,ls='--')
    ax.axvline(.5,color='#777777',lw=.6,ls=':'); ax.axvline(.7,color='#777777',lw=.6,ls=':')
    extra=posthoc[(posthoc.seed==seed)&(~posthoc.observed_online)]
    ax.scatter(extra.tanimoto,extra.abs_delta_vina,facecolors='none',edgecolors=COLORS[seed],s=23,lw=.75,zorder=4)
    sub=online[online.seed==seed]
    ax.scatter(sub.tanimoto,sub.abs_delta_vina,color=COLORS[seed],marker=MARKERS[seed],s=22,lw=.4,edgecolors='white',zorder=5)
    ax.set(xlim=(0,1),ylim=(0,ymax),xlabel='Tanimoto similarity',ylabel='|Δmean Vina| (kcal/mol)')
    ax.set_xticks([0,.25,.5,.75,1]); ax.set_title('Seed '+str(seed),pad=7);letter(ax,tag)
cbax=fig.add_axes([.90,.16,.018,.68]);cb=fig.colorbar(mesh,cax=cbax);cb.set_label('Molecular pairs',labelpad=6)
handles=[Line2D([],[],color='#A44339',lw=.9,ls='--',label='Code boundary'),
         Line2D([],[],marker='o',color='#555555',ls='',ms=4,label='Observed online, T ≥ 0.5'),
         Line2D([],[],marker='o',color='#555555',markerfacecolor='none',ls='',ms=4,label='Post hoc only, T ≥ 0.5')]
fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.50,1.003),ncol=3,columnspacing=1.,handletextpad=.4)
finish(fig,'FigDAC1_mean_score_landscape')

# Online evidence uses each unordered pair once, across all successful visits including repeats.
fig,axs=plt.subplots(1,2,figsize=(7.2,3.1))
fig.subplots_adjust(left=.095,right=.975,bottom=.20,top=.79,wspace=.40)
for seed in SEEDS:
    sub=trajectory[trajectory.seed==seed]
    axs[0].step(sub.vina_calls,sub['online_sim_ge_05'],where='post',color=COLORS[seed],lw=1.2)
axs[0].set(xlim=(0,4000),ylim=(0,summary.online_sim_ge_05.max()+1),xlabel='Vina launches (both targets)',ylabel='Cumulative pairs (T ≥ 0.5)')
axs[0].set_xticks([0,1000,2000,3000,4000]);axs[0].set_yticks(range(0,int(summary.online_sim_ge_05.max())+2,2));letter(axs[0],'a',-.20)
offsets=[-.18,-.06,.06,.18]
for seed,offset in zip(SEEDS,offsets):
    ss=threshold[(threshold.seed==seed)&(threshold.min_tanimoto.isin([.5,.6,.7,.8]))]
    axs[1].plot(np.arange(4)+offset,ss.online_unique_pairs,color=COLORS[seed],marker=MARKERS[seed],ms=4,lw=.8)
axs[1].set(xticks=np.arange(4),xticklabels=['0.5','0.6','0.7','0.8'],xlim=(-.4,3.4),ylim=(-.3,summary.online_sim_ge_05.max()+1),
           xlabel='Minimum Tanimoto similarity',ylabel='Observed unique pairs')
axs[1].set_yticks(range(0,int(summary.online_sim_ge_05.max())+2,2));letter(axs[1],'b',-.20)
fig.legend(handles=[Line2D([],[],color=COLORS[s],marker=MARKERS[s],label=str(s),ms=4,lw=1) for s in SEEDS],
           title='Seed',title_fontsize=8,loc='upper center',bbox_to_anchor=(.54,1.0),ncol=4,columnspacing=1.8)
finish(fig,'FigDAC2_online_cliff_evidence')


# Target-resolved directions. Positive differences indicate improvement in B.
fig,axs=plt.subplots(2,2,figsize=(7.2,5.8))
fig.subplots_adjust(left=.11,right=.97,bottom=.11,top=.89,wspace=.34,hspace=.46)
bound=math.ceil(float(np.abs(union[['delta_egfr','delta_her2']].to_numpy()).max()))+.3
for ax,seed,tag in zip(axs.flat,SEEDS,'abcd'):
    sub=union[union.seed==seed]
    for mean,face in [(True,COLORS[seed]),(False,'none')]:
        v=sub[sub.mean_cliff==mean]
        ax.scatter(v.delta_egfr,v.delta_her2,s=26,facecolors=face,edgecolors=COLORS[seed],linewidths=.8,zorder=3)
    ax.axhline(0,color='#888888',lw=.6);ax.axvline(0,color='#888888',lw=.6)
    ax.plot([-bound,bound],[bound,-bound],ls=':',color='#888888',lw=.7)
    ax.set(xlim=(-bound,bound),ylim=(-bound,bound),xlabel='EGFR improvement (kcal/mol)',ylabel='HER2 improvement (kcal/mol)')
    ax.set_title('Seed '+str(seed));letter(ax,tag)
fig.legend(handles=[Line2D([],[],marker='o',ls='',color='#555555',label='Mean-score cliff'),
                    Line2D([],[],marker='o',ls='',color='#555555',markerfacecolor='none',label='Target-only candidate')],
           loc='upper center',bbox_to_anchor=(.54,.99),ncol=2)
finish(fig,'FigDAC3_target_resolved_changes')

def svg_path(d):
    """Parse the absolute M/L/Q/C/Z path subset emitted by RDKit."""
    toks=re.findall(r'[A-Za-z]|[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?',d)
    coords=[];codes=[];idx=0;command=None
    nc={'M':2,'L':2,'Q':4,'C':6}
    while idx<len(toks):
        if toks[idx].isalpha(): command=toks[idx];idx+=1
        if command in ['Z','z']:
            coords.append((0,0));codes.append(MplPath.CLOSEPOLY);command=None;continue
        assert command in nc,command
        values=list(map(float,toks[idx:idx+nc[command]]));idx+=nc[command]
        if command=='M': coords.append(tuple(values));codes.append(MplPath.MOVETO);command='L'
        elif command=='L': coords.append(tuple(values));codes.append(MplPath.LINETO)
        elif command=='Q': coords.extend([tuple(values[:2]),tuple(values[2:])]);codes.extend([MplPath.CURVE3]*2)
        elif command=='C': coords.extend([tuple(values[:2]),tuple(values[2:4]),tuple(values[4:])]);codes.extend([MplPath.CURVE4]*3)
    return MplPath(coords,codes)

def structure(ax,path):
    root=ET.parse(path).getroot(); W=420;H=200
    scale=ax.get_position().width*ax.figure.get_figwidth()*72/W
    for item in root:
        tag=item.tag.split('}')[-1]
        style={}
        for attr in item.get('style','').split(';'):
            if ':' in attr:
                k,v=attr.split(':',1);style[k]=v
        style.update({k:v for k,v in item.attrib.items() if k in ['fill','stroke']})
        if tag in ['rect']: continue
        if tag in ['text','tspan']: raise AssertionError('RDKit must emit Times New Roman outlines')
        fill=style.get('fill','black');stroke=style.get('stroke','none')
        width=float(style.get('stroke-width','0').replace('px',''))*scale
        kwargs=dict(facecolor=fill,edgecolor=stroke,linewidth=width,clip_on=False)
        if tag=='path':
            patch=PathPatch(svg_path(item.get('d')),**kwargs)
        elif tag=='ellipse':
            patch=Ellipse((float(item.get('cx')),float(item.get('cy'))),2*float(item.get('rx')),2*float(item.get('ry')),**kwargs)
        elif tag=='polygon':
            vals=[float(x) for x in re.findall(r'[-+]?[\d.]+',item.get('points'))]
            patch=Polygon(np.array(vals).reshape(-1,2),**kwargs)
        else: raise AssertionError('Unknown SVG element '+tag)
        ax.add_patch(patch)
    ax.set(xlim=(0,W),ylim=(H,0));ax.set_aspect('equal');ax.axis('off')

def pair_page(rows,example=False,page=1):
    height=round(2.15*len(rows)+.656,2)
    fig=plt.figure(figsize=(7.2,height))
    top_positions=[(height-.41-i*2.15)/height for i in range(len(rows))]
    for idx,(row,top) in enumerate(zip(rows,top_positions)):
        text=('(%s)  Seed %s' % ('abcd'[idx],row['seed'])) if example else row['pair_id']
        fig.text(.045,top,text,fontsize=9,fontweight='bold',va='bottom')
        metrics='T = %.3f     |Δmean| = %.2f     ACI = %.2f' % (row['tanimoto'],row['abs_delta_vina'],row['ACI'])
        fig.text(.955,top,metrics,fontsize=9,ha='right',va='bottom')
        for member,x in [('a',.045),('b',.535)]:
            ax=fig.add_axes([x,top-1.4104/height,.42,1.353/height])
            structure(ax,OUT/'structures'/(row['pair_id']+'_'+member+'.svg'))
            label='ID %s\nEGFR %.1f     HER2 %.1f' % (row['molecule_id_'+member],row['egfr_'+member],row['her2_'+member])
            fig.text(x+.21,top-1.5744/height,label,ha='center',va='top',fontsize=9)
        if not example and not row['observed_online']:
            fig.text(.5,top-1.5744/height,('Post hoc' if row['mean_cliff'] else 'Target-only'),ha='center',va='top',fontsize=8,color='#555555')
    fig.text(.955,.10/height,'Vina scores: kcal/mol',ha='right',fontsize=7.5)
    return fig

examples=json.loads((DATA/'selected_examples.json').read_text(encoding='utf-8'))
finish(pair_page(examples,example=True),'FigDAC4_representative_pairs')
atlas=PdfPages(OUT/'All_mean_cliff_similarity_ge_0p5_pairs.pdf')
rows=posthoc.to_dict('records')
for start in range(0,len(rows),4):
    page=start//4+1
    finish(pair_page(rows[start:start+4],page=page),'FigSDAC_mean_pairs_%02d'%page,extra_book=atlas,pdf=False)
atlas.close()
rows=union[~union.mean_cliff].to_dict('records')
if rows:
    atlas=PdfPages(OUT/'Additional_target_only_pairs.pdf')
    for start in range(0,len(rows),4):
        finish(pair_page(rows[start:start+4]),'FigSDAC_target_only_pairs_%02d'%(start//4+1),extra_book=atlas,pdf=False)
    atlas.close()
book.close()
(DATA/'figure_quality.json').write_text(json.dumps(quality,indent=2),encoding='utf-8')
print('Created %d figure pages' % len(quality),flush=True)
