"""PNG-only sensitivity figures, read from saved comparison tables."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from common import ROOT,read_csv,H
plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],'font.size':10,'axes.grid':False,'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white'})


def plots(run,include_domain=False):
    run=Path(run);dest=ROOT/'figures'/run.name;dest.mkdir(exist_ok=True)
    def save(fig,name):
        for ax in fig.axes:ax.grid(False,which='both')
        p=dest/(name+'.png');fig.savefig(p,dpi=300);plt.close(fig)
        with Image.open(p) as im:assert all(abs(x-300)<.01 for x in im.info['dpi'])
    grid=read_csv(run/'grid_sensitivity.csv');fig,axes=plt.subplots(1,3,figsize=(12,3.8),layout='constrained')
    for model,color in [('Newtonian','#0072b2'),('CY','#d55e00')]:
        d=grid[grid.model==model].sort_values('N')
        axes[0].plot(d.N,d.pressure_drop_Pa,'o-',color=color,label=model)
        axes[1].plot(d.N,100*d.WSS_relative_L2_difference_from_N200,'o-',color=color,label=model)
    d=grid[grid.model=='Newtonian'].sort_values('N');axes[2].plot(d.N,d.E_percent,'o-',color='#009e73')
    for ax,title,label in zip(axes,('Section pressure drop','Signed WSS grid sensitivity','Normalized model difference'),('Pressure drop (Pa)','Difference from N200 (%)','E (%)')):
        ax.set_title(title);ax.set_xlabel('N across H');ax.set_ylabel(label);ax.set_xticks([50,100,200])
    axes[0].legend(frameon=False);save(fig,'grid_sensitivity')
    if include_domain:
        fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
        for ax,wall in zip(axes,('bottom','top')):
            for model,color in [('Newtonian','#0072b2'),('CY','#d55e00')]:
                for kind,style in [('base','-'),('extended','--')]:
                    d=read_csv(run/kind/model/'N200/wall_data.csv');d=d[d.wall==wall]
                    ax.plot(d.x_m/H,d.signed_WSS_Pa,color=color,ls=style,label=model+' '+kind)
            ax.set_title(wall.capitalize()+' wall, N200');ax.set_xlabel('World coordinate x/H');ax.set_ylabel('Signed WSS (Pa)')
        axes[0].legend(frameon=False,fontsize=8);save(fig,'N200_domain_wall_stress')
    return str(dest)
