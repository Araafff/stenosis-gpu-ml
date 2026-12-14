"""Essential PNG figures from geometry or saved pilot data only."""
import argparse,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from common import ROOT,CONFIG,H,read_csv,wall_geometry
from compare import case_dir
from parula import parula_colormap

plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],'font.size':10,'axes.grid':False,'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white'})


def save(fig,name):
    from PIL import Image
    path=ROOT/f'figures/{name}.png';path.parent.mkdir(exist_ok=True)
    fig.savefig(path,dpi=300,facecolor='white');plt.close(fig)
    with Image.open(path) as im:assert all(abs(value-300)<.01 for value in im.info['dpi'])
    print('PNG:',path)


def geometry():
    x=np.linspace(0,20*H,2001);bottom=wall_geometry(x,'bottom')[0];top=wall_geometry(x,'top')[0]
    fig,ax=plt.subplots(figsize=(12,2.75),layout='constrained')
    ax.fill_between(x*1000,bottom*1000,top*1000,color='#e9eef3')
    ax.plot(x*1000,bottom*1000,color='black',lw=1);ax.plot(x*1000,top*1000,color='black',lw=1)
    for lo,hi,color,label in [(4,5,'#d8e9c7','Upstream reference'),(9,14,'#f8dfbc','Downstream comparison')]:
        ax.axvspan(lo*H*1000,hi*H*1000,color=color,alpha=.8,label=label)
    for section in (5,14):ax.axvline(section*H*1000,color='#555555',ls='--',lw=.8)
    ax.annotate('',xy=(3,0),xytext=(3,3),arrowprops={'arrowstyle':'<->','lw':.8});ax.text(3.5,1.5,'H = 3 mm',va='center',fontsize=9)
    throat=7.5*H*1000;ax.annotate('',xy=(throat,.6),xytext=(throat,2.4),arrowprops={'arrowstyle':'<->','lw':.8})
    ax.text(throat+1,1.5,'0.6H',va='center',fontsize=9)
    ax.set_xlim(0,60);ax.set_ylim(-.3,3.3);ax.set_aspect('equal',adjustable='box');ax.set_xlabel('x (mm)');ax.set_ylabel('y (mm)')
    ax.set_title('Symmetric 40% height stenosis; pressure sections at x/H = 5 and 14',fontsize=11)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.65),ncol=2,frameon=False,fontsize=9);ax.grid(False,which='both')
    save(fig,'stenosis_geometry')


def plots():
    geometry()
    fig,axs=plt.subplots(2,1,figsize=(12,4.5),layout='constrained')
    cmap=parula_colormap()
    for ax,model in zip(axs,('Newtonian','CY')):
        raw=read_csv(case_dir('stenosis',model,200)/'raw_field.csv').sort_values(['y_m','x_m'])
        x=np.sort(raw.x_m.unique())*1000;y=np.sort(raw.y_m.unique())*1000;shape=(len(y),len(x))
        values=np.hypot(raw.ux_m_per_s.to_numpy(),raw.uy_m_per_s.to_numpy()).reshape(shape)
        mask=~raw.material.isin([1,3,4]).to_numpy().reshape(shape)
        mesh=ax.pcolormesh(x,y,np.ma.array(values,mask=mask),shading='nearest',norm=Normalize(0,float(values.max())),cmap=cmap,rasterized=True,antialiased=False)
        ax.set_aspect('equal',adjustable='box');ax.set_xlim(x[0],x[-1]);ax.set_ylim(0,H*1000)
        label='Carreau–Yasuda' if model=='CY' else model
        ax.set_xlabel('x (mm)');ax.set_ylabel('y (mm)');ax.set_title(f'{label} — velocity magnitude, N200',fontsize=11);ax.grid(False,which='both')
        bar=fig.colorbar(mesh,ax=ax,orientation='vertical',fraction=.035,pad=.02);bar.set_label('Speed (m/s)')
    fig.supxlabel('Separate physical velocity colour scales; all saved fluid values retained.',fontsize=9)
    save(fig,'paired_velocity_contours')
    comparison=read_csv(ROOT/'results/comparisons/stenosis_N200_wall_comparison.csv')
    fig,axs=plt.subplots(2,2,figsize=(11,5.8),layout='constrained')
    for row,wall in enumerate(('bottom','top')):
        data=comparison.loc[comparison.wall==wall]
        for col,quantity in enumerate(('signed_WSS_Pa','WSS_magnitude_Pa')):
            ax=axs[row,col]
            for model,color,style in [('Newtonian','#0072b2','-'),('CY','#d55e00','--')]:
                ax.plot(data.x_m/H,data[f'{model}_{quantity}'],color=color,ls=style,lw=1.3,label='Carreau–Yasuda' if model=='CY' else model)
            if col==0:ax.axhline(0,color='#888888',lw=.7)
            ax.set_title(f'{wall.capitalize()} wall — '+('signed WSS' if col==0 else 'WSS magnitude'),fontsize=10)
            ax.set_xlabel('x/H');ax.set_ylabel('WSS (Pa)');ax.grid(False,which='both')
            if row==0 and col==0:ax.legend(frameon=False,fontsize=9)
    save(fig,'both_wall_WSS_comparison')
    grid=read_csv(ROOT/'results/grid_sensitivity.csv')
    fig,axs=plt.subplots(1,3,figsize=(12,3.7),layout='constrained')
    for model,color in [('Newtonian','#0072b2'),('CY','#d55e00')]:
        data=grid.loc[grid.model==model].sort_values('N')
        axs[0].plot(data.N,data.pressure_drop_Pa,'o-',color=color,label=model)
        axs[1].plot(data.N,100*data.WSS_relative_L2_difference_from_N200,'o-',color=color,label=model)
    data=grid.loc[grid.model=='Newtonian'].sort_values('N');axs[2].plot(data.N,data.E_percent,'o-',color='#009e73')
    for ax,title,ylabel in zip(axs,('Section pressure drop','Signed WSS profile sensitivity','Model difference E'),('Pressure drop (Pa)','Difference from N200 (%)','E (%)')):
        ax.set_title(title,fontsize=10);ax.set_xlabel('N across original H');ax.set_ylabel(ylabel);ax.set_xticks(CONFIG['resolutions']);ax.grid(False,which='both')
    axs[0].legend(frameon=False,fontsize=9)
    save(fig,'grid_sensitivity')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--geometry-only',action='store_true');args=parser.parse_args()
    geometry() if args.geometry_only else plots()
