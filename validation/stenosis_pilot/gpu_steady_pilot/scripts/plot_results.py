"""Three PNG-only figures, read exclusively from saved N50 outputs."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from common import ROOT,H,CONFIG,read_csv
from parula import parula_colormap
plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],'font.size':10,'axes.grid':False,'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white'})


def plots(run):
    run=Path(run).resolve();dest=ROOT/'figures'/run.name;dest.mkdir(exist_ok=True)
    def save(fig,name):
        for ax in fig.axes:ax.grid(False,which='both')
        path=dest/(name+'.png');fig.savefig(path,dpi=300,facecolor='white');plt.close(fig)
        with Image.open(path) as im:
            if not all(abs(x-300)<.01 for x in im.info['dpi']):raise ValueError('PNG resolution is not300dpi')
        print('PNG:',path)
    fig,axes=plt.subplots(2,1,figsize=(12,4.4),layout='constrained')
    for ax,model in zip(axes,('Newtonian','CY')):
        f=read_csv(run/model/'raw_field.csv').sort_values(['y_m','x_m'])
        xs=np.sort(f.x_m.unique())*1000;ys=np.sort(f.y_m.unique())*1000;shape=(len(ys),len(xs))
        z=np.hypot(f.ux_m_per_s,f.uy_m_per_s).to_numpy().reshape(shape)
        mask=~f.material.isin([1,3,4]).to_numpy().reshape(shape)
        mesh=ax.pcolormesh(xs,ys,np.ma.array(z,mask=mask),shading='nearest',cmap=parula_colormap(),vmin=0,vmax=float(z[~mask].max()),antialiased=False)
        ax.set_aspect('equal',adjustable='box');ax.set_xlim(0,60);ax.set_ylim(0,3)
        ax.set_xlabel('x (mm)');ax.set_ylabel('y (mm)');ax.set_title(('Carreau–Yasuda' if model=='CY' else model)+' — speed, N50 steady pilot')
        fig.colorbar(mesh,ax=ax,fraction=.025,pad=.02,label='Speed (m/s)')
    fig.supxlabel('Separate velocity scales; grid sensitivity pending.',fontsize=9);save(fig,'N50_velocity_contours')
    f=read_csv(run/'comparisons/N50_wall_comparison.csv');fig,axes=plt.subplots(2,2,figsize=(11,5.5),layout='constrained')
    for row,wall in enumerate(('bottom','top')):
        d=f[f.wall==wall]
        for col,key in enumerate(('signed_WSS_Pa','WSS_magnitude_Pa')):
            ax=axes[row,col]
            for model,color,style in [('Newtonian','#0072b2','-'),('CY','#d55e00','--')]:
                ax.plot(d.x_m/H,d[model+'_'+key],color=color,ls=style,lw=1.4,label='Carreau–Yasuda' if model=='CY' else model)
            ax.set_title(wall.capitalize()+' wall — '+('signed WSS' if col==0 else 'WSS magnitude'));ax.set_xlabel('x/H');ax.set_ylabel('WSS (Pa)')
            if col==0:ax.axhline(0,color='.6',lw=.7)
    axes[0,0].legend(frameon=False);save(fig,'N50_wall_stress')
    fig,axes=plt.subplots(2,2,figsize=(10,6),layout='constrained')
    for model,color,style in [('Newtonian','#0072b2','-'),('CY','#d55e00','--')]:
        d=read_csv(run/model/'convergence_history.csv')
        for ax,key,label in zip(axes.flat,('velocity_relative_L2_change','viscosity_relative_L2_change','pressure_drop_relative_change','WSS_relative_L2_change'),('Velocity change','Viscosity change','Pressure-drop change','WSS change')):
            y=d[key].to_numpy();use=y>0
            ax.semilogy(d.time_s.to_numpy()[use],y[use],color=color,ls=style,label=model);ax.set_title(label);ax.set_xlabel('Physical time (s)');ax.set_ylabel('Relative change')
    for ax,limit in zip(axes.flat,(CONFIG['velocity_relative_L2_tolerance'],CONFIG['viscosity_relative_L2_tolerance'],CONFIG['pressure_drop_relative_tolerance'],CONFIG['wss_relative_L2_tolerance'])):ax.axhline(limit,color='.4',ls=':',lw=1)
    axes[0,0].legend(frameon=False);save(fig,'N50_convergence')
    return str(dest)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run_directory');args=p.parse_args();plots(args.run_directory)
