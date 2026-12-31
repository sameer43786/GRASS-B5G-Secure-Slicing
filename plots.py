# By: Sameer Ali | Contact: sameer43786@gmail.com
# Run with Python 3, pandas, numpy and matplotlib. Input is the Stage 9 epochs.csv.
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle,Polygon
from matplotlib import font_manager
mpl.rcParams.update({'font.family':'Inter' if 'Inter' in font_manager.get_font_names() else 'DejaVu Sans','font.size':7.3,'pdf.fonttype':42,'svg.fonttype':'path','axes.axisbelow':True})
d=pd.read_csv('inputs/lab.csv')
ink='#172F4A'; slate='#405572'; orange='#BD460C'; teal='#00776D'; grid='#D7E1E9'; purple='#514482'
colors={'Flow95':orange,'Fixed5':purple,'Bound0':teal}
marks={'Flow95':'o','Fixed5':'^','Bound0':'s'}
W=252
def start(height):
 global f,canvas,H
 H=height
 f=plt.figure(figsize=(W/72,H/72))
 canvas=f.add_axes([0,0,1,1],xlim=(0,W),ylim=(0,H))
 canvas.axis('off')
def label(x,y,t,col=ink,size=7.5,bold=True,align='left'):
 canvas.text(x,y,t,color=col,ha=align,va='center',size=size,weight='bold' if bold else 'normal')
# Original line icons in physical point coordinates.
def icon(x,y,k,c):
 def line(seq):
  canvas.plot(*zip(*[(x+i,y+j) for i,j in seq]),lw=.95,color=c,solid_joinstyle='round',solid_capstyle='round')
 def circ(a,b,r):
  canvas.add_patch(Circle((x+a,y+b),r,fill=False,ec=c,lw=.95))
 if k==1:
  line([(0,5.7),(-4.6,4),(-4.4,-.7),(-3,-3.3),(0,-5.7),(3,-3.3),(4.4,-.7),(4.6,4),(0,5.7)])
  line([(0,2.4),(0,-.5)]);line([(0,-2.3),(0,-2.5)])
 elif k==2:
  circ(-1.6,2.6,2.1);line([(-5.6,-4.2),(-5.5,-2.8),(-4,-1.3),(-2.8,-1),(-.4,-1),(1,-1.3),(2.3,-2.8),(2.4,-4.2)])
  line([(2,4.6),(3.3,4),(3.9,2.7),(3.5,1.3),(2.4,.6)]);line([(3.7,-1.2),(5,-1.9),(5.7,-3.2),(5.7,-4.2)])
 else:
  line([(-3,-5),(3,-5)]);line([(0,-5),(0,5)]);line([(-5,3),(5,3)])
  for a in [-4,4]:line([(a,3),(a-2,-1),(a+2,-1),(a,3)]);line([(a-2,-1),(a,-2),(a+2,-1)])
def key(x,y,p,name):
 c=colors[p]
 canvas.plot([x,x+7,x+14],[y]*3,color=c,lw=1.3,ls='--' if p=='Fixed5' else '-',markevery=[1],marker=marks[p],mec=c,mfc='white',ms=3.6,mew=1)
 label(x+17,y,name,c,7.3)
def axes(x,y,w,h):
 a=f.add_axes([x/W,y/H,w/W,h/H])
 for s in a.spines.values():s.set_visible(False)
 a.tick_params(axis='both',length=0,pad=3,colors=slate,labelsize=7)
 a.grid(axis='y',color=grid,lw=.5)
 return a
def write(n):
 for ext in ['pdf','svg','png']:f.savefig('Fig%d.%s'%(n,ext),dpi=600,facecolor='white')
 f.savefig('v%d.png'%n,dpi=220)
 plt.close(f)
# Figure 1. Mean of 39 windows x 3 replicates per second.
start(165)
key(16,157,'Flow95','Flow95');key(84,157,'Bound0','GRASS (Bound0)');key(197,157,'Fixed5','Fixed5')
canvas.axhline(148,color=grid,lw=.6)
canvas.text(6,80,'Mean pair budget (units)',rotation=90,color=ink,fontsize=7.5,va='center',ha='center')
label(137,6,'Epoch (s)',ink,7.5,False,'center')
for x,arm,title,k in [(26,'base','Coordinated attack',1),(143,'burst','Legitimate burst',2)]:
 icon(x+9,138,k,orange if k==1 else teal);label(x+19,138,title,ink,8)
 a=axes(x,25,106,102)
 a.set(xlim=(11.65,23.55),ylim=(4.72,7.98),xticks=[12,15,18,21,23],yticks=[5,6,7])
 a.axvspan(19.5,23.55,color='#EBF1F6',lw=0,zorder=-1)
 for p in ['Fixed5','Flow95','Bound0']:
  t=d[(d.arm==arm)&(d.policy==p)].groupby('second').pair_cap
  assert t.size().eq(117).all() and len(t)==12
  v=t.mean(); c=colors[p]
  a.plot(v.index,v,color=c,lw=1.4,ls='--' if p=='Fixed5' else '-',marker=marks[p],markevery=[1,3,5,7,9,11],mfc='white',mec=c,ms=3,mew=.85)
  if p!='Fixed5':a.text(23.3,v.iloc[-1]+.14,'%.2f'%v.iloc[-1],ha='right',color=c,weight='bold',size=7.2)
write(1)
# Figure 2. Equal unit loss relative to Bound0, using primary epochs only.
u=d[d.arm.isin(['base','burst'])&d.second.between(12,19)].copy()
u['loss']=u.hits+u.demand-u.legit
g=u.groupby(['arm','policy']).loss.sum().unstack()
assert u.groupby(['arm','policy']).size().eq(936).all()
start(158)
icon(9,148,3,ink);label(20,148,'Loss relative to GRASS (Bound0)',ink,8.5)
key(41,132,'Flow95','Flow95 − Bound0');key(149,132,'Fixed5','Fixed5 − Bound0')
a=axes(33,26,213,96)
a.set(xlim=(0,100),ylim=(-1.08,1.48),xticks=np.arange(0,101,20),yticks=[-1,-.5,0,.5,1])
a.set_ylabel('Excess loss (units/epoch)',color=ink,labelpad=3)
label(139,6,'Attack share of event epochs (%)',ink,7.5,False,'center')
a.axhline(0,color=slate,lw=.78)
cuts=[]
for p in ['Fixed5','Flow95']:
 c=colors[p]; v=g[p]-g.Bound0
 cut=100*v.burst/(v.burst-v.base);cuts.append(cut)
 a.plot([0,100],[v.burst/936,v.base/936],color=c,lw=1.5,ls='--' if p=='Fixed5' else '-')
 a.plot(cut,0,marker=marks[p],mec=c,mfc='white',ms=4.2,mew=1.1)
 a.annotate('%.2f%%'%cut,(cut,.11),xytext=(cut+(-10 if p=='Fixed5' else 10),1.12),ha='center',color=c,weight='bold',fontsize=7.4,arrowprops=dict(arrowstyle='-',lw=.85,color=c,connectionstyle='angle,angleA=0,angleB=90,rad=2'))
a.axvspan(*cuts,color='#D3EDE9',lw=0,zorder=-1)
print(cuts)
write(2)
