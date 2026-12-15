from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Polygon,Rectangle,FancyArrowPatch

OUT=Path(__file__).resolve().parent
font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams.update({'font.family':font.get_name(),'font.size':13,
 'svg.fonttype':'path','mathtext.fontset':'dejavusans',
 'text.color':'#26364b','figure.facecolor':'white'})
INK='#26364b';GRAY='#92a0b1';BLUE='#356eaa';RED='#c75f3e';LIGHT='#d6e1ee'

fig,(space,pixels)=plt.subplots(1,2,figsize=(13.8,5.25),gridspec_kw={'width_ratios':[1.32,1]})
fig.subplots_adjust(left=.035,right=.985,top=.88,bottom=.07,wspace=.11)

def arrow(ax,start,end,color=INK,both=False,lw=1.5):
    ax.add_patch(FancyArrowPatch(start,end,arrowstyle='<->' if both else '-|>',
        mutation_scale=13,linewidth=lw,color=color,shrinkA=0,shrinkB=0))

# Oblique view: the optical axis actually meets the image plane at C.
space.set(xlim=(-.65,9.1),ylim=(-3.45,3.05));space.axis('off')
space.set_title('焦距与主点',loc='left',fontsize=16,fontweight='bold',pad=10)
f=5.5
ex=np.array([.85,.35]);ey=np.array([0.,-.9]);center=np.array([f,0.])
xmin,xmax=-1.8,2.8;ymin,ymax=-1.5,1.9
def image_point(x,y):return center+x*ex+y*ey
A=image_point(xmin,ymin);B=image_point(xmax,ymin)
C=image_point(xmax,ymax);D=image_point(xmin,ymax)
space.add_patch(Polygon([A,B,C,D],closed=True,facecolor='#f0f5fb',edgecolor=BLUE,lw=1.7))
for fraction in [.25,.5,.75]:
    x=xmin+fraction*(xmax-xmin);p=image_point(x,ymin);q=image_point(x,ymax)
    space.plot([p[0],q[0]],[p[1],q[1]],color=LIGHT,lw=.7)
    y=ymin+fraction*(ymax-ymin);p=image_point(xmin,y);q=image_point(xmax,y)
    space.plot([p[0],q[0]],[p[1],q[1]],color=LIGHT,lw=.7)
space.plot([f,8.65],[0,0],color=RED,lw=1.5,ls=(0,(4,4)))
arrow(space,(0,0),(f,0),RED,lw=2.2)
space.scatter([0],[0],s=65,color=INK,zorder=5)
space.text(-.05,.32,'投影中心 O',ha='left',fontsize=12.5)
space.text(2.0,.20,'光轴',color=RED,fontsize=13)
space.scatter([f],[0],s=155,color=RED,zorder=6,edgecolors='white',linewidths=1.5)
space.text(f+.23,-.40,'主点 C',color=RED,fontsize=14,fontweight='bold')
space.text((A[0]+B[0])/2,2.73,'成像平面',ha='center',fontsize=13,color=BLUE)
space.plot([f-.23,f-.23,f],[0,.23,.23],color=RED,lw=1.1)
for x,start_y in [(0,-.18),(f,-.55)]:space.plot([x,x],[start_y,-2.99],color=GRAY,lw=.9,ls=(0,(3,4)),zorder=1)
arrow(space,(0,-2.96),(f,-2.96),BLUE,both=True,lw=1.6)
space.text(f/2,-3.12,'焦距 $f$',ha='center',va='top',fontsize=15,color=BLUE)

# Frontal view of the same plane. Only the origin and principal point remain.
pixels.set(xlim=(-112,740),ylim=(565,-90));pixels.axis('off')
pixels.set_title('主点坐标',loc='left',fontsize=16,fontweight='bold',pad=10)
w,h=640,480;cx=-xmin/(xmax-xmin)*w;cy=-ymin/(ymax-ymin)*h
pixels.add_patch(Rectangle((0,0),w,h,facecolor='#f0f5fb',edgecolor=BLUE,lw=1.5))
arrow(pixels,(0,0),(706,0),INK)
arrow(pixels,(0,0),(0,533),INK)
pixels.text(714,0,'u',va='center',fontsize=14)
pixels.text(0,548,'v',ha='center',fontsize=14)
pixels.scatter([0],[0],s=35,c=INK,zorder=5)
pixels.text(12,32,'(0, 0)',fontsize=12)
pixels.plot([cx,cx],[0,cy],color=RED,lw=1.2,ls=(0,(4,4)))
pixels.plot([0,cx],[cy,cy],color=RED,lw=1.2,ls=(0,(4,4)))
pixels.scatter([cx],[cy],s=155,c=RED,zorder=5,edgecolors='white',linewidths=1.5)
pixels.text(cx+23,cy+20,'主点 C',fontsize=14,fontweight='bold',color=RED)
pixels.text(cx+23,cy+65,'$(c_x,c_y)$',fontsize=16,color=RED)
arrow(pixels,(0,-40),(cx,-40),BLUE,both=True,lw=1.6)
pixels.text(cx/2,-55,'$c_x$',ha='center',va='bottom',fontsize=17,color=BLUE)
pixels.plot([cx,cx],[-50,0],color=GRAY,lw=.8)
arrow(pixels,(-46,0),(-46,cy),BLUE,both=True,lw=1.6)
pixels.text(-63,cy/2,'$c_y$',ha='right',va='center',fontsize=17,color=BLUE)
pixels.plot([-57,0],[cy,cy],color=GRAY,lw=.8)

for extension in ['svg','png']:
    fig.savefig(OUT/f'ch17-camera-intrinsics.{extension}',dpi=190)
plt.close(fig)
