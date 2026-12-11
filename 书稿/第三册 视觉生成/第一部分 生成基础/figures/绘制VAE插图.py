from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

OUT=Path(__file__).resolve().parent
font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams.update({'font.family':font.get_name(),'font.size':11,'axes.spines.top':False,
 'axes.spines.right':False,'axes.labelcolor':'#344359','text.color':'#223047',
 'axes.edgecolor':'#9ba9bc','xtick.color':'#65748b','ytick.color':'#65748b',
 'figure.facecolor':'white','axes.facecolor':'white','svg.fonttype':'path'})
BLUE='#2e6aaf';ORANGE='#c96832';GREEN='#358b7c';INK='#25364b'
def normal(x,mean,var):return np.exp(-.5*(x-mean)**2/var)/np.sqrt(2*np.pi*var)
def save(fig,name):
 fig.savefig(OUT/(name+'.svg'),bbox_inches='tight')
 fig.savefig(OUT/(name+'.png'),bbox_inches='tight',dpi=180)
 plt.close(fig)

fig,axes=plt.subplots(1,2,figsize=(11.8,3.8),gridspec_kw={'width_ratios':[1,2.2]})
weights=np.array([.25,.45,.30]);means=np.array([-2.5,0.,2.2]);variance=np.array([.36,.64,.25])
colors=[BLUE,GREEN,ORANGE]
axes[0].bar([1,2,3],weights,color=colors,width=.55)
axes[0].set(xticks=[1,2,3],xlabel='类别 $z$',ylabel='先验概率 $p(z)$',ylim=(0,.55))
axes[0].set_title('先选择一个分量',loc='left',pad=17,fontweight='bold')
x=np.linspace(-5,4.5,900);total=np.zeros_like(x)
for k in range(3):
 y=weights[k]*normal(x,means[k],variance[k]);total+=y
 axes[1].plot(x,y,color=colors[k],ls='--',lw=1.7,label=fr'$p(z={k+1})p(x\mid z={k+1})$')
axes[1].plot(x,total,color=INK,lw=2.5,label='$p(x)$：所有分量相加')
axes[1].set(xlabel='观测值 $x$',ylabel='密度',xlim=(-5,4.5))
axes[1].set_title('边缘化得到数据分布',loc='left',pad=17,fontweight='bold')
axes[1].legend(frameon=False,fontsize=9.2)
fig.tight_layout(w_pad=3)
save(fig,'ch03-mixture')

fig,ax=plt.subplots(figsize=(10.3,4.6))
b=np.linspace(-1.4,2.3,800);tau2=.36;obs=1.2;v=tau2/(1+tau2)
true=-.5*(np.log(2*np.pi*(1+tau2))+(obs-b)**2/(1+tau2))
ax.plot(b,true,color=INK,lw=3,label='真实对数似然')
for mean,color,name in [(-.3,BLUE,'A'),(.6,GREEN,'B'),(1.5,ORANGE,'C')]:
 elbo=-.5*(np.log(2*np.pi*tau2)+((obs-b-mean)**2+v)/tau2)-.5*(mean**2+v-1-np.log(v))
 ax.plot(b,elbo,color=color,lw=2,label=f'固定辅助分布 $q_{name}$ 的ELBO')
ax.set(xlabel='生成模型参数 $b$',ylabel='对数似然 / ELBO',ylim=(-7.7,-.7),xlim=(-1.4,2.3))
ax.set_title('同一个生成模型，可以对应不同松紧的下界',loc='left',pad=18,fontweight='bold')
ax.legend(frameon=False,loc='lower right',fontsize=10.2)
ax.grid(axis='y',alpha=.12)
fig.tight_layout()
save(fig,'ch03-elbo')

fig,axes=plt.subplots(1,2,figsize=(11.8,4.))
z=np.linspace(-2.8,2.8,1800);prior=normal(z,0,1);likelihood=normal(1,z*z,.25**2)
product=prior*likelihood;posterior=product/np.trapezoid(product,z)
axes[0].plot(z,prior/prior.max(),color=BLUE,lw=2,label='先验（峰值归一）')
axes[0].plot(z,likelihood/likelihood.max(),color=ORANGE,lw=2,label='似然（峰值归一）')
axes[0].set(xlabel='latent $z$',ylabel='相对高度',xlim=(-2.8,2.8))
axes[0].set_title('同一个观测可以由不同latent解释',loc='left',pad=16,fontweight='bold')
axes[0].legend(frameon=False,fontsize=9.5)
axes[1].plot(z,posterior,color=ORANGE,lw=2.5,label='真实后验 $p(z\mid x)$')
axes[1].plot(z,normal(z,.95,.12**2),color=BLUE,lw=2,ls='--',label='单高斯近似 $q(z\mid x)$')
axes[1].set(xlabel='latent $z$',ylabel='密度',xlim=(-2.8,2.8))
axes[1].set_title('后验复杂度与近似分布的限制',loc='left',pad=16,fontweight='bold')
axes[1].legend(frameon=False,fontsize=9.5)
fig.tight_layout(w_pad=3)
save(fig,'ch03-posterior')

from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
fig,ax=plt.subplots(figsize=(15.3,6.3))
ax.set(xlim=(0,16),ylim=(0,6.5));ax.axis('off')
def box(x,y,width,label,color='#edf3fb',height=.9):
 ax.add_patch(FancyBboxPatch((x,y),width,height,boxstyle='round,pad=0.04,rounding_size=.09',facecolor=color,edgecolor='#ccdae9',lw=1))
 ax.text(x+width/2,y+height/2,label,ha='center',va='center',fontsize=11)
def arrow(start,end,color=BLUE,style='-'):
 ax.add_patch(FancyArrowPatch(start,end,arrowstyle='-|>',mutation_scale=13,color=color,lw=1.5,linestyle=style))
ax.text(.4,6.05,'生成：从先验出发，使用解码器',fontsize=15,fontweight='bold')
for x,w,label in [(.4,2.5,'先验 $p(z)$'),(3.7,1.7,'latent $z$'),(6.3,3.,'解码器 $f_\\theta$'),(10.2,5.3,'图像分布 $p_\\theta(x\\mid z)$')]:
 box(x,4.8,w,label)
for a,b in [(2.9,3.7),(5.4,6.3),(9.3,10.2)]:arrow((a,5.25),(b,5.25))
ax.text(.4,3.85,'训练：增加编码器，计算似然下界',fontsize=15,fontweight='bold')
nodes=[(.4,1.5,'图像 $x$'),(2.6,2.,'编码器 $E_\\phi$'),(5.3,1.9,'$\\mu,\\ell$'),(8.,2.5,'$z=\\mu+e^{\\ell/2}\\epsilon$'),(11.2,2.1,'解码器 $f_\\theta$'),(14.,1.5,'均值图 $\\hat{x}$')]
for x,w,label in nodes:box(x,2.15,w,label,'#edf6f2')
for a,b in [(1.9,2.6),(4.6,5.3),(7.2,8.),(10.5,11.2),(13.3,14.)]:arrow((a,2.6),(b,2.6))
box(8.,3.4,2.5,'$\\epsilon\\sim\\mathcal{N}(0,I)$',height=.55,color='#f7f2e9')
arrow((9.25,3.4),(9.25,3.05),ORANGE)
ax.plot([14.75,14.75,3.6],[2.1,1.5,1.5],color=ORANGE,ls='--',lw=1.5)
arrow((3.6,1.5),(3.6,2.1),ORANGE,style='--')
ax.text(9.,1.13,'重建梯度通过解码器和重参数化返回编码器',ha='center',fontsize=11,color=ORANGE)
ax.text(.4,.35,'目标：重建项衡量图像解释效果，KL项从后验参数计算；两组网络参数共同更新。',fontsize=12,color='#526479')
fig.tight_layout(pad=.6)
save(fig,'ch03-architecture')

(OUT/'第3章插图说明.md').write_text('''# 第3章插图

本组图由配套脚本计算并原创绘制，未复制参考书插图。SVG为矢量稿，PNG为预览。

- `ch03-mixture`：三分量高斯混合，展示离散latent的边缘化。权重为0.25、0.45、0.30。
- `ch03-elbo`：可解析的线性高斯模型，z服从标准高斯，x|z服从N(z+b, 0.36)，固定观测x=1.2。各q的方差为0.36/1.36，均值分别为-0.3、0.6、1.5。曲线由解析似然与ELBO计算。
- `ch03-posterior`：z服从标准高斯，x|z服从N(z², 0.25²)，固定观测x=1。真实后验用一维积分归一化，单高斯仅用来示意分布族的表达限制，并非声称其参数为精确最优解。
- `ch03-architecture`：区分先验采样生成与使用编码器的训练路径，标出重参数化及重建梯度。
''')
print(OUT)
