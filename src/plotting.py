import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import FIG
BLUE, ORANGE, AQUA, GREY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#b8b8b8", "#191919", "#666666"
SEQ = ["#cce3fd","#9dc8f7","#6aabf1","#338ced","#2370cd","#1757ac","#0e3d7e"]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9.5,"axes.titlesize":11.5,"axes.titleweight":"bold","axes.titlelocation":"left","axes.labelcolor":INK2,
 "axes.edgecolor":"#cfcfcf","axes.spines.top":False,"axes.spines.right":False,"xtick.color":INK2,"ytick.color":INK2,"text.color":INK,"axes.grid":True,"grid.color":"#ececec",
 "grid.linewidth":.7,"axes.axisbelow":True,"figure.dpi":110,"savefig.dpi":160,"savefig.bbox":"tight","lines.linewidth":2,"legend.frameon":False,"axes.titlepad":10})
def save(fig, name, source):
    fig.text(0.005, -0.32/fig.get_figheight()+0.02, "Source: "+source, fontsize=7.5, color=INK2, ha="left", va="top"); fig.savefig(FIG/f"{name}.png"); plt.close(fig)
S_SBA="SBA National data (Li, Mickel & Taylor 2018)"; S_US="American bankruptcy dataset (Lombardo et al. 2022); listed firms, not MSMEs"
S_PL="Polish companies bankruptcy data (UCI 365)"; S_RT="Online Retail II (UCI 502)"; S_RCT="Seven microcredit RCTs (Meager 2019; original trial authors)"
