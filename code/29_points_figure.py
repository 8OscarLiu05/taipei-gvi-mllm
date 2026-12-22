"""图 4 观测点判断示例：同一张图上人工、两个分割模型与四个多模态大模型对 96 个观测点的判断。
选图规则：白天常规、人工乔灌木占比 15%～35% 的图片中，六种方法的 F1 与总体结果（T29）平方距离最小的一张。
先运行 28_points_analysis.py。用法: python code/29_points_figure.py"""
import numpy as np, pandas as pd
from PIL import Image
from matplotlib.lines import Line2D
from fig_style import *
q = pd.read_csv(ROOT / "results/points_merged.csv"); x = pd.read_csv(ROOT / "results/analysis_gt.csv").set_index("uuid")
METH = ["Mask2Former", "SegFormer-B5"] + [MODEL_NAME[k] for k in MODEL_KEYS]
def f1(d, m):
    p, t = d[m] == 1, d.ref == 1
    return 2 * (p & t).sum() / max(1, p.sum() + t.sum())
F = pd.DataFrame({u: {m: f1(d, m) for m in METH} for u, d in q.groupby("uuid")}).T
c = F[[x.stratum[u] == "白天常规" and 15 <= x.gt_ts[u] <= 35 for u in F.index]]
A = pd.read_csv(ROOT / "results/tables/T29_points_accuracy.csv"); A = A[A.样本 == "全部"].set_index("方法").F1
u = ((c - A[METH]) ** 2).sum(axis=1).idxmin()                    # 六种方法的 F1 与总体结果最接近
print("示例图", u, x.stratum[u], "人工", round(x.gt_ts[u], 1), "候选", len(c)); print(F.loc[u].round(3).to_dict())
im = Image.open(ROOT / f"images/{u}.jpg").convert("RGB"); W, H = im.size; d = q[q.uuid == u]
X = (d.i % 24 + .5) * W / 24; Y = (d.i // 24 + .5) * H / 16; t = d.ref == 1
OKC, FPC, FNC = "#FFD400", "#E6007E", "#00D5FF"
fig, axs = plt.subplots(2, 3, figsize=(DOUBLE, DOUBLE / 3 * H / W * 2 + 1.5 * CM)); fig.subplots_adjust(wspace=.04, hspace=.2, left=0, right=1, top=.94, bottom=.07)
for a, m, l in zip(axs.ravel(), METH, "abcdef"):
    a.imshow(im, alpha=.8); a.axis("off"); p = d[m] == 1
    for s, col, mk in [(p & t, OKC, "o"), (p & ~t, FPC, "X"), (~p & t, FNC, "s")]:
        a.scatter(X[s], Y[s], s=11, c=col, marker=mk, edgecolors="black", linewidths=.4, zorder=3)
    a.set_title(f"({l}) {m}，F1={F.loc[u, m]:.2f}", fontsize=FS, pad=3)
fig.legend(handles=[Line2D([], [], marker=m, ls="", mfc=c_, mec="black", mew=.4, ms=4.5, label=s) for m, c_, s in
           [("o", OKC, "判断正确的植被点"), ("X", FPC, "误判为植被"), ("s", FNC, "漏判的植被点")]], loc="lower center", ncol=3, frameon=False, handletextpad=.2)
save(fig, "fig4_points")
