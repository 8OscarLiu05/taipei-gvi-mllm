"""论文图 2—7（按正文首次出现顺序编号；图 1 见 11a_fig1_framework.py，图 8 案例图见 18_case_figure.py）。
样式见 fig_style.py（字体、配色、尺寸、版式检查与 PNG/PDF/TIFF 导出），地图要素见 fig_basemap.py。
图 2 研究区与样本；图 3 散点（六边形分箱）与 Bland–Altman；图 4 成本与一致性；
图 5 重复调用稳定性（经验累积分布）；图 6 分组偏差热力图；图 7 50 m 网格地图。
每幅图保存前都做包围盒检测，文字重叠、越界或压到其他子图时报错。"""
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Polygon, FancyArrowPatch
from matplotlib.collections import PatchCollection
from matplotlib.colors import TwoSlopeNorm, Normalize, LogNorm
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox
from statsmodels.nonparametric.smoothers_lowess import lowess
from fig_style import *
from fig_basemap import merc, basemap, lonlat_ticks, scalebar, north_arrow, osm_credit
from analysis_common import load_sample, load_calls

T = ROOT / "results/tables"
s = pd.read_csv(ROOT / "results/analysis_wide.csv")
T2 = pd.read_csv(T / "T2_agreement.csv"); T2 = T2[T2.对照口径.str.startswith("乔灌木")].set_index("模型")
T3b = pd.read_csv(T / "T3b_stability_common.csv").set_index("模型")
T6 = pd.read_csv(T / "T6_cost.csv").set_index("模型")
T15 = pd.read_csv(T / "T15_bias_cells_ci.csv")
ks = MODEL_KEYS
LETTERS = "abcdefghij"
LW_LINE = 0.75   # 连接线与数据线的最小线宽（pt）

# 图 1 研究框架由 11a_fig1_framework.py 单独绘制（分模块框架图），本脚本只绘制图 2—7。

# =====================================================================
# 图 2 研究区与样本
# =====================================================================
X, Y = merc(s.lon, s.lat)
pad = 120
xlim = (X.min() - pad, X.max() + pad); ylim = (Y.min() - pad, Y.max() + pad)
fig = plt.figure(figsize=(DOUBLE, 8.6 * CM))
gs = fig.add_gridspec(1, 2, width_ratios=[1.45, 1], wspace=0.35)
a = fig.add_subplot(gs[0]); b = fig.add_subplot(gs[1])
basemap(a, xlim, ylim)
for g in STRATA:
    m = s.stratum == g
    a.scatter(X[m], Y[m], s=2.2, color=STRATA_COLOR[g], lw=0, alpha=0.9, zorder=3, label=g)
lonlat_ticks(a, step=0.01); scalebar(a, 500, loc=(0.06, 0.05)); north_arrow(a, loc=(0.92, 0.78)); osm_credit(a)
leg = a.legend(loc="upper left", fontsize=FS_SMALL, frameon=True, markerscale=3, handletextpad=0.3, borderpad=0.4,
               labelspacing=0.3, framealpha=0.9, edgecolor="none")
a.set_title("(a)", loc="left", fontsize=FS)
cnt = s.stratum.value_counts().reindex(STRATA)
yy = np.arange(len(STRATA))[::-1]
b.barh(yy, cnt.values, color=[STRATA_COLOR[g] for g in STRATA], height=0.6)
for y_, v in zip(yy, cnt.values): b.text(v + 25, y_, f"{v:,}", va="center", fontsize=FS_SMALL)
b.set_yticks(yy); b.set_yticklabels(STRATA); b.set_xlim(0, cnt.max() * 1.22)
b.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
b.set_xlabel("图像数/张"); b.grid(axis="y", visible=False); b.set_title("(b)", loc="left", fontsize=FS)
save(fig, "fig2_study_area")

# =====================================================================
# 图 3 散点 + Bland–Altman
# =====================================================================
fig, axs = plt.subplots(2, 4, figsize=(DOUBLE, 10.4 * CM), sharex="row", sharey="row")
fig.subplots_adjust(wspace=0.12, hspace=0.62, right=0.9)
norm = LogNorm(1, 300)
WB = dict(fc="white", ec="none", alpha=0.85, pad=0.5)
for j, k in enumerate(ks):
    r = T2.loc[MODEL_NAME[k]]; x = s.seg_veg.values; y = s[f"{k}_ts"].values
    a = axs[0, j]
    hb = a.hexbin(x, y, gridsize=32, extent=(0, 100, 0, 100), mincnt=1, cmap="viridis_r", norm=norm, lw=0.1)
    a.plot([0, 100], [0, 100], ls="--", color="#666666", lw=LW_LINE)
    b1, b0 = np.polyfit(x, y, 1); a.plot([0, 100], [b0, b0 + 100 * b1], color="black", lw=LW_LINE)
    a.text(3, 97, f"MAE={r.MAE:.2f}\n偏差={sgn(r.bias)}\nCCC={r.CCC:.3f}", va="top", fontsize=FS_SMALL, linespacing=1.25, bbox=WB)
    a.set_xlim(0, 100); a.set_ylim(0, 100); a.set_xticks([0, 25, 50, 75, 100]); a.set_yticks([0, 25, 50, 75, 100])
    a.set_title(f"({LETTERS[j]}) {MODEL_NAME[k]}", fontsize=FS, color=MODEL_EDGE[k], loc="left"); a.set_xlabel("分割参照绿视率/%")
    a = axs[1, j]
    mean = (x + y) / 2; d = y - x
    a.hexbin(mean, d, gridsize=32, extent=(0, 100, -40, 40), mincnt=1, cmap="viridis_r", norm=norm, lw=0.1)
    a.axhline(0, color="#999999", lw=LW_LINE)
    a.axhline(r.bias, color="black", lw=LW_LINE); a.axhline(r.LoA_low, color="black", lw=LW_LINE, ls="--"); a.axhline(r.LoA_high, color="black", lw=LW_LINE, ls="--")
    lo = lowess(d, mean, frac=0.3, it=1, return_sorted=True); a.plot(lo[:, 0], lo[:, 1], color=MODEL_EDGE[k], lw=1.2)
    # 界限数字放在左端（LOESS 曲线在左端贴近零线，远离界限线），并加白色底衬
    a.text(2, r.LoA_high + 1.2, sgn(r.LoA_high, 1), ha="left", va="bottom", fontsize=FS_SMALL, bbox=WB)
    a.text(2, r.LoA_low - 1.2, sgn(r.LoA_low, 1), ha="left", va="top", fontsize=FS_SMALL, bbox=WB)
    a.set_xlim(0, 100); a.set_ylim(-40, 40); a.set_xticks([0, 25, 50, 75, 100]); a.set_xlabel("两种方法的均值/%")
    a.set_title(f"({LETTERS[j + 4]}) {MODEL_NAME[k]}", fontsize=FS, color=MODEL_EDGE[k], loc="left")
axs[0, 0].set_ylabel("模型估计值/%"); axs[1, 0].set_ylabel("差值/百分点")
cax = fig.add_axes([0.915, 0.25, 0.012, 0.5]); cb = fig.colorbar(hb, cax=cax); cb.set_label("图像数/张"); cb.outline.set_visible(False)
save(fig, "fig3_agreement")

# =====================================================================
# 图 4 成本与一致性
# =====================================================================
fig, a = plt.subplots(figsize=(SINGLE, 6.6 * CM))
pts = {}
for k in ks:
    c = T6.loc[MODEL_NAME[k], "每千张费用_元"]; r = T2.loc[MODEL_NAME[k]]
    lo, hi = [float(v) for v in r.MAE_CI.strip("[]").split(",")]
    a.errorbar(c, r.MAE, yerr=[[r.MAE - lo], [hi - r.MAE]], fmt=MODEL_MARKER[k], ms=5, mfc=MODEL_COLOR[k], mec=MODEL_EDGE[k],
               mew=0.75, ecolor=MODEL_EDGE[k], elinewidth=LW_LINE, capsize=2, capthick=LW_LINE, zorder=3)
    pts[k] = (c, r.MAE)
for k0, k1 in [("doubao_lite", "doubao_pro"), ("glm_flash", "glm_54")]:
    a.annotate("", xy=pts[k1], xytext=pts[k0], arrowprops=dict(arrowstyle="-|>", color=MODEL_EDGE[k1], lw=LW_LINE, shrinkA=6, shrinkB=6), zorder=2)
off = {"doubao_lite": (7, -16), "doubao_pro": (-8, 4), "glm_flash": (0, 18), "glm_54": (-8, -16)}
ha = {"doubao_lite": "left", "doubao_pro": "right", "glm_flash": "center", "glm_54": "right"}
for k in ks:
    a.annotate(f"{MODEL_NAME[k]}\n{pts[k][0]:.2f} 元/千张", pts[k], xytext=off[k], textcoords="offset points",
               ha=ha[k], fontsize=FS_SMALL, color=MODEL_EDGE[k], linespacing=1.2)
a.set_xscale("log"); a.set_xlim(0.6, 20); a.set_ylim(2.4, 6.0)
a.set_xticks([1, 2, 5, 10, 20]); a.set_xticklabels(["1", "2", "5", "10", "20"]); a.minorticks_off()
a.set_xlabel("单次调用费用/(元·千张⁻¹)"); a.set_ylabel("MAE/百分点")
save(fig, "fig4_cost_agreement")

# =====================================================================
# 图 5 重复调用稳定性：经验累积分布（ECDF）
# =====================================================================
L = pd.concat([load_calls(k).assign(model=k) for k in ks])
L = L[L.uuid.isin(s.uuid)]
wides = {k: L[L.model == k].pivot_table(index="uuid", columns="rep", values="trees_shrubs").dropna() for k in ks}
common = sorted(set.intersection(*[set(v.index) for v in wides.values()]))
fig, a = plt.subplots(figsize=(SINGLE, 6.6 * CM))
LS = {"doubao_lite": "-", "doubao_pro": "--", "glm_flash": "-.", "glm_54": ":"}
hs = []
for k in ks:
    sd = np.sort(wides[k].loc[common].std(axis=1, ddof=1).values)
    yv = np.arange(1, len(sd) + 1) / len(sd)
    a.step(sd, yv, where="post", color=MODEL_EDGE[k], lw=1.1, ls=LS[k])
    hs.append(Line2D([], [], color=MODEL_EDGE[k], lw=1.1, ls=LS[k], label=f"{MODEL_NAME[k]}，ICC={T3b.loc[MODEL_NAME[k], 'ICC1']:.3f}"))
a.legend(handles=hs, loc="lower right", fontsize=FS_SMALL, frameon=True, framealpha=0.9, edgecolor="none", handlelength=2.6)
a.set_xlim(0, 12); a.set_ylim(0, 1.02)
a.set_xlabel("3 次估计值的标准差/百分点"); a.set_ylabel("累积比例")
save(fig, "fig5_stability")

# =====================================================================
# 图 6 分组偏差热力图（星号依据 50 m 网格聚类自助法 95% 置信区间）
# =====================================================================
def grid_bias(how, levels):
    M = np.zeros((len(ks), len(levels))); S = np.zeros_like(M, dtype=bool)
    for i, k in enumerate(ks):
        for j, lv in enumerate(levels):
            r = T15[(T15.模型 == MODEL_NAME[k]) & (T15.分组方式 == how) & (T15.组 == lv)].iloc[0]
            M[i, j] = np.round(r.平均偏差, 2); S[i, j] = bool(r.置信区间不含0)
    return M, S
fig, axs = plt.subplots(1, 3, figsize=(DOUBLE, 5.8 * CM), gridspec_kw={"width_ratios": [4, 4, 5], "wspace": 0.08})
nrm = TwoSlopeNorm(vmin=-9, vcenter=0, vmax=9)
BINLAB = ["<5", "5～15", "15～30", ">30"]
panels = [("分割参照分档", GVI_BINS, BINLAB, "(a) 按分割参照分档", "分割参照绿视率/%"),
          ("均值分档", GVI_BINS, BINLAB, "(b) 按两种方法均值分档", "两种方法的均值/%"),
          ("情境组", STRATA, ["白天\n常规", "雨天", "眩光", "黄昏\n黎明", "夜间"], "(c) 按拍摄情境", "拍摄情境")]
for p_, (a, (how, levels, labels, ttl, xl)) in enumerate(zip(axs, panels)):
    M, S = grid_bias(how, levels)
    im = a.imshow(M, cmap="RdBu_r", norm=nrm, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            a.text(j, i, f"{sgn(M[i, j])}{'*' if S[i, j] else ''}", ha="center", va="center", fontsize=FS_SMALL,
                   color="white" if abs(M[i, j]) > 5.5 else "black")
    a.set_xticks(range(len(levels))); a.set_xticklabels(labels); a.set_yticks(range(len(ks)))
    a.set_yticklabels([MODEL_NAME[k] for k in ks] if p_ == 0 else [])
    a.grid(False); a.tick_params(length=0)
    for sp in a.spines.values(): sp.set_visible(False)
    a.set_xlabel(xl); a.set_title(ttl, loc="left", fontsize=FS)
cb = fig.colorbar(im, ax=axs, shrink=0.85, pad=0.015); cb.set_label("平均偏差/百分点"); cb.outline.set_visible(False)
save(fig, "fig6_bias_heatmap")

# =====================================================================
# 图 7 50 m 网格地图
# =====================================================================
s0 = load_sample()                                   # 网格编号以 2,881 张下载样本的坐标原点定义（见 analysis_common）
xmin, ymin, lat0 = s0.x.min(), s0.y.min(), np.radians(s0.lat.mean())
grid = pd.read_csv(T / "grid50.csv")
grid[["gx", "gy"]] = grid.cell50.str.split("_", expand=True).astype(int)
def cell_poly(gx, gy):
    xs = xmin + np.array([gx, gx + 1, gx + 1, gx]) * 50; ys = ymin + np.array([gy, gy, gy + 1, gy + 1]) * 50
    lon = np.degrees(xs / (np.cos(lat0) * 6371000)); lat = np.degrees(ys / 6371000)
    return np.column_stack(merc(lon, lat))
polys = [cell_poly(gx, gy) for gx, gy in zip(grid.gx, grid.gy)]
allp = np.vstack(polys); pad = 100
xlim = (allp[:, 0].min() - pad, allp[:, 0].max() + pad); ylim = (allp[:, 1].min() - pad, allp[:, 1].max() + pad)
fig, axs = plt.subplots(2, 5, figsize=(DOUBLE, 7.9 * CM))
fig.subplots_adjust(wspace=0.06, hspace=0.36, right=0.99, left=0.075, bottom=0.09, top=0.94)
panels = [("seg_veg", "分割参照", None)] + [(f"{k}_ts", MODEL_NAME[k], k) for k in ks]
gnorm = Normalize(0, 40); dnorm = TwoSlopeNorm(vmin=-15, vcenter=0, vmax=15)
def draw(a, values, cmap, norm, show_x, show_y):
    basemap(a, xlim, ylim)
    pc = PatchCollection([Polygon(p) for p in polys], cmap=cmap, norm=norm, lw=0, zorder=3)
    pc.set_array(np.asarray(values)); a.add_collection(pc)
    # 所有面板使用相同的经纬度刻度位置，只在外侧面板标注刻度文字
    lonlat_ticks(a, step=0.01, fs=FS_SMALL, show_x=show_x, show_y=show_y)
    xl = [l.get_text() for l in a.get_xticklabels()]          # 刻度线 121.53°E、121.54°E、121.55°E 全部保留，只标注中间一条，避免相邻面板标签相碰
    a.set_xticklabels([s_ if (i_ == len(xl) // 2 and show_x) else "" for i_, s_ in enumerate(xl)])
    a.tick_params(length=2, width=0.5)
    for sp in a.spines.values(): sp.set_visible(True); sp.set_lw(0.5)
    return pc
for j, (c, t_, k) in enumerate(panels):
    a = axs[0, j]; pc1 = draw(a, grid[c], "YlGn", gnorm, show_x=(j == 0), show_y=(j == 0))
    a.set_title(f"({LETTERS[j]}) {t_}", fontsize=FS_SMALL, color=MODEL_EDGE[k] if k else "black", loc="left")
scalebar(axs[0, 0], 500, loc=(0.06, 0.05), simple=True); north_arrow(axs[0, 0], loc=(0.90, 0.06), length=0.12)
for j, (c, t_, k) in enumerate(panels[1:], start=1):
    a = axs[1, j]; pc2 = draw(a, grid[c] - grid.seg_veg, "RdBu_r", dnorm, show_x=True, show_y=(j == 1))
    a.set_title(f"({LETTERS[j + 4]}) {t_}", fontsize=FS_SMALL, color=MODEL_EDGE[k], loc="left")
# 第二行左侧空位放两个色标与简要说明
slot = axs[1, 0].get_position(); axs[1, 0].set_visible(False)
cw = slot.width * 0.50
c1 = fig.add_axes([slot.x0 - 0.02, slot.y0 + slot.height * 0.70, cw, slot.height * 0.06])
cb = fig.colorbar(pc1, cax=c1, orientation="horizontal", ticks=[0, 10, 20, 30, 40]); cb.set_label("网格平均绿视率/%，(a)～(e)", fontsize=FS_SMALL); cb.outline.set_visible(False)
c2 = fig.add_axes([slot.x0 - 0.02, slot.y0 + slot.height * 0.28, cw, slot.height * 0.06])
cb = fig.colorbar(pc2, cax=c2, orientation="horizontal", extend="both"); cb.set_label("差值/百分点，(f)～(i)", fontsize=FS_SMALL); cb.outline.set_visible(False)
for c_ in (c1, c2): c_.tick_params(labelsize=FS_SMALL, length=2)
save(fig, "fig7_grid_maps")
