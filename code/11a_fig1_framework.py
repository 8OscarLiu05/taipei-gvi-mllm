# -*- coding: utf-8 -*-
"""图 1 研究框架（分模块框架图，基于作者提供的 make_fig1_v4.py）。画布 160 mm × 116 mm，坐标单位 mm。
示例街景取自图 8 的案例图：在 results/tables/T17_cases.csv 中按编号前缀 0bac3ff2 找到图片，
读取与图 8 相同的源图像（优先 images_2048/，其次 images/），不写死任何绝对路径。
字体、导出格式与版式检查沿用 fig_style.py；另外逐个检查文字是否留在所属框内。
用法: python code/11a_fig1_framework.py   输出 figures/fig1_workflow.png/.pdf/.tiff"""
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, Polygon
from matplotlib.transforms import Bbox
from PIL import Image
from fig_style import *          # 字体 ["Times New Roman", "SimSun"]、save()（含包围盒检测与 PNG/PDF/TIFF 导出）
from common import ROOT
import warnings
from matplotlib import font_manager as fm
from fontTools.ttLib import TTFont, TTCollection
fm.fontManager.addfont("C:/Windows/Fonts/simhei.ttf")
BODY_FONT = ["Times New Roman", "SimSun"]     # 框内文字：西文与数字 Times New Roman，汉字宋体
TITLE_FONT = ["Times New Roman", "SimHei"]    # 模块标题与列名：西文与数字 Times New Roman，汉字黑体
TITLES = []                                    # 记录标题类文字，用于字体核对

CASE_PREFIX = "0bac3ff2"
cases = pd.read_csv(ROOT / "results/tables/T17_cases.csv")
uid = cases.loc[cases.uuid.str.startswith(CASE_PREFIX), "uuid"].iloc[0]
src = next(p for p in [ROOT / f"images_2048/{uid}.jpg", ROOT / f"images/{uid}.jpg"] if p.exists())
im = Image.open(src).convert("RGB")

W, H = 160, 116
fig = plt.figure(figsize=(W / 25.4, H / 25.4))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
INK = "#1A1A1A"
THEME = {  # 底色, 边框/强调, 内框底色
    "a": ("#FFF4D6", "#B8860B", "#FFE8A8"),
    "b": ("#FCE4E4", "#B03A3A", "#F8CFCF"),
    "c": ("#E1ECF7", "#2F5E99", "#C9DCF0"),
    "d": ("#E8E5F4", "#5A4C9C", "#D6D1EC"),
    "e": ("#E4F0DC", "#4E7F2E", "#CFE4C1"),
}
MODEL = [(MODEL_NAME[k], MODEL_COLOR[k]) for k in MODEL_KEYS]   # 颜色与后文各图一致
CONTAIN = []   # (所属框的 mm 范围, 文字)：渲染后检查文字是否留在框内

def T(x, y, s, size=7, color=INK, title=False, ha="center", va="center", **kw):
    t = ax.text(x, y, s, fontsize=size, color=color, fontweight="normal", fontfamily=TITLE_FONT if title else BODY_FONT,
                ha=ha, va=va, linespacing=1.15, **kw)
    if title: TITLES.append(t)
    return t

def module(x, y, w, h, key, title):
    bg, ec, _ = THEME[key]
    ax.add_patch(Rectangle((x, y), w, h, fc=bg, ec=ec, lw=.8, ls=(0, (4, 2.2)), zorder=0))
    CONTAIN.append(((x, y, x + w, y + h), T(x + w / 2, y + 2.9, title, 7.6, INK, title=True)))

def sub(x, y, w, h, key, title=None):
    ax.add_patch(Rectangle((x, y), w, h, fc="none", ec=THEME[key][1], lw=.6, ls=(0, (3, 1.8)), zorder=1))
    if title: CONTAIN.append(((x, y, x + w, y + h), T(x + w / 2, y + h - 2.6, title, 7.2, INK)))

def box(x, y, w, h, s, key, size=7, fc=None):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc or THEME[key][2], ec=THEME[key][1], lw=.6, zorder=2))
    t = T(x + w / 2, y + h / 2, s, size, INK, zorder=3)
    if s: CONTAIN.append(((x, y, x + w, y + h), t))
    return t

def arr(x0, y0, x1, y1, color="#4A4A4A", lw=.75, hl=1.4, hw=.75, **kw):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=f"-|>,head_length={hl},head_width={hw}",
                 mutation_scale=1, color=color, lw=lw, shrinkA=0, shrinkB=0, zorder=4, **kw))

def block_arrow(x, y, L, direction, color="#2F5E99", t=1.6, head=3.0):
    """粗箭头：direction 为 'r' 或 'd'，(x, y) 为起点中心。"""
    if direction == "r":
        pts = [(x, y - t / 2), (x + L - head, y - t / 2), (x + L - head, y - t * 1.3), (x + L, y),
               (x + L - head, y + t * 1.3), (x + L - head, y + t / 2), (x, y + t / 2)]
    else:
        pts = [(x - t / 2, y), (x - t / 2, y - L + head), (x - t * 1.3, y - L + head), (x, y - L),
               (x + t * 1.3, y - L + head), (x + t / 2, y - L + head), (x + t / 2, y)]
    ax.add_patch(Polygon(pts, fc=color, ec="none", zorder=5))

# ============================================================== (a) 数据获取与抽样
ax_, ay, aw, ah = 2.0, 54.0, 50.0, 60.0
module(ax_, ay, aw, ah, "a", "(a) 数据获取与抽样")
pw = 30.0; ph = pw * im.height / im.width
px, py = ax_ + (aw - pw) / 2, ay + ah - 3.0 - ph
ax.imshow(np.asarray(im), extent=(px, px + pw, py, py + ph), zorder=2, interpolation="lanczos")
ax.add_patch(Rectangle((px, py), pw, ph, fc="none", ec="#777777", lw=.4, zorder=3))
box(ax_ + 4, py - 9.2, aw - 8, 7.0, "Global Streetscapes 台北子集\n198,550 张 Mapillary 街景", "a")
block_arrow(ax_ + aw / 2, py - 9.6, 3.6, "d", color=THEME["a"][1])
sx, sy, sw, sh = ax_ + 3, ay + 6.2, aw - 6, 14.2
sub(sx, sy, sw, sh, "a", "分层抽样，分析样本 2,873 张")
bw3 = (sw - 4 * 1.6) / 3
for i, s in enumerate(["5 类拍摄\n情境", "白天常规\n分 4 档", "每序列\n至多 15 张"]):
    box(sx + 1.6 + i * (bw3 + 1.6), sy + 1.4, bw3, 7.6, s, "a", fc="white")

# ============================================================== (e) 准确性检验
ex, ey, ew, eh = 2.0, 2.0, 50.0, 48.0
module(ex, ey, ew, eh, "e", "(e) 准确性检验（4.2、4.3 节）")
gw = 18.0; gh = gw * im.height / im.width
gx0, gy0 = ex + 3.0, 34.5 - gh / 2
ax.imshow(np.asarray(im), extent=(gx0, gx0 + gw, gy0, gy0 + gh), zorder=2, interpolation="lanczos")
xs = np.linspace(gx0 + gw / 48, gx0 + gw - gw / 48, 24); ys = np.linspace(gy0 + gh / 32, gy0 + gh - gh / 32, 16)
X, Y = np.meshgrid(xs, ys)
ax.scatter(X.ravel(), Y.ravel(), s=.3, c="white", edgecolors="none", zorder=3)
ax.add_patch(Rectangle((gx0, gy0), gw, gh, fc="none", ec="#777777", lw=.4, zorder=4))
T(gx0 + gw / 2, gy0 - 2.8, "24×16 网格计点", 6.8)
steps = ["分层子样本 200 张", "逐点判读", "整图尺度：MAE、\nCCC，线性校准", "观测点尺度：\n查准率、查全率"]
bx_, bwid = ex + 23.2, 25.2
ycent = [43.0, 34.5, 24.5, 12.8]; hts = [5.6, 5.6, 8.0, 8.0]
for i, (s, yc, hh) in enumerate(zip(steps, ycent, hts)):
    box(bx_, yc - hh / 2, bwid, hh, s, "e", fc="white")
    if i: arr(bx_ + bwid / 2, ycent[i - 1] - hts[i - 1] / 2, bx_ + bwid / 2, yc + hh / 2)
arr(gx0 + gw + .6, 34.5, bx_ - .6, 34.5)

# ============================================================== (b) 绿视率测量
bx0, by0, bw0, bh0 = 56.0, 80.0, 102.0, 34.0
module(bx0, by0, bw0, bh0, "b", "(b) 绿视率测量")
s1x, s1y, s1w, s1h = bx0 + 3, by0 + 6.2, 40.0, 25.0
sub(s1x, s1y, s1w, s1h, "b", "语义分割（逐像素）")
box(s1x + 3, s1y + 11.6, s1w - 6, 6.4, "Mask2Former　分割参照", "b", fc="white")
box(s1x + 3, s1y + 2.6, s1w - 6, 6.4, "SegFormer-B5　第二参照", "b", fc="white")
s2x, s2w = s1x + s1w + 12.0, bw0 - 6 - s1w - 12.0
sub(s2x, s1y, s2w, s1h, "b", "多模态大模型（零样本估计）")
mw = (s2w - 3 * 2.4) / 2
for i, (nm, c) in enumerate(MODEL):
    xx = s2x + 2.4 + (i % 2) * (mw + 2.4); yy = s1y + 12.6 - (i // 2) * 6.6
    box(xx, yy, mw, 5.4, "", "b", fc="white")
    CONTAIN.append(((xx + 1.4, yy, xx + mw, yy + 5.4), T(xx + mw / 2 + .7, yy + 2.7, nm, 6.4 if "Flash" in nm else 7)))
    ax.add_patch(Rectangle((xx, yy), 1.4, 5.4, fc=c, ec="none", zorder=3))
CONTAIN.append(((s2x, s1y, s2x + s2w, s1y + s1h), T(s2x + s2w / 2, s1y + 2.6, "统一提示词，温度 0，每图调用 3 次", 6.8)))
cx_mid = s1x + s1w + 6.0
ax.add_patch(FancyArrowPatch((cx_mid - 4.8, s1y + s1h / 2), (cx_mid + 4.8, s1y + s1h / 2),
             arrowstyle="<|-|>,head_length=1.4,head_width=.75", mutation_scale=1, color=THEME["b"][1], lw=.8, zorder=4))
T(cx_mid, s1y + s1h / 2 + 3.0, "对比", 7, THEME["b"][1])

# ============================================================== (c)(d) 三列表格式模块
COLX = [(59.0, 29.0), (92.0, 30.0), (126.0, 29.0)]
def table_module(y0, h, key, title, rows, header=("比较对象", "评价指标", "检验目的")):
    module(56.0, y0, 102.0, h, key, title)
    top = y0 + h - 4.0
    for (x, w), s in zip(COLX, header):
        T(x + w / 2, top, s, 7.2, THEME[key][1], title=True)
    for i, r in enumerate(rows):
        yc = top - 6.2 - i * 6.6
        for j, ((x, w), s) in enumerate(zip(COLX, r)):
            box(x, yc - 2.7, w, 5.4, s, key, fc=("white" if j < 2 else None))
            if j: arr(COLX[j - 1][0] + COLX[j - 1][1] + .3, yc, x - .3, yc)

table_module(38.0, 38.0, "c", "(c) 一致性、稳定性与规模效应", [
    ("模型估计与分割参照", "MAE、偏差、CCC", "与成熟方法是否一致"),
    ("同一图像 3 次估计", "ICC(1,1)、图内标准差", "重复调用是否稳定"),
    ("两个分割模型之间", "MAE、CCC", "偏离是否超出方法分歧"),
    ("同厂商轻量与旗舰", "MAE、CCC、单位成本", "高价能否换来更准"),
])
table_module(2.0, 32.0, "d", "(d) 情境效应、空间一致性与成本", [
    ("情境组与绿视率档", "分组偏差、绝对差回归", "不利情境是否放大偏离"),
    ("50 m 网格聚合", "Spearman ρ、Jaccard", "能否识别缺绿街段"),
    ("三类测量方法", "费用、时间、技术门槛", "省下了什么成本"),
])

# ============================================================== 模块间箭头
block_arrow(ax_ + aw + .4, 97.0, 3.4, "r", color="#555555")
block_arrow(ax_ + aw / 2, ay - .3, 3.5, "d", color="#555555")
block_arrow(107.0, by0 - .3, 3.5, "d", color="#555555")
block_arrow(107.0, 38.0 - .3, 3.5, "d", color="#555555")

# ---- 字体核对：逐字检查由哪款字体渲染，不允许缺字回退；所有文字均为常规字重 ----
_cmap_cache = {}
def cmap_of(name):
    if name not in _cmap_cache:
        path = fm.findfont(fm.FontProperties(family=name), fallback_to_default=False)
        f = TTCollection(path).fonts[0] if path.lower().endswith(".ttc") else TTFont(path)
        _cmap_cache[name] = (path, set(f.getBestCmap()))
    return _cmap_cache[name]
usage, missing = {}, []
for t in ax.texts:
    fams = t.get_fontfamily()
    assert t.get_fontweight() in ("normal", 400), f"出现非常规字重：{t.get_text()}"
    role = "标题与列名" if t in TITLES else "框内与其他文字"
    for ch in t.get_text():
        if ch.isspace(): continue
        got = next((f for f in fams if ord(ch) in cmap_of(f)[1]), None)
        if got is None: missing.append((t.get_text(), ch)); continue
        kind = "汉字及全角标点" if ord(ch) > 0x2E7F else "西文、数字与符号"
        usage.setdefault((role, kind), set()).add(got)
assert not missing, f"有字符不在指定字体链内，会回退到其他字体：{missing[:10]}"
for k_, v in sorted(usage.items()): print(f"字体核对：{k_[0]}，{k_[1]}，使用 {sorted(v)}")
for name in ("Times New Roman", "SimSun", "SimHei"): print(f"  {name}：{cmap_of(name)[0]}")

# ---- 文字是否留在所属框内（留 0.3 mm 余量） ----
fig.canvas.draw(); r = fig.canvas.get_renderer()
bad = []
for (x0, y0, x1, y1), t in CONTAIN:
    bb = Bbox.from_extents(*ax.transData.transform((x0 + .3, y0 + .3)), *ax.transData.transform((x1 - .3, y1 - .3)))
    tb = t.get_window_extent(r)
    if not (bb.contains(tb.x0, tb.y0) and bb.contains(tb.x1, tb.y1)):
        bad.append(t.get_text().replace("\n", " "))
assert not bad, "文字溢出所属框：" + "；".join(bad)
print(f"图 1 框内文字检查通过（{len(CONTAIN)} 处）；示例街景：{src.relative_to(ROOT)}")
with warnings.catch_warnings():
    warnings.filterwarnings("error", message=".*[Gg]lyph.*missing.*")
    warnings.filterwarnings("error", message=".*findfont.*")
    save(fig, "fig1_workflow")
