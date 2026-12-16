"""全文图件的统一样式（所有图共用）。
字体：中文宋体（SimSun），数字与西文 Times New Roman；印刷尺寸下图内文字不小于 7 pt。
尺寸：单栏 8 cm、通栏 16 cm；导出 600 dpi PNG 与矢量 PDF。
配色：色相区分厂商（豆包暖色、智谱冷色），明度区分规模（浅色轻量、深色旗舰），四个模型的颜色与标记在所有图中固定；
      分割参照用中性深灰，SegFormer-B5 用浅灰；情境五组用固定的 Okabe–Ito 色板；连续量用单色或以 0 为中心的发散色板，不用彩虹色。
版式：图内不放大标题；去掉上、右边框；网格线浅灰；子图用 (a)(b)… 编号；尽量直接标注，少用图例。"""
import matplotlib, matplotlib.text
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from common import ROOT

for f in ["C:/Windows/Fonts/times.ttf", "C:/Windows/Fonts/simsun.ttc"]:
    try: fm.fontManager.addfont(f)
    except Exception: pass

CM = 1 / 2.54
SINGLE, DOUBLE = 8 * CM, 16 * CM          # 单栏、通栏宽度（英寸）
FS, FS_SMALL = 8, 7                        # 正文字号与最小字号（pt）

plt.rcParams.update({
    "font.family": ["Times New Roman", "SimSun"], "mathtext.fontset": "stix",
    "font.size": FS, "axes.titlesize": FS, "axes.labelsize": FS, "xtick.labelsize": FS_SMALL, "ytick.labelsize": FS_SMALL,
    "legend.fontsize": FS_SMALL, "axes.unicode_minus": True,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "axes.edgecolor": "#4d4d4d",
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.grid": True, "grid.color": "#e5e5e5", "grid.linewidth": 0.5, "lines.solid_capstyle": "butt", "axes.axisbelow": True,
    "figure.dpi": 150, "savefig.dpi": 600, "pdf.fonttype": 42, "lines.linewidth": 1.0,
})

MODEL_KEYS = ["doubao_lite", "doubao_pro", "glm_flash", "glm_54"]
MODEL_NAME = {"doubao_lite": "豆包 2.1 Lite", "doubao_pro": "豆包 2.1 Pro", "glm_flash": "GLM-5.3-Flash", "glm_54": "GLM-5.4"}
# 豆包：暖色（浅橙=轻量，深红=旗舰）；智谱：冷色（浅蓝=轻量，深蓝=旗舰）。取自 ColorBrewer RdBu，色盲友好且灰度下明度可分。
MODEL_COLOR = {"doubao_lite": "#F4A582", "doubao_pro": "#B2182B", "glm_flash": "#92C5DE", "glm_54": "#2166AC"}
MODEL_EDGE = {"doubao_lite": "#D6604D", "doubao_pro": "#67001F", "glm_flash": "#4393C3", "glm_54": "#053061"}
MODEL_MARKER = {"doubao_lite": "o", "doubao_pro": "s", "glm_flash": "^", "glm_54": "D"}
SEG_COLOR, SEG2_COLOR = "#404040", "#9e9e9e"  # Mask2Former 分割参照、SegFormer-B5
STRATA = ["白天常规", "雨天", "眩光", "黄昏黎明", "夜间"]
STRATA_COLOR = {"白天常规": "#009E73", "雨天": "#56B4E9", "眩光": "#E69F00", "黄昏黎明": "#CC79A7", "夜间": "#000000"}
GVI_BINS = ["很低", "低", "中", "高"]
GVI_LABEL = {"很低": "很低\n<5%", "低": "低\n5%～15%", "中": "中\n15%～30%", "高": "高\n>30%"}

OUT = ROOT / "figures"; OUT.mkdir(exist_ok=True)


def panel_label(ax, s, x=-0.02, y=1.02):
    ax.text(x, y, s, transform=ax.transAxes, ha="right", va="bottom", fontsize=FS)


def check_layout(fig, name, extra_boxes=()):
    """包围盒检测：所有可见文字两两不重叠；坐标轴内的注记文字不越出坐标轴；
    extra_boxes 为 (说明, Bbox) 列表，用于检查文字与指定图形元素（如节点、图框）之间的重叠。
    发现问题时抛出 AssertionError，列出冲突的文字。"""
    fig.canvas.draw(); r = fig.canvas.get_renderer()
    all_tick, shown_tick = set(), set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            for tk in axis.get_major_ticks() + axis.get_minor_ticks():
                for lab in (tk.label1, tk.label2):
                    all_tick.add(id(lab))
                    if ax.axison and ax.get_visible() and lab.get_visible() and tk.get_visible() and lo - 1e-9 <= tk.get_loc() <= hi + 1e-9:
                        shown_tick.add(id(lab))
    texts = []
    for t in fig.findobj(matplotlib.text.Text):
        if not t.get_visible() or not t.get_text().strip(): continue
        if id(t) in all_tick and id(t) not in shown_tick: continue
        if t.axes is not None and not t.axes.get_visible(): continue
        try: bb = t.get_window_extent(r)
        except Exception: continue
        if bb.width < 1 or bb.height < 1: continue
        texts.append((t, bb.shrunk(0.96, 0.9)))
    problems = []
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            if texts[i][1].overlaps(texts[j][1]):
                problems.append(f"文字重叠：{texts[i][0].get_text()!r} 与 {texts[j][0].get_text()!r}")
    for t, bb in texts:
        ax = t.axes
        if ax is not None and id(t) not in all_tick and t.get_transform() != ax.transAxes \
                and t is not ax.title and t is not ax._left_title and t is not ax._right_title \
                and t is not ax.xaxis.label and t is not ax.yaxis.label and ax.get_visible() and ax.axison:
            if not ax.get_window_extent(r).expanded(1.01, 1.01).contains(bb.x0, bb.y0) or not ax.get_window_extent(r).expanded(1.01, 1.01).contains(bb.x1, bb.y1):
                problems.append(f"文字越出坐标轴：{t.get_text()!r}")
        for other in fig.axes:   # 文字不得压到其他坐标轴（含图片子图、色标）的绘图区
            if other is t.axes or not other.get_visible() or (not other.axison and not other.images): continue
            if bb.overlaps(other.get_window_extent(r).shrunk(0.98, 0.98)):
                problems.append(f"文字压到其他子图：{t.get_text()!r}")
        for lab, box in extra_boxes:
            if lab != id(t) and bb.overlaps(box) and not box.contains(bb.x0, bb.y0):
                problems.append(f"文字与{lab}重叠：{t.get_text()!r}")
    assert not problems, f"{name} 版式检查未通过：\n" + "\n".join(problems)
    print(f"{name}: 版式检查通过（{len(texts)} 个文字元素）")


def save(fig, name, check=True, extra_boxes=()):
    if check: check_layout(fig, name, extra_boxes)
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", facecolor="white", pad_inches=0.02, dpi=600)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", facecolor="white", pad_inches=0.02)
    fig.savefig(OUT / f"{name}.tiff", bbox_inches="tight", facecolor="white", pad_inches=0.02, dpi=600,
                pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig); print("saved", name)


def sgn(v, nd=2):
    """带正负号的数字，负号用 U+2212。"""
    return f"{v:+.{nd}f}".replace("-", "−")
