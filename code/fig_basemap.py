"""OpenStreetMap 底图、比例尺、指北针与经纬度刻度（Web 墨卡托坐标）。
瓦片按需从 tile.openstreetmap.org 下载并缓存到 data_raw/osm_tiles/（研究区约 2 km×2 km，所需瓦片不足 30 张），
遵守 OSM 瓦片使用政策：设置 User-Agent、缓存复用、不批量抓取。图中须标注 © OpenStreetMap contributors。"""
import io, math, time, urllib.request
import numpy as np
from PIL import Image
from common import ROOT

R = 6378137.0
CACHE = ROOT / "data_raw/osm_tiles"; CACHE.mkdir(parents=True, exist_ok=True)


def merc(lon, lat):
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    return np.radians(lon) * R, np.log(np.tan(np.pi / 4 + np.radians(lat) / 2)) * R


def inv_merc(x, y):
    return np.degrees(np.asarray(x) / R), np.degrees(2 * np.arctan(np.exp(np.asarray(y) / R)) - np.pi / 2)


def _tile(z, x, y):
    f = CACHE / f"{z}_{x}_{y}.png"
    if not f.exists():
        req = urllib.request.Request(f"https://tile.openstreetmap.org/{z}/{x}/{y}.png",
                                     headers={"User-Agent": "gvi-course-figures/0.1 (static figure, cached tiles)"})
        f.write_bytes(urllib.request.urlopen(req, timeout=30).read()); time.sleep(0.5)
    return Image.open(f).convert("RGB")


def basemap(ax, xlim, ylim, z=16, alpha=0.55, gray=True):
    """在 Web 墨卡托坐标的 ax 上铺 OSM 底图（灰度、减淡，避免与数据争夺视线）。"""
    lon0, lat0 = inv_merc(xlim[0], ylim[0]); lon1, lat1 = inv_merc(xlim[1], ylim[1])
    n = 2 ** z
    def tx(lon): return int((lon + 180) / 360 * n)
    def ty(lat): return int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n)
    x0, x1 = tx(lon0), tx(lon1); y0, y1 = ty(lat1), ty(lat0)
    mosaic = Image.new("RGB", ((x1 - x0 + 1) * 256, (y1 - y0 + 1) * 256))
    for i in range(x0, x1 + 1):
        for j in range(y0, y1 + 1):
            mosaic.paste(_tile(z, i, j), ((i - x0) * 256, (j - y0) * 256))
    img = np.asarray(mosaic.convert("L") if gray else mosaic).astype(float) / 255
    img = 1 - alpha * (1 - img)            # 向白色减淡
    ext_l = (x0 / n * 360 - 180); ext_r = ((x1 + 1) / n * 360 - 180)
    def lat_of(t): return math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * t / n))))
    X0, Yt = merc(ext_l, lat_of(y0)); X1, Yb = merc(ext_r, lat_of(y1 + 1))
    ax.imshow(img, extent=[X0, X1, Yb, Yt], cmap="gray" if gray else None, vmin=0, vmax=1, zorder=0, interpolation="bilinear")
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.set_aspect("equal")


def lonlat_ticks(ax, step=0.01, fs=7, show_x=True, show_y=True):
    xl, yl = ax.get_xlim(), ax.get_ylim()
    lons = np.arange(np.ceil(inv_merc(xl[0], 0)[0] / step) * step, inv_merc(xl[1], 0)[0], step)
    lats = np.arange(np.ceil(inv_merc(0, yl[0])[1] / step) * step, inv_merc(0, yl[1])[1], step)
    ax.set_xticks(merc(lons, 0)[0]); ax.set_yticks(merc(0, lats)[1])
    ax.set_xticklabels([f"{v:.2f}°E" for v in lons] if show_x else [], fontsize=fs)
    ax.set_yticklabels([f"{v:.2f}°N" for v in lats] if show_y else [], fontsize=fs)
    ax.grid(False)
    for s in ("top", "right"): ax.spines[s].set_visible(True)


def scalebar(ax, length_m=500, loc=(0.06, 0.06), fs=7, simple=False):
    """比例尺按地面距离绘制：Web 墨卡托在纬度 φ 处放大 1/cos φ。底部加白色底衬，避免压在数据上。"""
    from matplotlib.patches import Rectangle
    xl, yl = ax.get_xlim(), ax.get_ylim()
    lat = inv_merc(0, np.mean(yl))[1]
    L = length_m / math.cos(math.radians(lat))
    x = xl[0] + loc[0] * (xl[1] - xl[0]); y = yl[0] + loc[1] * (yl[1] - yl[0])
    h = 0.012 * (yl[1] - yl[0]); pad = 0.02 * (xl[1] - xl[0])
    ax.add_patch(Rectangle((x - pad, y - pad), L + 2 * pad, h + 2 * pad + 0.075 * (yl[1] - yl[0]), fc="white", ec="none", alpha=0.85, zorder=4))
    ax.fill([x, x + L / 2, x + L / 2, x], [y, y, y + h, y + h], color="black", zorder=5, lw=0)
    ax.fill([x + L / 2, x + L, x + L, x + L / 2], [y, y, y + h, y + h], color="white", ec="black", lw=0.5, zorder=5)
    labels = [(x + L / 2, f"{length_m} m")] if simple else [(x, "0"), (x + L, f"{length_m} m")]
    for xx, s in labels:
        ax.text(xx, y + 2.2 * h, s, ha="center", va="bottom", fontsize=fs, zorder=6)


def north_arrow(ax, loc=(0.92, 0.80), fs=7, length=0.09):
    """指北针：箭头在下，字母 N 在箭头尖端上方，二者不重叠；加白色底衬。"""
    from matplotlib.patches import FancyArrowPatch
    x, y0 = loc; y1 = y0 + length
    ax.add_patch(FancyArrowPatch((x, y0), (x, y1), transform=ax.transAxes, arrowstyle="-|>", mutation_scale=7,
                                 lw=0.75, color="black", zorder=6))
    ax.text(x, y1 + 0.01, "N", transform=ax.transAxes, ha="center", va="bottom", fontsize=fs, zorder=6,
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.4))


def osm_credit(ax, fs=7):
    ax.text(0.99, 0.01, "© OpenStreetMap contributors", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=fs, color="#333333", zorder=6, bbox=dict(fc="white", ec="none", alpha=0.7, pad=0.6))
