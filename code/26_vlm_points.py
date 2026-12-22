"""观测点尺度的检验：让多模态大模型判断图像上每个观测点是否落在植被上，与人工网格计点逐点比较（论文 4.3 节）。
观测点取自人工标注的 24×16 网格。三种问法只在试跑中比较（试跑图片没有人工标注，用本地 Mask2Former 的点级结果作参照），
正式实验只用选定的一种：
  mark96   图上标出 96 个带编号的点（从 384 个点中隔行隔列抽取），模型列出落在植被上的编号
  dot384   图上标出全部 384 个点，边缘标行列号，模型按行给出落在植被上的列区间
  cell384  不在图上作标记，模型按 16 行、每行 24 个字符输出网格中心点的类别
用法: python code/26_vlm_points.py pilot <问法> <模型键>
      python code/26_vlm_points.py main  <问法> <模型键> [并发数] [费用上限(元)]
输出: results/pilot/points_<问法>_<模型键>.jsonl 或 results/points_<模型键>.jsonl（可断点续跑）"""
import sys, io, os, json, re, time, base64, threading, requests, pandas as pd
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from PIL import Image, ImageDraw, ImageFont
from common import ROOT
MODELS = import_module("05_vlm_measure").MODELS
NC, NR = 24, 16
P96 = [(2 * i + j % 2, 2 * j + 1) for j in range(8) for i in range(12)]          # 编号 1—96 对应的 (列, 行)

HEAD = "你是城市街景分析专家。"
RULE = ("trees_shrubs 指乔木和灌木（树冠、树叶、树篱、灌丛），grass_ground 指草地及其他贴地的植被（草坪、地被植物）。"
        "只计算真实植物；绿色的墙面、招牌、车辆等不算。")
PROMPT = {
 "mark96": HEAD + "图上标有 96 个带编号的红色圆点，共 8 行、每行 12 个，从左到右、从上到下编号为 1 到 96，编号写在圆点右侧。"
   "请逐个判断每个圆点的中心落在什么物体上，列出落在植被上的圆点编号。" + RULE +
   '\n只输出一个 JSON 对象，不要输出其他任何文字，格式如下：\n{"trees_shrubs": [编号, ...], "grass_ground": [编号, ...]}',
 "dot384": HEAD + "图上标有 16 行、24 列红色圆点，行号 1 到 16 写在左侧，列号 1 到 24 写在上方。"
   "请逐行判断哪些圆点的中心落在植被上，用列号区间表示，例如 [[3,7],[10,10]] 表示第 3 到 7 列和第 10 列。没有植被的行不用写。" + RULE +
   '\n只输出一个 JSON 对象，不要输出其他任何文字，格式如下：\n{"trees_shrubs": {"行号": [[起始列,结束列], ...]}, "grass_ground": {"行号": [[起始列,结束列], ...]}}',
 "cell384": HEAD + "请把这张图均匀划分为 16 行、24 列的网格，逐个判断每个格子的中心点落在什么物体上：0 表示不是植被，1 表示 trees_shrubs，2 表示 grass_ground。" + RULE +
   '\n只输出一个 JSON 对象，不要输出其他任何文字，键为行号 1 到 16，值为长度 24 的数字字符串，格式如下：\n{"1": "000000000000000000000000", "2": "..."}',
}

def render(u, mode):
    im = Image.open(ROOT / f"images/{u}.jpg").convert("RGB"); W, H = im.size
    if mode == "cell384": return (ROOT / f"images/{u}.jpg").read_bytes()
    d = ImageDraw.Draw(im); f = ImageFont.truetype("arialbd.ttf", max(11, W // 75))
    R = max(2, W // 340)
    def dot(c, r):
        x, y = (c + .5) * W / NC, (r + .5) * H / NR
        d.ellipse([x - R, y - R, x + R, y + R], fill=(255, 0, 0), outline=(255, 255, 255)); return x, y
    if mode == "mark96":
        for n, (c, r) in enumerate(P96, 1):
            x, y = dot(c, r); d.text((x + R + 2, y), str(n), font=f, fill=(255, 255, 0), stroke_width=2, stroke_fill=(0, 0, 0), anchor="lm")
    else:
        for r in range(NR):
            for c in range(NC): dot(c, r)
        for r in range(NR): d.text((1, (r + .5) * H / NR), str(r + 1), font=f, fill=(255, 255, 0), stroke_width=2, stroke_fill=(0, 0, 0), anchor="lm")
        for c in range(NC): d.text(((c + .5) * W / NC, 1), str(c + 1), font=f, fill=(255, 255, 0), stroke_width=2, stroke_fill=(0, 0, 0), anchor="mt")
    b = io.BytesIO(); im.save(b, "JPEG", quality=92); return b.getvalue()

def parse(text, mode):
    """返回 {点序号(行×24+列): 类别}，只含被问到的点；无法解析时返回 None。"""
    try:
        d = json.loads(text[text.index("{"):text.rindex("}") + 1])
        if mode == "cell384":
            out = {}
            for r in range(NR):
                s = re.sub(r"\D", "", str(d[str(r + 1)]))
                if len(s) != NC: return None
                for c in range(NC): out[r * NC + c] = int(s[c]) if s[c] in "012" else 0
            return out
        ts = next(v for k, v in d.items() if k.startswith("tree")); gg = next((v for k, v in d.items() if k.startswith("grass")), [])
        if mode == "mark96":
            out = {r * NC + c: 0 for c, r in P96}
            flat = lambda v: [x for y in v for x in (y if isinstance(y, list) else [y])]   # 容错：个别回复多套了一层方括号
            for lab, ids in [(2, flat(gg)), (1, flat(ts))]:
                for n in ids:
                    n = int(n)
                    if 1 <= n <= 96: c, r = P96[n - 1]; out[r * NC + c] = lab
            return out
        out = {i: 0 for i in range(NC * NR)}
        for lab, rows in [(2, gg or {}), (1, ts or {})]:
            for r, iv in rows.items():
                for a, b in iv:
                    for c in range(int(a), int(b) + 1):
                        if 1 <= int(r) <= NR and 1 <= c <= NC: out[(int(r) - 1) * NC + c - 1] = lab
        return out
    except Exception: return None

def run(ids, mode, key, out, workers, cap):
    cfg = MODELS[key]; done = set()
    if out.exists(): done = {d["uuid"] for d in map(json.loads, out.open(encoding="utf-8")) if d["error"] is None and d["points"]}
    todo = [u for u in ids if u not in done]; lock = threading.Lock(); st = dict(c=0., n=0, bad=0)
    fo = out.open("a", encoding="utf-8")
    def work(u):
        if st["c"] > cap: return
        b64 = base64.b64encode(render(u, mode)).decode(); t0 = time.time(); resp = err = None
        body = {"model": cfg["model"], "temperature": 0, "max_tokens": 4000, **cfg["extra"], "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}}, {"type": "text", "text": PROMPT[mode]}]}]}
        for a in range(3):
            try:
                r = requests.post(cfg["url"], headers={"Authorization": "Bearer " + os.environ[cfg["key"]]}, json=body, timeout=240)
                if r.status_code != 200: raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
                resp = r.json(); err = None; break
            except Exception as e: err = str(e); time.sleep(5 * (a + 1))
        ch = resp["choices"][0] if resp else {}; text = (ch.get("message") or {}).get("content") or ""; us = (resp or {}).get("usage") or {}
        p = parse(text, mode); cost = ((us.get("prompt_tokens") or 0) * cfg["price_in"] + (us.get("completion_tokens") or 0) * cfg["price_out"]) / 1e6
        rec = dict(uuid=u, mode=mode, model=cfg["model"], points=p, raw=text, error=err, finish=ch.get("finish_reason"), prompt_tokens=us.get("prompt_tokens"),
                   completion_tokens=us.get("completion_tokens"), latency_s=round(time.time() - t0, 2), ts=time.strftime("%Y-%m-%d %H:%M:%S"))
        with lock:
            fo.write(json.dumps(rec, ensure_ascii=False) + "\n"); fo.flush(); st["c"] += cost; st["n"] += 1; st["bad"] += p is None
    with ThreadPoolExecutor(workers) as ex: list(ex.map(work, todo))
    print(f"{mode} {key}: 调用 {st['n']}，无有效结果 {st['bad']}，约 {st['c']:.3f} 元", flush=True)

if __name__ == "__main__":
    stage, mode, key = sys.argv[1:4]
    if stage == "pilot":
        ids = pd.read_csv(ROOT / "results/pilot/points_ref.csv").uuid.unique(); out = ROOT / f"results/pilot/points_{mode}_{key}.jsonl"
    else:
        ids = sorted(pd.read_csv(ROOT / "results/analysis_gt.csv").uuid); out = ROOT / f"results/points_{key}.jsonl"
    run(ids, mode, key, out, int(sys.argv[4]) if len(sys.argv) > 4 else 4, float(sys.argv[5]) if len(sys.argv) > 5 else 2.0)
