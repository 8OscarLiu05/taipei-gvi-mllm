"""调用多模态大模型估计街景图片中的植被占比（零样本）。
用法: python code/05_vlm_measure.py <模型键> <样本csv> [重复次数]
模型键: doubao_pro / doubao_lite / glm_flash
输出: results/vlm_<模型键>.jsonl （每次调用一行，含 token 用量、耗时、原始回复）"""
import sys, os, json, time, base64, re, requests, pandas as pd
from common import ROOT

MODELS = {  # 价格：元 / 百万 token（2026-12-08 核实自官方文档，短上下文档位）
    "doubao_pro":  dict(url="https://ark.cn-beijing.volces.com/api/v3/chat/completions", key="ARK_API_KEY",
                        model="doubao-seed-2-1-pro-260915", price_in=6.0, price_out=30.0, extra={"thinking": {"type": "disabled"}}),
    "doubao_lite": dict(url="https://ark.cn-beijing.volces.com/api/v3/chat/completions", key="ARK_API_KEY",
                        model="doubao-seed-2-1-lite-260915", price_in=0.8, price_out=2.7, extra={"thinking": {"type": "disabled"}}),
    "glm_flash":   dict(url="https://open.bigmodel.cn/api/paas/v4/chat/completions", key="ZHIPU_API_KEY",
                        model="glm-5.3-flash", price_in=0.8, price_out=2.8, extra={"reasoning_effort": "low"}),  # 该模型不支持关闭思考，只能设为最低档
    "glm_54":      dict(url="https://open.bigmodel.cn/api/paas/v4/chat/completions", key="ZHIPU_API_KEY",
                        model="glm-5.4", price_in=8.0, price_out=28.0, extra={"reasoning_effort": "low"}),  # 旗舰，同样不支持关闭思考,
}

PROMPT = """你是城市街景分析专家。请估计这张街景图片中，各类植被在整幅画面中所占的像素面积百分比（0–100）。
- trees_shrubs：乔木和灌木（树冠、树叶、树篱、灌丛）
- grass_ground：草地及其他贴地的植被（草坪、地被植物）
只计算真实植物；绿色的墙面、招牌、车辆等不算。被遮挡、看不到的部分不算。
只输出一个 JSON 对象，不要输出其他任何文字，格式如下：
{"trees_shrubs": 数字, "grass_ground": 数字}"""

def call(cfg, img_b64):
    body = {"model": cfg["model"], "temperature": 0, "max_tokens": 1000, **cfg["extra"],
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + img_b64}},
                {"type": "text", "text": PROMPT}]}]}
    r = requests.post(cfg["url"], headers={"Authorization": "Bearer " + os.environ[cfg["key"]]}, json=body, timeout=120)
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
    return r.json()

def parse(text):
    m = re.search(r"\{.*?\}", text, re.S)
    try:
        d = json.loads(m.group(0))
        ts = next(v for k, v in d.items() if k.startswith("tree"))   # 容错：模型偶尔拼错键名（试点中出现过 "trees_shrbs"）
        gg = next(v for k, v in d.items() if k.startswith("grass"))
        return float(ts), float(gg)
    except Exception:
        return None, None

if __name__ == "__main__":
    # 用法: python code/05_vlm_measure.py <模型键> <样本csv> [重复次数] [并发数] [本次费用上限(元)]
    import threading
    from concurrent.futures import ThreadPoolExecutor
    key, csv = sys.argv[1], sys.argv[2]
    reps = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    cap = float(sys.argv[5]) if len(sys.argv) > 5 else 5.0
    cfg = MODELS[key]; df = pd.read_csv(ROOT / csv)
    (ROOT / "results").mkdir(exist_ok=True); out = ROOT / f"results/vlm_{key}.jsonl"
    done = set()
    if out.exists():
        for l in out.open(encoding="utf-8"):
            d = json.loads(l)
            if d["error"] is None: done.add((d["uuid"], d["rep"]))
    tasks = [(rep, u) for rep in range(reps) for u in df.uuid
             if (u, rep) not in done and (ROOT / f"images/{u}.jpg").exists()]
    print(f"[{key}] 待调用 {len(tasks)} 次（已完成 {len(done)}），并发 {workers}，费用上限 {cap} 元", flush=True)
    lock = threading.Lock(); st = dict(tin=0, tout=0, n=0, err=0, stop=False)
    fo = out.open("a", encoding="utf-8")
    def work(t):
        rep, u = t
        if st["stop"]: return
        b64 = base64.b64encode((ROOT / f"images/{u}.jpg").read_bytes()).decode()
        t0 = time.time(); resp = err = None
        for attempt in range(3):   # 限流或网络错误时退避重试
            try:
                resp = call(cfg, b64); err = None; break
            except Exception as e:
                err = str(e); time.sleep(5 * (attempt + 1))
        text = resp["choices"][0]["message"].get("content", "") if resp else ""
        us = (resp or {}).get("usage", {}) or {}
        ts, gg = parse(text)
        rec = dict(uuid=u, rep=rep, model=cfg["model"], trees_shrubs=ts, grass_ground=gg, raw=text, error=err,
                   prompt_tokens=us.get("prompt_tokens"), completion_tokens=us.get("completion_tokens"),
                   reasoning_tokens=(us.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                   latency_s=round(time.time() - t0, 2), ts=time.strftime("%Y-%m-%d %H:%M:%S"))
        with lock:
            fo.write(json.dumps(rec, ensure_ascii=False) + "\n"); fo.flush()
            st["tin"] += rec["prompt_tokens"] or 0; st["tout"] += rec["completion_tokens"] or 0; st["n"] += 1; st["err"] += err is not None
            cost = st["tin"] / 1e6 * cfg["price_in"] + st["tout"] / 1e6 * cfg["price_out"]
            if st["n"] % 200 == 0 or err:
                print(f"[{key}] {st['n']}/{len(tasks)} 失败{st['err']} 累计约 {cost:.2f} 元" + (f" 最近错误: {err[:150]}" if err else ""), flush=True)
            if cost > cap and not st["stop"]:
                st["stop"] = True; print(f"[{key}] 已达费用上限 {cap} 元，停止。重新运行即可从断点继续。", flush=True)
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(work, tasks))
    fo.close()
    if st["n"]:
        cost = st["tin"] / 1e6 * cfg["price_in"] + st["tout"] / 1e6 * cfg["price_out"]
        print(f"\n== {key}: {st['n']} 次调用, 失败 {st['err']}, 平均输入 {st['tin']/st['n']:.0f} / 输出 {st['tout']/st['n']:.0f} token, 本次花费约 {cost:.2f} 元")
