# -*- coding: utf-8 -*-
"""E-91：D-② 待人工条目的 **① LLM 通道** 裁决器。

对象：`work/d_model_verdict_final.tsv` 中 `final_conf == "待人工"` 的条目
      （实测 21,012 条）——单字裁图的字形证据不足以判「哪边正」。

判据设计（与人的校勘判断对齐）：
  给 LLM 三样东西：**字图**（该字格的原图）、**上下文**（刻本侧前后各若干字）、
  **两个候选**（dc = 刻本 OCR 字 / nc = 整理本正字），
  问它「这个字在刻本上更像哪一个？」，输出 A/B/无法判断。

★ 前置条件（需用户操作，见交接文档）：
  1) 在 WorkBuddy 里**注册一个云服务应用**（免密钥 LLM 通道）；
     拿到 `applicationId`（形如 `wbapp_xxxx`）；
  2) 用工具 `mcp__genie-baas__workbuddy_cloudservice_llm_list_models`
     查可用模型（选支持 images 的多模态模型最好——字图是关键证据）；
  3) 把 applicationId 写进 `work/llm_conf.json`（见下方模板）。

用法：
  # ① 离线自测（不调 API，检查输入包与 prompt 是否正常）
  python build_d_llm_adjudicate.py --dry-run --limit 5
  # ② 正式跑（需要 work/llm_conf.json）
  python build_d_llm_adjudicate.py --limit 200
"""
import config_paths as _cfg
import argparse
import base64
import csv
import io
import json
import os
import re
import sys
import time
from collections import Counter

import numpy as np
from PIL import Image

BASE = _cfg.BASE
sys.path.insert(0, BASE)

HAN = re.compile(r"[\u4e00-\u9fff]")
INK = 150
VERD = os.path.join(BASE, "work", "d_model_verdict_final.tsv")
CONF = os.path.join(BASE, "work", "llm_conf.json")
OUT_TSV = os.path.join(BASE, "work", "d_llm_verdict.tsv")
OUT_JSON = os.path.join(BASE, "work", "d_llm_verdict.json")
CROP_DIR = os.path.join(BASE, "work", "d_llm_crops")

PROMPT = """你是古籍校勘专家。下面是清刻本《新刻玉釧緣全傳》的一个字格，以及它所在的上下文。

【上下文（刻本侧，竖排从右至左）】
……{ctx}……

【候选】
　A（刻本 OCR 识别结果）：{dc}
　B（1987 整理本正字，简体转繁）：{nc}

【问题】
这个字格在刻本上**实际刻的是哪个字**？请只依据字形判断：
　1) 若字形明确是 B（整理本为正，刻本此处是讹字或异体）→ 答 B
　2) 若字形明确是 A（刻本为正，整理本此处改动了）→ 答 A
　3) 若字形模糊、笔画不全、无法判断，或 A、B 都不像 → 答 U

严格只输出一个字母：A、B 或 U。不要解释。"""


def build_crops(limit=None):
    """裁出待人工条目的字格图（与裁决完全同口径）+ 上下文。"""
    import build_ft_dataset as BFD
    import ocr_tyh_jie_mp as M
    rec, refs, cells_map, npages = BFD.rebuild_stream_ft()
    print("新域流 %d 字（%d 页）" % (len(rec), npages), flush=True)

    rows = []
    with open(VERD, encoding="utf-8") as f:
        r = csv.reader(f, delimiter="\t")
        h = next(r)
        for x in r:
            rows.append(x)
    I = lambda k: h.index(k)
    pend = [x for x in rows if x[I("final_conf")] == "待人工"]
    if limit:
        pend = pend[:limit]
    print("待人工 %d 条" % len(pend), flush=True)

    os.makedirs(CROP_DIR, exist_ok=True)
    pc_g, pc_f, pc_j = {}, {}, {}

    def page_img(page):
        if page not in pc_g:
            png = os.path.join(BASE, "books", "yuchuanyuan_ft", "img", "s100",
                               "p%05d.png" % page)
            if os.path.exists(png):
                pc_g[page] = np.array(Image.open(png).convert("L"))
            else:
                pc_g[page] = None
            if pc_g[page] is not None:
                M.calibrate_ink(pc_g[page])
                pc_f[page] = M.find_frame(pc_g[page])
        return pc_g.get(page)

    def page_json(page):
        if page not in pc_j:
            pc_j[page] = json.load(open(os.path.join(
                BASE, "books", "yuchuanyuan_ft", "ocr", "p%04d.json" % page),
                encoding="utf-8"))
        return pc_j[page]

    def crop_at(rp):
        page, col, gi = refs[rp]
        page = int(page)
        g = page_img(page)
        if g is None:
            return None
        cols = sorted(page_json(page).get("items", []), key=lambda x: -x["ox"])
        if col >= len(cols):
            return None
        cells = cols[col].get("_cells", [])
        if gi >= len(cells):
            return None
        aa, bb = cells[gi]
        if bb - aa < 12:
            return None
        it = cols[col]
        x0 = int(it["ox"] - it["rx1"] / 2)
        x1 = int(it["ox"] + it["rx1"] / 2)
        top, bottom, _, _ = pc_f[page]
        crop = g[top + 29 + aa:top + 29 + bb, max(0, x0):x1]
        if crop.size == 0 or (crop < 150).mean() < 0.03:
            return None
        return crop

    items = []
    n_fail = 0
    for i, x in enumerate(pend):
        rp = int(x[I("rec_pos")])
        crop = crop_at(rp)
        if crop is None:
            n_fail += 1
            continue
        fn = "llm_%06d.png" % i
        Image.fromarray(crop).save(os.path.join(CROP_DIR, fn))
        s, e = max(0, rp - 12), min(len(rec), rp + 13)
        ctx = rec[s:e]
        items.append(dict(idx=i, rec_pos=rp, dc=x[I("dc")], nc=x[I("nc")],
                          argmax=x[I("argmax")], margin=x[I("margin")],
                          img=fn, ctx=ctx))
        if (i + 1) % 500 == 0:
            print("  已裁 %d/%d（%.0fs）" % (i + 1, len(pend), time.time() - t0),
                  flush=True)
    print("裁图完成 %d 张（失败 %d）→ %s"
          % (len(items), n_fail, CROP_DIR), flush=True)
    return items


def main():
    global t0
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true",
                    help="只生成输入包与 prompt，不调 API")
    ap.add_argument("--out-tsv", default=OUT_TSV)
    ap.add_argument("--out-json", default=OUT_JSON)
    a = ap.parse_args()

    items = build_crops(a.limit or None)
    if not items:
        print("★ 无可处理条目")
        return

    # ---- 写输入包（便于离线审阅 / 换模型重跑）----
    inp = os.path.join(BASE, "work", "d_llm_input.jsonl")
    with open(inp, "w", encoding="utf-8", newline="\n") as f:
        for it in items:
            f.write(json.dumps(dict(idx=it["idx"], rec_pos=it["rec_pos"],
                                    dc=it["dc"], nc=it["nc"],
                                    img=it["img"], ctx=it["ctx"],
                                    prompt=PROMPT.format(ctx=it["ctx"],
                                                         dc=it["dc"],
                                                         nc=it["nc"])),
                               ensure_ascii=False) + "\n")
    print("输入包 -> %s（%d 条）" % (inp, len(items)), flush=True)
    print("示例 prompt：\n%s"
          % PROMPT.format(ctx=items[0]["ctx"], dc=items[0]["dc"],
                          nc=items[0]["nc"]), flush=True)

    if a.dry_run:
        print("\n[dry-run] 未调用 API。要正式跑请先配置 %s" % CONF)
        return 0

    if not os.path.exists(CONF):
        print("★ 缺少配置文件 %s（需 applicationId 与 model）" % CONF)
        return 2
    conf = json.load(open(CONF, encoding="utf-8"))
    app_id = conf.get("applicationId")
    model = conf.get("model")
    if not app_id or not model:
        print("★ 配置需含 applicationId 与 model")
        return 2

    # ---- 调云服务 LLM ----
    results = []
    stat = Counter()
    for it in items:
        img_path = os.path.join(CROP_DIR, it["img"])
        b64 = base64.b64encode(open(img_path, "rb").read()).decode()
        try:
            ans = call_llm(app_id, model, it["prompt"], b64, conf)
        except Exception as e:
            stat["error"] += 1
            print("  ★ p%d 调用失败：%r" % (it["rec_pos"], e), flush=True)
            continue
        ans = (ans or "").strip().upper()
        v = ans[0] if ans else "U"
        if v == "A":
            verdict = "整讹刻正"
        elif v == "B":
            verdict = "刻讹整正"
        else:
            verdict = "待人工"
        stat[v] += 1
        stat["verdict_" + verdict] += 1
        results.append([it["rec_pos"], it["dc"], it["nc"], v, verdict, it["img"]])
        if len(results) % 50 == 0:
            print("  已裁决 %d/%d（%.0fs）" % (len(results), len(items),
                                             time.time() - t0), flush=True)

    with open(a.out_tsv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["rec_pos", "dc", "nc", "llm_choice", "verdict", "img"])
        w.writerows(results)
    json.dump(dict(n=len(results), stat=dict(stat), model=model),
              open(a.out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n=== LLM 裁决 n=%d ===" % len(results))
    print("  A(刻本为正) %d｜B(整理本为正) %d｜U(不可判) %d"
          % (stat["A"], stat["B"], stat["U"]))
    print("-> %s" % a.out_tsv)
    return 0


def call_llm(app_id, model, prompt, img_b64, conf):
    """调 WorkBuddy 云服务 LLM（免密钥通道）。

    ★ 具体端点以 `workbuddy_cloudservice_llm_list_models` 返回的模型目录为准；
      本函数为占位实现，接入时按实际 SDK/HTTP 形态补齐即可。
    """
    from workbuddy_cloud import chat   # 由用户接入时提供
    return chat(app_id=app_id, model=model, prompt=prompt,
                 images=[img_b64], **conf.get("params", {}))


if __name__ == "__main__":
    sys.exit(main())
