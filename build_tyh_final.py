# -*- coding: utf-8 -*-
"""《天雨花》成品生成 —— 阶段 4（加标点 + 排版）

排印本 1934 版本身无标点（实测标点占比 0.1%，且全为误识），
故标点由阶段 4 的模型补齐 —— 与《筆生花》流程一致。

标点后端复用《筆生花》已验证的 RoBERTa（句号 32.9% / 逗号 64.8%），
不可用时退回 BiLSTM。

输入：work/book_base.json
输出：D:\\文稿夹\\新书\\天雨花-機械校對版.txt
"""
import os, re, sys, json, time, collections

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)

WORK = os.path.join(BASE, "books", "tianyuhua_pai")
BASE_JSON = os.path.join(WORK, "work", "book_base.json")
OUT = r"D:\文稿夹\新书\天雨花-機械校對版.txt"
REPORT = os.path.join(WORK, "work", "build_report.json")

RE_HUI = re.compile(r"^第[0-9一二三四五六七八九十百零两]+回")

HEADER = [
    "【機械校對版說明】",
    "本稿以《天雨花》（1934 年標點排印本，四卷 60 回）為文字骨架，",
    "經繁體中文 OCR 模型（ch_PP-OCRv4）逐頁識別（978 頁），",
    "回目結構由卷首目次頁的版面序重建（60 回回目與對聯全數恢復），",
    "再以明清白話小說標點模型補入標點。",
    "",
    "與影印原件的差異：",
    "　一、書名與卷次題名已單獨成行；",
    "　二、回目及對聯以卷首目次頁為準，並與正文回目行互校；",
    "　三、原文無標點，標點係依上下文語意模型補入。",
    "",
    "仍屬機器識別，形近字與繁簡異體錯誤在所難免，引用前請核對原件。",
    "",
    "————————————————————————",
    "",
]


def load_backend(kind="auto"):
    bert = None
    nn = None
    if kind in ("auto", "bert"):
        try:
            import bert_infer
            bp = bert_infer.BertPredictor(
                path=os.path.join(BASE, "models", "punct_bert_p3.pt"))
            if bp.ok:
                bert = bp
            else:
                print("RoBERTa 权重不可用 (ok=False)")
        except Exception as e:
            print("RoBERTa 加载失败: %r" % (e,))
    if bert is None and kind in ("auto", "nn"):
        try:
            import nn_infer
            nn = nn_infer.NNPredictor()
        except Exception as e:
            print("BiLSTM 加载失败: %r" % (e,))
    # 硬保护：标点后端缺失时不得继续输出（全句号会把成品毁掉）
    if bert is None and nn is None:
        raise SystemExit("标点后端不可用，已中止（避免输出全句号的坏成品）。"
                         "请检查 models/ 下的权重文件。")
    return bert, nn


def render(chapters, backend, out_path):
    lines = []
    buf = []
    verse_run = []

    def flush_prose():
        if buf:
            lines.append("　　" + "".join(buf))
            buf.clear()

    def flush_verse():
        if verse_run:
            for t in verse_run:
                lines.append("　　" + t)
            verse_run.clear()

    punct_dist = collections.Counter()

    for ch in chapters:
        flush_prose(); flush_verse()
        n = ch["n"]
        title = (ch.get("title") or "").strip()
        lian = ch.get("lian") or []
        tiyi = ch.get("tiyi") or []

        # 回目行
        if title:
            lines.append(title)
        for x in tiyi:
            if x.strip():
                lines.append("　　" + x.strip())
        # 联句（每联一行）
        for x in lian:
            if x.strip():
                lines.append("　　" + x.strip())

        # 正文：逐页段落 -> 展平为单元序列，交给模型加标点
        units = []
        for para in ch["paras"]:
            for t in para:
                t = t.strip()
                if not t:
                    continue
                if RE_HUI.match(t):
                    continue
                units.append(t)
        if not units:
            continue
        if backend is not None:
            labeled = backend.predict_units([(u, "") for u in units])
        else:
            labeled = [(u, "。") for u in units]

        for text, p in labeled:
            t = text.strip()
            if not t:
                continue
            punct_dist[p] += 1
            if len(t) == 7:
                flush_prose()
                verse_run.append(t + p)
                continue
            flush_verse()
            buf.append(t + p)
            if p == "。":
                flush_prose()
        flush_prose(); flush_verse()

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(HEADER))
        f.write("\n".join(lines))
        f.write("\n")
    return len(lines), punct_dist


def main(kind="auto"):
    d = json.load(open(BASE_JSON, encoding="utf-8"))
    chapters = d["chapters"]
    bert, nn = load_backend(kind)
    backend = bert if bert is not None else nn
    print("标点后端:", "RoBERTa" if bert is not None else
          ("BiLSTM" if nn is not None else "无（全部置句号）"))

    t0 = time.time()
    nlines, pd = render(chapters, backend, OUT)
    dt = (time.time() - t0) / 60

    nchar = sum(len(t) for c in chapters for p in c["paras"] for t in p)
    tot = sum(pd.values()) or 1
    rep = {
        "chapters": len(chapters),
        "chars": nchar,
        "lines": nlines,
        "minutes": round(dt, 1),
        "punct_dist": {k: "%d(%.1f%%)" % (v, v * 100.0 / tot)
                       for k, v in pd.most_common()},
        "backend": "RoBERTa" if bert is not None else
                   ("BiLSTM" if nn is not None else "none"),
    }
    json.dump(rep, open(REPORT, "w", encoding="utf-8"), ensure_ascii=False,
              indent=1)
    print("输出 %d 行, %d 字 (%.1f min) -> %s" % (nlines, nchar, dt, OUT))
    print("标点分布:", rep["punct_dist"])


if __name__ == "__main__":
    # 支持两种写法：
    #   python build_tyh_final.py bert
    #   python build_tyh_final.py --backend bert
    _args = [a for a in sys.argv[1:] if not a.startswith("-")]
    _kind = "auto"
    if _args:
        _kind = _args[0]
    else:
        for _i, _a in enumerate(sys.argv[1:]):
            if _a in ("--backend", "-b") and _i + 2 <= len(sys.argv[1:]):
                _kind = sys.argv[1:][_i + 1]
                break
    print("标点后端参数:", _kind)
    main(_kind)
