# -*- coding: utf-8 -*-
"""阶段 B：伪标签自训练的数据生成。

为什么需要
----------
训练语料（《榴花梦》《再生缘》《筆生花》精校本）是**字序完美、已标点**的；
而推理时的输入是**刻本 OCR 的无标点文字流**，存在三重分布差：

    1. 字形：刻本特有旧字/异体（「裏」「髮」「羣」…）
    2. 用字：OCR 误识（婭→姬、挑→挾、逢→蓬…）
    3. 字序：竖排双行小字与大字交错，OCR 后局部乱序
       （实测 CADAL《再生緣全傳》：「再生源全傅第四/玉翠水满犯不羞/损生一垒明樓」）

仅靠人工标点语料训练，模型没见过这种「脏」输入。伪标签自训练让模型
先在目标域上自己标注，再把**高置信部分**当作监督信号回灌。

关键设计：只采纳高置信伪标签
--------------------------------
低置信位置标记为 -100（ignore），不参与 loss，也不参与边界头 loss。
这样避免「用模型自己的错误教自己」——自训练退化的主因就是伪标签噪声。

产出
----
    work/pseudo/<name>.npz   x=int32 token id, y=int64 标签（-100 表示忽略）

用法
----
    python pseudo_label.py --model models/punct_bert_p8.pt \
        --out work/pseudo --conf 0.90 --min-run 2
"""
import config_paths as _cfg
import os
import re
import sys
import json
import glob
import argparse
import collections

import numpy as np
import torch
import torch.nn.functional as F

BASE = _cfg.BASE
sys.path.insert(0, BASE)

import train_punct_bert as T
from bert_fast import CharTokenizer
from transformers import AutoTokenizer

NEWBOOK = _cfg.NEWBOOK

LABELS = T.LABELS
NL = T.NL
RE_HAN = re.compile(r"[㐀-䶿一-鿿豈-﫿]")

# 目标域语料：真刻本 OCR 的无标点文字流
# 规则 = (标签, 一级目录名, 文件名正则)
# 用「全量扫描 + 规则归类」而非固定路径，避免目录改名/层级差异导致漏采。
TARGET_SOURCES = [
    ("再生緣全傳_CADAL", "再生緣全傳_CADAL_IA", None, r".*\.txt$"),
    ("再生緣NLC抄本", "再生緣_NLC892_抄本", None, r".*\.txt$"),
    ("鳳凰山", "鳳凰山", None, r".*\.txt$"),
    ("鳳雙飛全傳", "鳳雙飛全傳", None, r".*\.txt$"),
    ("來生福彈詞", "來生福彈詞", None, r".*\.txt$"),
    ("大紅袍福壽", "大紅袍_福壽全傳", None, r".*\.txt$"),
    ("雙珠鳳", "雙珠鳳_全傳", None, r".*\.txt$"),
    ("玉夔龍", "玉夔龍_全傳", None, r".*\.txt$"),
    ("落金扇", "落金扇", None, r".*\.txt$"),
    ("錦上花", "錦上花_CADAL", None, r".*\.txt$"),
    ("文武香球", "文武香球", None, r".*\.txt$"),
    ("玉钏缘OCR", "玉钏缘", None, r".*RapidOCR.*\.txt$"),
    ("榴花梦影印本", "榴花梦-李桂玉", None, r".*RapidOCR.*\.txt$"),
    ("天雨花刻本", "天雨花-陶贞怀", "清同治六年", r".*RapidOCR.*\.txt$"),
    ("天雨花排印本", "天雨花-陶贞怀", "民国二十三年", r".*RapidOCR.*\.txt$"),
]

# ---- 扩展目标域：竖排小字本的**列重建**文本 ----
# 竖排小字本的 RapidOCR 输出跨列交错（行长 2-9 字），
# 直接送模型会产出乱序文本的伪标签（噪声污染训练集）。
# 故先由 col_rebuild.py 按「每列固定字数」重切成列，
# 写出到 work/rebuild/<书名>/，再作为伪标签输入。
#
# 由 plan_expand_sources.py 自动生成（16 部 / 252 万字）。
REBUILD_DIR = os.path.join(BASE, "work", "rebuild")
if os.path.isdir(REBUILD_DIR):
    for _d in sorted(os.listdir(REBUILD_DIR)):
        if os.path.isdir(os.path.join(REBUILD_DIR, _d)):
            TARGET_SOURCES.append((_d, _d, None, r".*\.txt$"))


def scan_sources():
    """扫描新书根下全部 txt + work/rebuild/ 下的列重建文本，
    按 (一级目录, 二级目录, 文件名正则) 归类到目标域语料。"""
    all_txt = []
    for root, dirs, files in os.walk(NEWBOOK):
        # 跳过荣耀笔记（与刻本校对无关）
        dirs[:] = [d for d in dirs if d != "荣耀笔记-20261002-230532-txt-多文件"]
        for fn in files:
            if fn.lower().endswith(".txt"):
                all_txt.append(os.path.join(root, fn))

    # 列重建文本：其「一级目录」就是 work/rebuild/<label>
    if os.path.isdir(REBUILD_DIR):
        for label in os.listdir(REBUILD_DIR):
            d = os.path.join(REBUILD_DIR, label)
            if not os.path.isdir(d):
                continue
            for fn in os.listdir(d):
                if fn.lower().endswith(".txt"):
                    all_txt.append(os.path.join(d, fn))

    out = collections.defaultdict(list)
    # 已做列重建的书：只用重建版（原始版字序是乱的，不能用）
    rebuilt = set()
    if os.path.isdir(REBUILD_DIR):
        rebuilt = set(d for d in os.listdir(REBUILD_DIR)
                      if os.path.isdir(os.path.join(REBUILD_DIR, d)))
    for label, dirname, subdir, pat in TARGET_SOURCES:
        rx = re.compile(pat)
        for p in all_txt:
            # work/rebuild/<label>/ 下的文件：靠目录名判定
            if os.path.dirname(p) == os.path.join(REBUILD_DIR, dirname):
                if rx.match(os.path.basename(p)):
                    out[label].append(p)
                continue
            # 该书已列重建 -> 跳过原始目录版本（避免重复且字序乱）
            if dirname in rebuilt:
                continue
            rel = os.path.relpath(p, NEWBOOK)
            parts = rel.split(os.sep)
            if parts[0] != dirname:
                continue
            if subdir and not (len(parts) > 1 and subdir in parts[1]):
                continue
            if rx.match(os.path.basename(p)):
                out[label].append(p)
    return out


def read_text(p):
    s = open(p, encoding="utf-8", errors="ignore").read()
    # 去掉 RapidOCR 的页边界标记与「无识别文字」占位
    s = re.sub(r"=+\s*第\s*\d+\s*页\s*=+", "\n", s)
    s = s.replace("无识别文字", "")
    s = re.sub(r"[ \t　]+", "", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s


def to_chars(s):
    """只保留汉字与换行（与 encode() 的 token 流口径一致）。"""
    out = []
    for c in s:
        if c == "\n":
            out.append("\n")
        elif RE_HAN.match(c):
            out.append(c)
    return out


@torch.no_grad()
def infer_probs_legacy(model, tokenizer, chars, max_len=256, stride=224):
    """**历史参考实现**（逐窗 batch=1），保留用于等价性验证。

    注意：这里的窗口是 `s + max_len - 2`（254 字），
    与 bert_infer._char_probs 的 `s + max_len`（256 字）略有差异，
    两者都是合法的滑窗，边界字符的概率会略有不同。
    """
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    unk_id = tokenizer.unk_token_id

    n = len(chars)
    probs = np.zeros((n, NL), dtype=np.float32)
    valid = np.zeros(n, dtype=bool)

    s = 0
    while s < n:
        e = min(n, s + max_len - 2)
        chunk = chars[s:e]
        if len(chunk) < 4:
            break
        input_ids = [cls_id]
        head_pos = []
        for ch in chunk:
            if len(input_ids) >= max_len - 1:
                break
            if ch == "\n":
                input_ids.append(unk_id)
                head_pos.append(len(input_ids) - 1)
                continue
            t = tokenizer.tokenize(ch)
            if not t:
                continue
            ids = tokenizer.convert_tokens_to_ids(t)
            head_pos.append(len(input_ids))
            input_ids.extend(int(v) for v in ids)
        input_ids.append(sep_id)
        ids_t = torch.tensor([input_ids], dtype=torch.long)
        attn_t = torch.ones(1, len(input_ids), dtype=torch.long)
        lt, _lb = model(ids_t, attn_t)
        pt = F.softmax(lt[0], dim=-1).numpy()
        for ci, hp in enumerate(head_pos):
            if s + ci >= n:
                break
            probs[s + ci] = pt[hp]
            valid[s + ci] = True
        if e >= n:
            break
        s += stride
    return probs, valid


@torch.no_grad()
def infer_probs(model, tokenizer, chars, max_len=256, stride=224):
    """对字符流推理，返回 (probs[N,NL], head_pos 映射)。

    与 train_punct_bert.encode_batch 同构：标签挂在每个字符的首 subword 上。

    实现说明：走 bert_fast 的批量路径（逐字切分带缓存 + 窗口攒批），
    与历史逐窗实现**数值等价**（verify_fast.py 实测最大绝对误差 1.7e-6，
    argmax 一致率 1.000000），但 CPU 吞吐高约 1.2 倍。
    """
    from bert_fast import char_probs_batched
    tk = _TK_CACHE.get("tk")
    if tk is None or tk.tok is not tokenizer:
        tk = CharTokenizer(tokenizer)
        _TK_CACHE["tk"] = tk
    probs, valid = char_probs_batched(model, tokenizer, chars,
                                       max_len=max_len, stride=stride,
                                       batch=24, tk=tk)
    return probs, valid


@torch.no_grad()
def infer_probs_dual(model, tokenizer, chars, max_len=256, stride=224):
    """返回 (type_probs[N,5], bnd_probs[N,2], valid[N])。

    走 bert_fast 的批量路径（逐字切分带缓存 + 窗口攒批），
    与历史逐窗实现**数值等价**（verify_fast.py 实测最大绝对误差 1.7e-6，
    argmax 一致率 1.000000），但 CPU 吞吐高约 1.2 倍。

    2026-10-29：额外返回**边界头**概率 —— 伪标签的句界位置改由边界头
    决定（见 main 里的说明）。
    """
    from bert_fast import CharTokenizer
    from punct_decide import char_probs_dual
    tk = _TK_CACHE.get("tk")
    if tk is None or tk.tok is not tokenizer:
        tk = CharTokenizer(tokenizer)
        _TK_CACHE["tk"] = tk
    return char_probs_dual(model, tokenizer, chars,
                           max_len=max_len, stride=stride,
                           batch=24, tk=tk)


def decide_dual(tp, bp, bnd_thresh=0.60):
    """双头决策：边界头定位置，类型头定类型。"""
    from punct_decide import decide
    return decide(tp, bp, bnd_thresh=bnd_thresh)


_TK_CACHE = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(BASE, "models", "punct_bert_p8.pt"))
    ap.add_argument("--out", default=os.path.join(BASE, "work", "pseudo"))
    ap.add_argument("--conf", type=float, default=0.20,
                    help="采纳伪标签的**优势度**阈值 conf = p(标点) - p(NONE)")
    ap.add_argument("--min-gap", type=int, default=2,
                    help="两个采纳点之间的最小字符间隔（标点不会连着出现）")
    ap.add_argument("--bnd-thresh", type=float, default=0.60,
                    help="边界头阈值：p(bnd=1) >= 此值判为句界。"
                         "旧版用类型头 argmax（NONE 降权导致过度断句）")
    ap.add_argument("--limit-per-book", type=int, default=120000,
                    help="每本书最多取多少字")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--only", default=None,
                    help="逗号分隔的语料标签；只处理这些（调试用）")
    ap.add_argument("--max-files-per-book", type=int, default=0,
                    help="每本书最多取几个文件（0=不限，调试用）")
    ap.add_argument("--resume", action="store_true",
                    help="已存在的逐文件 npz 直接跳过（长跑中断可续）")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    os.makedirs(args.out, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(T.BERT_DIR)
    ck = torch.load(args.model, map_location="cpu", weights_only=False)
    model = T.BertPunct(T.BERT_DIR)
    model.load_state_dict(ck["state"])
    model.eval()
    print("模型: %s" % os.path.basename(args.model))

    # 全局词表：覆盖所有目标域用字
    vocab = {"\n": 0}
    records = []
    src_map = scan_sources()
    for name, _dirname, _subdir, _pat in TARGET_SOURCES:
        if args.only and name not in args.only.split(","):
            continue
        files = src_map.get(name, [])
        if not files:
            print("   ! 无文件: %s" % name)
            continue
        if args.max_files_per_book:
            files = files[:args.max_files_per_book]
        for p in files:
            chars = to_chars(read_text(p))
            if len(chars) < 2000:
                continue
            take = chars[:args.limit_per_book]
            records.append((name, os.path.basename(p), take))
            for c in take:
                if c not in vocab:
                    vocab[c] = len(vocab)
        print("   %-16s %d 文件" % (name, len(files)))

    print("共 %d 个文本片段，词表 %d" % (len(records), len(vocab)))
    with open(os.path.join(args.out, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False)

    total_chars = 0
    total_lbl = 0
    total_ign = 0
    n_done = 0
    n_skip = 0
    for i, (name, fn, chars) in enumerate(records):
        # ---- 输出文件名必须**逐文件唯一** ----
        # 历史 bug：dst 只按书名命名，且在逐文件循环内保存，
        # 于是同一本书的每个文件都覆盖前一个 —— 算过的伪标签 95% 被丢弃
        # （实测：处理 1251.9 万字，落盘只有 66.3 万字）。
        safe_book = re.sub(r"[^\w]", "_", name)
        safe_fn = re.sub(r"[^\w]", "_", os.path.splitext(fn)[0])[:40]
        dst = os.path.join(args.out, "%s__%03d_%s.npz" % (safe_book, i, safe_fn))
        if args.resume and os.path.exists(dst):
            try:
                z = np.load(dst, allow_pickle=True)
                x, y = z["x"], z["y"]
                n_done += len(x)
                total_lbl += int((y > 0).sum())
                total_ign += int((y < 0).sum())
                n_skip += 1
                continue
            except Exception:
                pass

        tp, bp, valid = infer_probs_dual(model, tokenizer, chars)
        # ---- 双头决策（2026-10-29 起）----
        #
        # 旧版用类型头 argmax 判定「这里有标点」。但类型头 NONE 类权重
        # 被压到 0.25 ⇒ 系统性偏向标点 ⇒ 伪标签**过度断句**。
        # 实测：伪标签的句界间隔分布里「间隔<=4」占 14.6%，
        # 而《榴花梦》韵句金标只有 0.1% —— 偏差被自标注**放大**了。
        #
        # 现在：句界位置由**边界头**决定（其训练目标未被权重扭曲），
        # 标点类型由类型头在 4 类标点中 argmax 决定。
        pred = decide_dual(tp, bp, bnd_thresh=args.bnd_thresh)
        p_none = tp[:, 0]
        pmax = tp.max(axis=1)

        # ---- 置信度判据（关键）----
        # 不能用「top-1 概率」当置信度：模型对「此处无标点」极其确信
        # （实测 pmax 中位 0.89、49% 的位置 ≥0.9，且绝大多数是 NONE），
        # 而标点预测的置信度反而偏低。用 pmax 过滤会把**所有标点预测
        # 全部滤掉**，只剩高置信的 NONE（实测采纳率 0.1% 的原因）。
        #
        # 正确判据：只在「预测为标点」的位置上，取
        #     conf = p(标点) - p(NONE)
        # 即标点相对「无标点」的**优势度**。
        conf = np.where(pred > 0, pmax - p_none, 0.0)

        y = np.full(len(chars), -100, dtype=np.int64)
        cand = [(float(conf[k]), k) for k in range(len(chars))
                if valid[k] and pred[k] > 0 and conf[k] >= args.conf]
        # 抑制：相邻采纳点过近时只保留最强的一个（标点不可能连着两个字符）
        cand.sort(reverse=True)
        picked = []
        for c, k in cand:
            if all(abs(k - q) > args.min_gap for _c2, q in picked):
                picked.append((c, k))
        for _c, k in picked:
            y[k] = pred[k]

        x = np.array([vocab.get(c, 0) for c in chars], dtype=np.int32)
        np.savez_compressed(dst, x=x, y=y)
        n_lbl = int((y > 0).sum())
        total_chars += len(chars)
        total_lbl += n_lbl
        total_ign += int((y < 0).sum())
        n_done += 1
        print("   [%3d/%3d] %-16s %-30s %7d 字  采纳 %6d (%.1f%%) 忽略 %6d"
              % (i + 1, len(records), name, fn[:28], len(chars), n_lbl,
                 100.0 * n_lbl / max(1, len(chars)), int((y < 0).sum())), flush=True)

    print("\n合计 %d 字，采纳伪标签 %d (%.1f%%)，忽略 %d (%.1f%%)"
          % (total_chars, total_lbl, 100.0 * total_lbl / max(1, total_chars),
             total_ign, 100.0 * total_ign / max(1, total_chars)))
    print("本次新算 %d 段 / 复用 %d 段" % (n_done, n_skip))
    # 落盘校验：逐文件 npz 数量与总体量必须对得上
    import glob as _glob
    got = 0
    got_lbl = 0
    for p in _glob.glob(os.path.join(args.out, "*.npz")):
        z = np.load(p, allow_pickle=True)
        got += len(z["x"])
        got_lbl += int((z["y"] > 0).sum())
    print("落盘校验：%d 个 npz，%d 字，%d 个采纳标签" % (len(_glob.glob(os.path.join(args.out, "*.npz"))), got, got_lbl))


if __name__ == "__main__":
    main()
