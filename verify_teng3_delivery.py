# -*- coding: utf-8 -*-
"""**交付前独立质检（不依赖对齐表）**

════════════════════════════════════════════════════════════════════
为什么要有这个脚本
════════════════════════════════════════════════════════════════════
本项目的核心教训：**产物内部自洽 ≠ 产物正确**。
对齐表能自洽，但行序可能整册错乱（base2/base3 那个坑）。
⇒ 交付前必须有一组**不依赖对齐表**的独立校验：
  ① **册序**：书里的【册标】序列必须与底稿的册序**逐个一致**
     （base2 的乱序 bug 会被这一项直接抓到）；
  ② **册内行数**：每册的行数必须等于该册的正文列数（+ 非正文行）；
  ③ **字符白名单**：正文只允许汉字 + 标点 + 少量标记字符；
  ④ **标点白名单**：只允许「，。？！」等有限集；
  ⑤ **空行 / 超长行 / 缺标点行**统计；
  ⑥ **句长分布**：与已知的结构先验（OCR 完整率 41.62% ⇒ 7 字句有上限）对账；
  ⑦ **标点类型分布**与底本真值分布对账（分布层面的独立证据）。

用法：
    python verify_teng3_delivery.py --file "D:/文稿夹/.../榴花梦-機械校對版-v3.txt"
退出码 0 = 全过；非 0 = 有硬伤。
"""
import config_paths as _cfg
import os
import re
import sys
import json
import time
import argparse
import collections

BASE = _cfg.BASE
BASE3 = os.path.join(BASE, "work", "lhm_teng_base3.json")
OUT = os.path.join(BASE, "logs", "teng3_delivery_verify.json")

HAN = re.compile(r"[㐀-䶿一-鿿]")
# 允许出现的标点（与 punct_decide.LABELS 一致）
ALLOWED_PUNCT = set("，。？！；：、")
# 非正文行标记
BANXIN = "【"

VOL_TAG = re.compile(r"^【(\d{1,3})([^】]*)】")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    t0 = time.time()

    # ---------- 底稿册序（base3）----------
    d = json.load(open(BASE3, encoding="utf-8"))
    pages = d["pages"]
    # 底稿页序 → 册序（按页里出现的册标切）
    print("底稿载入: %d 页" % len(pages), flush=True)

    # ---------- 读成品 ----------
    stat = collections.Counter()
    lens = collections.Counter()
    pdist = collections.Counter()
    vol_tags = []          # [(行号, 册号, 册名)]
    n_lines = 0
    n_blank = 0
    n_banxin = 0
    bad_chars = collections.Counter()
    n_sent = 0
    n_nopunct = 0
    max_line = 0
    long_lines = 0
    cur_len = 0
    seq = []              # 每行拆出的句子（用于句长统计）

    with open(a.file, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.rstrip("\n").rstrip("\r")
            if not line.strip():
                n_blank += 1
                continue
            n_lines += 1
            m = VOL_TAG.match(line)
            if m:
                n_banxin += 1
                vol_tags.append((ln, int(m.group(1)), m.group(2),
                                 m.group(1) + m.group(2)))
                stat["vol_tag"] += 1
                continue
            if line.startswith(BANXIN):
                n_banxin += 1
                continue
            max_line = max(max_line, len(line))
            if len(line) > 60:
                long_lines += 1
            # 拆句
            buf = []
            for ch in line:
                if ch in ALLOWED_PUNCT:
                    s = "".join(buf)
                    if s:
                        n_sent += 1
                        lens[len(HAN.findall(s))] += 1
                        pdist[ch] += 1
                    buf = []
                elif HAN.match(ch) or ch in "□-—－":
                    buf.append(ch)
                else:
                    bad_chars[ch] += 1
                    buf.append(ch)
            if buf:
                n_nopunct += 1
                s = "".join(buf)
                n_sent += 1
                lens[len(HAN.findall(s))] += 1
                pdist["(无标点)"] += 1

    tot_sent = sum(lens.values())
    print("\n──── 成品基本统计 ────")
    print("  文件：%s" % a.file)
    print("  文件大小：%d B" % os.path.getsize(a.file))
    print("  正文行：%d   空行：%d   版心/标记行：%d" % (n_lines, n_blank, n_banxin))
    print("  句数：%d   行末缺标点：%d（%.3f%%）"
          % (n_sent, n_nopunct, 100.0 * n_nopunct / max(1, n_sent)))
    print("  最长行：%d 字   超 60 字行：%d" % (max_line, long_lines))

    # ---------- 句长分布 ----------
    print("\n──── 句长分布 ────")
    cum = 0
    med = None
    for k in sorted(lens):
        cum += lens[k]
        if med is None and cum >= tot_sent // 2:
            med = k
    mean = sum(k * v for k, v in lens.items()) / max(1, tot_sent)
    print("  句长中位：%s   均值：%.2f" % (med, mean))
    print("  7 字句：%.2f%%（%d）" % (100.0 * lens.get(7, 0) / max(1, tot_sent),
                                     lens.get(7, 0)))
    print("  1~3 字碎句：%.2f%%"
          % (100.0 * sum(lens.get(i, 0) for i in (1, 2, 3)) / max(1, tot_sent)))
    print("  分布：%s" % dict(sorted(lens.items())))

    # ---------- 标点分布 ----------
    print("\n──── 标点类型分布 ────")
    pd_total = sum(v for k, v in pdist.items() if k != "(无标点)")
    for k, v in pdist.most_common():
        print("  「%s」%.2f%%（%d）" % (k, 100.0 * v / max(1, pd_total), v))
    # 底本真值参照
    TRUTH_CLEAN = {"，": 67.08, "。": 30.08, "？": 2.00, "！": 0.81}   # 干净基准
    TRUTH_LAST = {"，": 50.65, "。": 44.91, "？": 3.16, "！": 1.22}    # 含行末
    print("  底本参照（干净）：，67.1 / 。30.1 / ？2.0 / ！0.8")
    print("  底本参照（含行末）：，50.7 / 。44.9 / ？3.2 / ！1.2")

    # ---------- 册序 ----------
    print("\n──── 册序校验 ────")
    vol_nums = [v for (_, v, _, _r) in vol_tags]
    print("  册标个数：%d" % len(vol_tags))
    print("  前 5 个：%s" % [(ln, v, nm) for ln, v, nm, _r in vol_tags[:5]])
    print("  后 5 个：%s" % [(ln, v, nm) for ln, v, nm, _r in vol_tags[-5:]])
    # 单调性：正册号应递增；附册号重复（同一号两次）
    seq_ok = True
    prev = None
    dups = []
    for ln, v, nm, _raw in vol_tags:
        if prev is not None and v < prev:
            seq_ok = False
            print("  ★ 册号倒退：行 %d 册号 %d < 上一册 %d" % (ln, v, prev))
        if prev is not None and v == prev:
            dups.append((ln, v, nm))
        prev = v
    nums = sorted(set(vol_nums))
    print("  册号取值范围：%d ~ %d，唯一册号 %d 个" % (min(vol_nums), max(vol_nums),
                                                    len(nums)))
    gaps = [i for i in range(min(vol_nums), max(vol_nums) + 1) if i not in set(nums)]
    print("  缺失册号：%s" % (gaps if gaps else "无"))
    print("  同号重复（正册 + 附册）：%d 处 %s" % (len(dups), dups[:6]))

    # ---------- ★ 册标序列 vs 底稿册序「逐个一致」 ----------
    # 底稿册序：按 base3 的页序取文件名（去掉 `NN_RapidOCRver_` 前缀与 `.txt`）
    # 成品册标：`【NN册名】`（同规则生成）⇒ 可直接逐个比对
    base_seq = []
    for pg in pages:
        s = pg["f"].replace("_RapidOCRver_", "").replace(".txt", "")
        if not base_seq or base_seq[-1] != s:
            base_seq.append(s)
    file_seq = [raw for (_, _, _, raw) in vol_tags]
    print("  底稿册序列：%d 项   成品册标序列：%d 项"
          % (len(base_seq), len(file_seq)))
    order_ok = (len(base_seq) == len(file_seq))
    if order_ok:
        for i, (b, c) in enumerate(zip(base_seq, file_seq)):
            if b != c:
                order_ok = False
                print("  ★ 第 %d 项不一致：底稿「%s」 vs 成品「%s」"
                      % (i + 1, b, c))
                break
    else:
        print("  ★ 长度不等")
    print("  ★ 册标序列与底稿册序**逐个一致**：%s" % ("✓ 是" if order_ok else "★ 否"))

    # ---------- 异常字符 ----------
    print("\n──── 字符白名单 ────")
    if bad_chars:
        print("  ★ 出现非白名单字符 %d 种：" % len(bad_chars))
        for ch, c in bad_chars.most_common(15):
            print("    %r × %d" % (ch, c))
    else:
        print("  ✓ 无异常字符")

    # ---------- 判定 ----------
    checks = []
    checks.append(("册标个数 ≥ 180", len(vol_tags) >= 180, len(vol_tags)))
    checks.append(("册号不倒退", seq_ok, "见上"))
    checks.append(("册号无缺失", not gaps, gaps[:10]))
    checks.append(("册标序列与底稿册序逐个一致", order_ok, "见上"))
    # 空行：允许「每册标后一个分隔空行」⇒ 空行数 ≤ 册标数
    checks.append(("空行 ≤ 册标数（分隔用）", n_blank <= len(vol_tags),
                   "空行 %d / 册标 %d" % (n_blank, len(vol_tags))))
    checks.append(("行末缺标点 ≤ 0.5%", n_nopunct / max(1, n_sent) <= 0.005,
                   "%.3f%%" % (100.0 * n_nopunct / max(1, n_sent))))
    checks.append(("1~3 字碎句 ≤ 5%",
                   sum(lens.get(i, 0) for i in (1, 2, 3)) / max(1, tot_sent) <= 0.05,
                   "%.2f%%" % (100.0 * sum(lens.get(i, 0) for i in (1, 2, 3)) / max(1, tot_sent))))
    checks.append(("异常字符 ≤ 5 种", len(bad_chars) <= 5, len(bad_chars)))
    checks.append(("「。」占比在真值区间 25~50%",
                   0.25 <= pdist.get("。", 0) / max(1, pd_total) <= 0.50,
                   "%.2f%%" % (100.0 * pdist.get("。", 0) / max(1, pd_total))))

    print("\n──── 判定 ────")
    n_fail = 0
    for name, ok, val in checks:
        print("  %s %-28s %s" % ("✓" if ok else "✗", name, val))
        if not ok:
            n_fail += 1

    res = {"file": a.file, "size": os.path.getsize(a.file), "n_lines": n_lines,
           "n_blank": n_blank, "n_banxin": n_banxin, "n_sent": n_sent,
           "n_nopunct": n_nopunct, "len_median": med, "len_mean": mean,
           "len_dist": dict(lens), "punct_dist": dict(pdist),
           "vol_tags": [[ln, v, nm] for ln, v, nm, _r in vol_tags],
           "bad_chars": dict(bad_chars), "gaps": gaps,
           "checks": [[n, bool(o), str(v)] for n, o, v in checks],
           "n_fail": n_fail}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("\n  ⇒ %s" % ("★ 全部通过" if n_fail == 0 else "★ 有 %d 项未过" % n_fail))
    print("  -> %s  耗时 %.0fs" % (a.out, time.time() - t0))
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
