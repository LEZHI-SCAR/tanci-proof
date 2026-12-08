# -*- coding: utf-8 -*-
"""D-⑦（终版）：**位置级**繁体还原 —— 以校记逐位置定案，严格按 D-⑤ 口径。

判据（每个刻本字位置独立判定）
  ① 校记里该位置是「伪异文」（s2t(刻字)==整理本字 且 不同）
        ⇒ 刻本原字就是这个字 ⇒ **写成规范繁体**（整理本侧那个字）
  ② 刻字是**纯简体**（本身不是合法繁体形，语料可证）且整理本侧是别的字
        ⇒ 刻本原字是 s2t(刻字) ⇒ **还原**（这是 OCR 把繁体误识成简体）
  ③ 刻字是**歧义字**（云/于/后/干/面/里/发/划/托/采/台/征/占/几/群/准/游…，
     本身也是合法繁体，s2t 会「赌」成另一个字）
        ⇒ 整理本侧若与 s2t 不同 ⇒ **保留刻本原字形**（D-⑤：以扫描件实际字形为准，
           宁保守勿改字义）；整理本侧若恰为 s2t(刻字) ⇒ ① 已处理
  ④ 不在校记覆盖范围内的位置 ⇒ 用**字级多数政策**（由校记证据投票得出），
     并把该字列入待核表

依据来源
  · 校记：《玉钏缘-校記（雙源對校）.txt》**改写前**版本（work/delivered_backup_20261123_d76）
  · 字序对齐：δ0=10（正文汉字流索引 = 刻第N字 + 9），全量 166,124/166,124 命中
  · 合法繁体判定：原生繁体语料 work/trad_corpus/epub/*（繁體）.txt

用法：python restore_by_position.py [--apply]
"""
import os, re, sys, csv, json, shutil, argparse, collections, opencc

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
BAK = os.path.join(BASE, "work", "delivered_backup_20261123_d76")
BODY_ORIG = os.path.join(BAK, "玉釧緣-機械校對版.txt")
KAOJI_ORIG = os.path.join(BAK, "玉钏缘-校記（雙源對校）.txt")
BODY_OUT = r"D:\文稿夹\新书\玉釧緣-機械校對版.txt"
KAOJI_OUT = r"D:\文稿夹\新书\玉钏缘-校記（雙源對校）.txt"
BAK2 = os.path.join(BASE, "work", "delivered_backup_20261123_d77b")
DELTA0 = 10          # 正文汉字流索引 = 刻第N字 + DELTA0 - 1
HAN = re.compile(r"[\u4e00-\u9fff]")
cc = opencc.OpenCC("s2t")

# ── ① 从原生繁体语料求「合法繁体形」集合 ──
def load_valid_trad():
    """★ D-⑨ 修正版判据（见 work/d_adjudicate/ambig_rule.py）：
    歧义简体字 = 繁体形在**原生繁体语料**中通行占比 ≥ 2% ⇒ 简体侧可能是刻本真形
    ⇒ 一律保留原形并列入待核；占比 < 2% ⇒ 必是 OCR 误识 ⇒ 确定还原。
    （旧判据「opencc 词典 keys∩values」只 21 字、不可靠，已弃用）"""
    sys.path.insert(0, os.path.join(BASE, "work", "d_adjudicate"))
    import ambig_rule
    ambig, _ratio = ambig_rule.build_ambig()
    return ambig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    APPLY = ap.parse_args().apply
    print("=" * 86)
    print("D-⑦ 位置级繁体还原  %s" % ("【APPLY】" if APPLY else "【DRY-RUN】"))
    print("=" * 86)

    VALID_TRAD = load_valid_trad()
    body = open(BODY_ORIG, encoding="utf-8").read()

    # 正文汉字流 + 位置映射
    stream = []
    gidx = []
    for i, m in enumerate(HAN.finditer(body)):
        stream.append(m.group(0))
        gidx.append(m.start())
    S = "".join(stream)
    print("正文汉字流 %d 字" % len(S))

    # ── 读校记：位置 → (刻字, 整理字) ──
    rx_yw = re.compile(r"^刻第(\d+)字\u3000「(.+?)」↔整理本「(.+?)」")
    rx_lack = re.compile(r"^刻第(\d+)字\u3000整理本缺「(.+?)」")
    pos_pair = {}          # 刻第N字 → (刻字, 整理字 或 None)
    for ln in open(KAOJI_ORIG, encoding="utf-8"):
        s = ln.strip()
        m = rx_yw.match(s)
        if m:
            n = int(m.group(1))
            pos_pair[n] = (m.group(2), m.group(3))
            continue
        m = rx_lack.match(s)
        if m:
            n = int(m.group(1))
            if n not in pos_pair:
                pos_pair[n] = (m.group(2), None)
    print("校记覆盖位置 %d 个" % len(pos_pair))

    # ── 字级政策：每个歧义字，投票「还原 / 保留」 ──
    vote = collections.defaultdict(collections.Counter)
    for n, (x, y) in pos_pair.items():
        if y is None or len(x) != 1 or len(y) != 1 or x == y:
            continue
        t = cc.convert(x)
        if t != x:
            vote[x]["还原" if t == y else "保留"] += 1
    policy = {}
    for x, c in vote.items():
        keep = c["保留"] > c["还原"]          # 多数保留 ⇒ 保守
        policy[x] = "保留" if keep else "还原"
    print("字级政策：%d 个歧义字有投票（还原 %d／保留 %d）"
          % (len(policy),
             sum(1 for v in policy.values() if v == "还原"),
             sum(1 for v in policy.values() if v == "保留")))

    # ── 逐位置判定 ──
    newstream = list(S)
    stat = collections.Counter()
    todo = []
    for n, (x, y) in pos_pair.items():
        i = DELTA0 + n - 1
        if not (0 <= i < len(S)):
            continue
        cur = S[i]
        if cur != x:
            stat["对齐异常"] += 1
            continue
        t = cc.convert(x)
        if y is not None and x != y and t == y:
            newstream[i] = y                       # ① 伪异文 ⇒ 规范繁体
            stat["①还原为整理本字(伪异文)"] += 1
        elif t != x and x not in VALID_TRAD:
            newstream[i] = t                       # ② 纯简体误识 ⇒ 确定还原
            stat["②纯简体还原(确定)"] += 1
        elif t != x:
            # ③ 歧义字：繁体形在原生繁体语料中通行 ⇒ 简体侧可能是刻本真形
            #    ★ 一律保留原形并列入待核（人工看图定）——不可按字形全局还原
            stat["③歧义字-保留刻本原形(待核)"] += 1
            todo.append((n, i, x, y, t))
        else:
            stat["④原样(已繁体/俗体)"] += 1
    print("\n── 逐位置判定统计 ──")
    for k, v in stat.most_common():
        print("   %-28s %7d" % (k, v))

    # ── 未覆盖位置：按字级政策做全局还原 ──
    covered = set(DELTA0 + n - 1 for n in pos_pair if 0 <= DELTA0 + n - 1 < len(S))
    g_stat = collections.Counter()
    for i, c in enumerate(S):
        if i in covered:
            continue
        t = cc.convert(c)
        if t == c:
            continue
        if c not in VALID_TRAD:
            newstream[i] = t
            g_stat["未覆盖位置-纯简体还原(确定)"] += 1
        else:
            g_stat["未覆盖位置-歧义字保留(待核)"] += 1
    print("\n── 未覆盖位置（%d）──" % (len(S) - len(covered)))
    for k, v in g_stat.most_common():
        print("   %-30s %7d" % (k, v))

    # ── 回写正文（保持标点与版式） ──
    newS = "".join(newstream)
    out = []
    prev = 0
    for i, ch in enumerate(newstream):
        out.append(body[prev:gidx[i]])
        out.append(ch)
        prev = gidx[i] + 1
    out.append(body[prev:])
    newbody = "".join(out)
    assert len(newbody) == len(body), (len(newbody), len(body))

    print("\n── 正文改写规模 ──")
    diff = sum(1 for a, b in zip(S, newS) if a != b)
    print("   汉字流改写 %d 字（%.2f%%）；文件长度 %d → %d"
          % (diff, 100 * diff / len(S), len(body), len(newbody)))

    # ── 校记：刻本侧上下文同步按位置还原 ──
    print("\n── 校记：刻本侧字/上下文按位置同步还原 ──")
    kj = open(KAOJI_OUT, encoding="utf-8").read().split("\n")
    kout = []
    k_stat = collections.Counter()
    rx2 = re.compile(r"^刻第(\d+)字\u3000(「(.+?)」↔整理本「(.+?)」|整理本缺「(.+?)」)(.*)$")
    for ln in kj:
        s = ln.strip()
        m = rx2.match(s)
        if not m:
            kout.append(ln)
            continue
        n = int(m.group(1))
        a = m.group(3) or m.group(5)
        y = m.group(4)
        rest = m.group(6)
        i = DELTA0 + n - 1
        newa = a
        if 0 <= i < len(newS):
            newa = newS[i]
        if y is not None and len(a) == 1 and len(y) == 1 and a != y and cc.convert(a) == y:
            newa = y
        elif len(a) == 1 and cc.convert(a) != a and a not in VALID_TRAD:
            newa = cc.convert(a)
        # 上下文（刻…X…）按同一政策还原
        def fix_ctx(mm):
            inner = mm.group(1)
            out = []
            for ch in inner:
                t = cc.convert(ch)
                if t != ch and ch not in VALID_TRAD:
                    out.append(t)
                else:
                    out.append(ch)
            return "刻…" + "".join(out) + "…"
        rest = re.sub(r"刻…(.*?)…", lambda mm: fix_ctx(mm), rest, count=1)
        if newa != a or rest != m.group(6):
            k_stat["条目改写"] += 1
        seg = m.group(2)
        if a and newa != a:
            seg = seg.replace(a, newa, 1)
        head = "刻第%d字\u3000%s" % (n, seg)
        kout.append(head + rest)
    newkj = "\n".join(kout)
    print("   校记条目改写 %d 条" % k_stat["条目改写"])

    # ── 写盘 ──
    if APPLY:
        os.makedirs(BAK2, exist_ok=True)
        for p in (BODY_OUT, KAOJI_OUT):
            dst = os.path.join(BAK2, os.path.basename(p))
            if not os.path.exists(dst):
                shutil.copy2(p, dst)
        for p, content in ((BODY_OUT, newbody), (KAOJI_OUT, newkj)):
            tmp = p + ".tmp"
            open(tmp, "w", encoding="utf-8", newline="").write(content)
            os.replace(tmp, p)
        print("\n   ✔ 已备份至 %s 并替换两个交付件" % BAK2)
    else:
        print("\n（dry-run：未写盘。加 --apply 执行）")

    # 待核表
    p = os.path.join(BASE, "work", "ycy_glyph_todo.tsv")
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["刻第N字", "正文索引", "刻本原字形", "整理本字", "s2t会改成", "说明"])
        for n, i, x, y, t in todo:
            w.writerow([n, i, x, y or "", t,
                        "歧义字（繁体形在原生繁体语料中通行≥2%%）：保留刻本原形；"
                        "该处刻本真字须看图定（可能与 s2t 完全不同）"])
    print("   待核条目 %d 条 → %s" % (len(todo), p))


if __name__ == "__main__":
    main()
