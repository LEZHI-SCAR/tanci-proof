# -*- coding: utf-8 -*-
"""D-⑨：按**人工判定**修正字形（正文 + 校记）。

★ 依据：人工裁决 772 条（work/d_pending_judged.tsv）中，歧义字的字级投票
  · 确证「应还原为规范繁体」（判 B≥2 且 判 A=0）：业 丽 划 号 头 学 审 愿 浆 离 腾 营
    萧 见 辟 过 邮 间 阁 齿 —— 共 20 字
  · 确证「保留刻本原形」（判 A≥2 且 判 B=0）：于 —— 共 1 字
  → 正文里仍为简体形态、需实际改动的只有 3 个字：
      划→劃(285)  愿→願(295)  辟→闢(52)   合计 632 处
  → 「于」(505 处) 维持原形。

★ 同时修正校记的**口径打架**：
  校记的条目字写「划」（保守保留），而**上下文**里已还原为「劃」（纯简体规则）
  ⇒ 同一条目两种字形。人工判定裁決「应还原」⇒ 两者统一为繁体。
  受影响条目的 ⚠（刻本侧為簡體誤識·字形待核）标记改为「已還原（人工確證）」。

用法：python fix_by_manual.py [--apply]
"""
import os, re, sys, csv, shutil, argparse, collections, opencc

DELIV = r"D:\文稿夹\新书"
BODY = os.path.join(DELIV, "玉釧緣-機械校對版.txt")
KAOJI = os.path.join(DELIV, "玉钏缘-校記（雙源對校）.txt")
BAK = r"D:\Program Files\WorkBuddy\bshtmp\work\delivered_backup_20261130_d79"
cc = opencc.OpenCC("s2t")

# 人工确证「应还原」的字（正文里仍为简体形态的才实际改）
FIX = {"划": "劃", "愿": "願", "辟": "闢"}
# 人工确证「保留原形」
KEEP = {"于": "于"}
TAG_OLD = "⚠刻本側為簡體誤識（字形待核）"
TAG_NEW = "✓已還原（人工確證）"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    APPLY = ap.parse_args().apply
    print("=" * 80)
    print("D-⑨ 按人工判定修正字形  %s" % ("【APPLY】" if APPLY else "【DRY-RUN】"))
    print("=" * 80)

    # ── 正文 ──
    body = open(BODY, encoding="utf-8").read()
    nb = body
    cnt = {}
    for a, b in FIX.items():
        n = nb.count(a)
        cnt[a] = n
        nb = nb.replace(a, b)
    print("\n── 正文修正 ──")
    for a, b in FIX.items():
        print("   %s → %s   %d 处" % (a, b, cnt[a]))
    print("   合计 %d 处；文件长度 %d → %d（应不变）"
          % (sum(cnt.values()), len(body), len(nb)))

    # ── 校记 ──
    lines = open(KAOJI, encoding="utf-8").read().split("\n")
    rx_item = re.compile(r"^(刻第\d+字\u3000「)(.+?)(」↔整理本「)(.+?)(」)(.*)$")
    stat = collections.Counter()
    out = []
    for ln in lines:
        s = ln.rstrip("\n")
        m = rx_item.match(s)
        if not m:
            out.append(s)
            continue
        head, a, mid, b, tail, rest = m.groups()
        if a in FIX:
            a2 = FIX[a]
            stat["条目字修正"] += 1
            # 上下文里的同一字也修正（只改刻本侧那一段）
            if "刻…" in rest:
                pre, kctx = rest.split("刻…", 1)
                kctx2, sep, tail2 = kctx.partition("…")
                kctx2 = "".join(FIX.get(c, c) for c in kctx2)
                rest = pre + "刻…" + kctx2 + sep + tail2
            rest = rest.replace(TAG_OLD, TAG_NEW)
            stat["⚠改為已還原"] += 1
            out.append(head + a2 + mid + b + tail + rest)
            continue
        out.append(s)

    # 统计行不变（条目数未变，⚠ 与已還原 只是标记互换）
    text = "\n".join(out)
    n_item = sum(1 for l in out if l.strip().startswith("刻第"))
    n_warn = text.count(TAG_OLD)
    n_done = text.count(TAG_NEW)
    print("\n── 校记修正 ──")
    print("   条目字修正 %d 条" % stat["条目字修正"])
    print("   ⚠ 待核 %d 条 → ✓已還原 %d 条（余 %d 条仍待看图）"
          % (n_warn, n_done, n_warn))

    # ── 校验 ──
    han_new = "".join(re.findall(r"[\u4e00-\u9fff]", nb))
    print("\n── 校验 ──")
    print("   正文汉字数 %d（应与原 %d 相同）"
          % (len(han_new), len("".join(re.findall(r"[\u4e00-\u9fff]", body)))))
    print("   校记条目数 %d（原 %d）" % (n_item, sum(1 for l in lines if l.strip().startswith("刻第"))))
    # 校记条目字 == 正文对应位置
    import numpy as np
    z = np.load(r"D:\Program Files\WorkBuddy\bshtmp\work\ycy_refs_fixed.npz")
    han_pos = [m.start() for m in re.finditer(r"[\u4e00-\u9fff]", nb)]
    S = "".join(re.findall(r"[\u4e00-\u9fff]", nb))
    DELTA0 = 10
    hit = tot = 0
    for l in out:
        s = l.strip()
        m = re.match(r"^刻第(\d+)字\u3000「(.+?)」↔整理本「(.+?)」", s)
        if not m:
            continue
        N, a = int(m.group(1)), m.group(2)
        i = DELTA0 + N - 1
        if 0 <= i < len(S):
            tot += 1
            if S[i] == a:
                hit += 1
    print("   校记条目字 == 正文对应位置：%d/%d = %.2f%%" % (hit, tot, 100 * hit / max(1, tot)))

    if APPLY:
        os.makedirs(BAK, exist_ok=True)
        for p in (BODY, KAOJI):
            dst = os.path.join(BAK, os.path.basename(p))
            if not os.path.exists(dst):
                shutil.copy2(p, dst)
        for p, content in ((BODY, nb), (KAOJI, text)):
            tmp = p + ".tmp"
            open(tmp, "w", encoding="utf-8", newline="").write(content)
            os.replace(tmp, p)
        print("\n   ✔ 已备份至 %s 并替换两个交付件" % BAK)
    else:
        print("\n（dry-run：未写盘）")


if __name__ == "__main__":
    main()
