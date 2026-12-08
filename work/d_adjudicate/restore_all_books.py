# -*- coding: utf-8 -*-
"""D-⑧：统一「位置级 + 字级先验」的繁体还原，用于**全部 6 本**正文。

先验（prior）从《玉釧緣》校记的 170,529 条位置证据投票得出：
  ratio(X) = #(整理本侧==s2t(X)) / #(刻本侧出现 X)
  · ratio ≥ 0.85 ⇒ X 是**纯简体误识**（OCR 把繁体读成简体）⇒ 一律还原
  · ratio <  0.85 ⇒ X 是**歧义字**（本身也是合法繁体／古字）⇒ 保守保留原形

逐位置（有校记的书）：
  ① 校记该位置是伪异文（s2t(刻字)==整理本字 且 不同）⇒ 写成规范繁体
  ② 刻字是纯简体且整理本侧是别的字 ⇒ 还原为 s2t(刻字)
  ③ 刻字是歧义字且整理本侧与 s2t 不同 ⇒ **保留刻本原字形**（D-⑤）

用法：python restore_all_books.py [--apply]
"""
import os, re, sys, csv, json, glob, shutil, argparse, collections, opencc

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
DELIV = r"D:\文稿夹\新书"
BAK_SRC = {
    "玉釧緣-機械校對版.txt": os.path.join(BASE, "work", "delivered_backup_20261123_d76"),
    "再造天-機械校對版.txt": os.path.join(BASE, "work", "delivered_backup_20261123_d77"),
    "子虛記-機械校對版.txt": os.path.join(BASE, "work", "delivered_backup_20261123_d77"),
    "金魚緣-機械校對版.txt": os.path.join(BASE, "work", "delivered_backup_20261123_d77"),
    "天雨花-機械校對版.txt": os.path.join(BASE, "work", "delivered_backup_20261123_d77"),
    "天雨花-機械校對版·雙源.txt": os.path.join(BASE, "work", "delivered_backup_20261123_d77"),
}
BAK_OUT = os.path.join(BASE, "work", "delivered_backup_20261123_d78")
HAN = re.compile(r"[\u4e00-\u9fff]")
cc = opencc.OpenCC("s2t")
RATIO_MIN = 0.85

# 各书校记（可选）：(校记文件, 条目正则, 组号：刻字组、整理字组)
KAOJI = {
    "玉釧緣-機械校對版.txt": (
        os.path.join(BASE, "work", "delivered_backup_20261123_d76",
                     "玉钏缘-校記（雙源對校）.txt"),
        re.compile(r"^刻第(\d+)字\u3000「(.+?)」↔整理本「(.+?)」"), (2, 3), "刻本↔整理本"),
    "再造天-機械校對版.txt": (
        os.path.join(DELIV, "再造天-校記（雙源對校）.txt"),
        re.compile(r"^异文：石「(.+?)」正「(.+?)」"), (2, 1), "石印↔正文"),
    "天雨花-機械校對版.txt": (
        os.path.join(DELIV, "天雨花-校記（雙源對校）.txt"),
        re.compile(r"^异文：刻「(.+?)」正「(.+?)」"), (2, 1), "刻本↔正文"),
}


def build_prior():
    """从玉钏缘校记（原版）统计每个刻本字形的证据比。"""
    kp = os.path.join(BASE, "work", "delivered_backup_20261123_d76",
                      "玉钏缘-校記（雙源對校）.txt")
    rx = re.compile(r"^刻第(\d+)字\u3000「(.+?)」↔整理本「(.+?)」")
    same = collections.Counter()
    tot = collections.Counter()
    for ln in open(kp, encoding="utf-8"):
        m = rx.match(ln.strip())
        if not m:
            continue
        a, b = m.group(2), m.group(3)
        if len(a) != 1 or len(b) != 1:
            continue
        tot[a] += 1
        if cc.convert(a) == b:
            same[a] += 1
    prior = {}
    for a in tot:
        prior[a] = same[a] / tot[a]
    return prior


def restore_book(fn, prior, apply_):
    src_dir = BAK_SRC[fn]
    src = os.path.join(src_dir, fn)
    if not os.path.exists(src):
        print("   ✗ 缺原件 %s" % fn)
        return
    body = open(src, encoding="utf-8").read()
    gidx = [m.start() for m in HAN.finditer(body)]
    S = "".join(HAN.findall(body))

    # 校记位置证据（若可用）
    pos = {}
    kinfo = KAOJI.get(fn)
    if kinfo:
        kp, rx, (ga, gb), tag = kinfo
        if os.path.exists(kp):
            for ln in open(kp, encoding="utf-8"):
                m = rx.match(ln.strip())
                if not m:
                    continue
                a = m.group(ga)
                b = m.group(gb)
                if len(a) == 1 and len(b) == 1:
                    pos.setdefault(a, []).append(b)
    # 先验投票（有校记的书用**本书**证据，无则用全局先验）
    local = collections.defaultdict(collections.Counter)
    for a, bl in pos.items():
        for b in bl:
            local[a]["还原" if cc.convert(a) == b else "保留"] += 1

    new = list(S)
    stat = collections.Counter()
    for i, c in enumerate(S):
        t = cc.convert(c)
        if t == c:
            stat["原样"] += 1
            continue
        if c in local:
            red = local[c]["还原"]
            keep = local[c]["保留"]
            dec = "还原" if red > keep else "保留"
        else:
            r = prior.get(c)
            dec = "还原" if (r is not None and r >= RATIO_MIN) else "保留"
        if dec == "还原":
            new[i] = t
            stat["还原"] += 1
        else:
            stat["保留(歧义字)"] += 1

    out = []
    prev = 0
    for i, ch in enumerate(new):
        out.append(body[prev:gidx[i]])
        out.append(ch)
        prev = gidx[i] + 1
    out.append(body[prev:])
    newbody = "".join(out)
    assert len(newbody) == len(body)

    diff = sum(1 for x, y in zip(S, new) if x != y)
    print("   %-26s 改写 %6d 字 (%.2f%%)  还原 %6d  保留歧义 %5d  证据来源 %s"
          % (fn[:24], diff, 100 * diff / len(S), stat["还原"],
             stat["保留(歧义字)"], "本书校记" if local else "全局先验"))
    if apply_:
        os.makedirs(BAK_OUT, exist_ok=True)
        dst = os.path.join(BAK_OUT, fn)
        if not os.path.exists(dst):
            shutil.copy2(os.path.join(DELIV, fn), dst)
        p = os.path.join(DELIV, fn)
        tmp = p + ".tmp"
        open(tmp, "w", encoding="utf-8", newline="").write(newbody)
        os.replace(tmp, p)
    return newbody


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    APPLY = ap.parse_args().apply
    print("=" * 92)
    print("D-⑧ 统一繁体还原  %s" % ("【APPLY】" if APPLY else "【DRY-RUN】"))
    print("=" * 92)
    prior = build_prior()
    print("字级先验（玉钏缘校记投票）：%d 字；≥%.2f 判为纯简体" % (len(prior), RATIO_MIN))
    for c in "国华云了只回面里干后于系向划托采台征群准游占几丰凶岳辟":
        print("   %s→%s  先验 %.3f ⇒ %s"
              % (c, cc.convert(c), prior.get(c, -1),
                 "还原" if prior.get(c, -1) >= RATIO_MIN else "保留"))
    print()
    for fn in BAK_SRC:
        restore_book(fn, prior, APPLY)
    if APPLY:
        print("\n✔ 已写盘（原交付件备份于 %s）" % BAK_OUT)
    else:
        print("\n（dry-run）")


if __name__ == "__main__":
    main()
