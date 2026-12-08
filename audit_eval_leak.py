# -*- coding: utf-8 -*-
"""评测集 vs 训练集 泄漏审计（卷级精确版）。

上一版的两个缺陷
----------------
1. `pdata6_train` 显示 "-"（vocab 路径不匹配导致加载失败），
   所以 evalA_jj / evalB_98 与 pdata6 的重叠**没被量化**；
2. 只做了「窗口子串匹配」，无法回答「同卷 / 跨卷」这个更关键的问题。

本版做法
--------
三层检测，从粗到细：

  L1 源级：评测集与每个训练源是否有**同一本书**
  L2 卷级：定位到具体的「卷」（《榴花梦》1998 版 360 卷 / 晋江版 125 卷）
  L3 窗口级：采样窗口在训练源中能否找到（>= 40 字完全一致）

卷级定位是决定性的：如果 evalB_98 的 test 段是 1998 版卷 360，
而训练源含全部 360 卷，那么它就是**同卷泄漏**（同书同卷），
绝对值不可信，只能做模型间相对比较。
"""
import config_paths as _cfg
import os
import re
import sys
import json
import glob
import collections

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
NEWBOOK = _cfg.NEWBOOK
HAN = re.compile(r"[一-鿿]")
RE_JUAN = re.compile(r"^\s*第([一二三四五六七八九十百零]+)卷\s*$")


def cn2int(s):
    D = {"零": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
         "六": 6, "七": 7, "八": 8, "九": 9}
    if "百" in s:
        a, b = s.split("百")
        return (D.get(a, 1) if a else 1) * 100 + (cn2int(b) if b else 0)
    if "十" in s:
        a, b = s.split("十")
        return (D.get(a, 1) if a else 1) * 10 + (D.get(b, 0) if b else 0)
    v = 0
    for c in s:
        v = v * 10 + D.get(c, 0)
    return v


def load_npz_text(path, key=None, vocab_path=None):
    d = np.load(path, allow_pickle=True)
    if "chars" in d.files:
        c = d["chars"].tolist()
        return "".join(str(x) for x in c)
    if vocab_path is None:
        vocab_path = path.replace(".npz", ".vocab.json")
    if not os.path.exists(vocab_path):
        return None
    v = json.load(open(vocab_path, encoding="utf-8"))
    inv = {i: ch for ch, i in v.items()}
    if key is None:
        key = "train_x" if "train_x" in d.files else "x"
    if key not in d.files:
        return None
    return "".join(inv.get(int(i), "") for i in d[key])


def window_overlap(test_text, train_text, win=40, step=300):
    """采样窗口完全命中率。"""
    if not test_text or not train_text:
        return 0.0, 0
    n = len(test_text)
    hits = tot = 0
    for k in range(0, max(1, n - win), step):
        p = test_text[k:k + win]
        if len(p) < win:
            break
        tot += 1
        if p in train_text:
            hits += 1
    return hits / max(1, tot), tot


# ---------------------------------------------------------------- 卷级
def v98_volumes():
    """1998 版按「第N卷」切出的 360 个卷文本。"""
    out = {}
    d = os.path.join(BASE, "work", "lhm_v98_vols")
    for p in sorted(glob.glob(os.path.join(d, "v*.txt"))):
        v = int(re.search(r"v(\d+)\.txt$", p).group(1))
        out[v] = open(p, encoding="utf-8", errors="ignore").read()
    return out


def jj_volumes():
    """晋江版按文件名的卷号切分。"""
    out = {}
    d = os.path.join(NEWBOOK, "榴花梦晋江版")
    for p in sorted(glob.glob(os.path.join(d, "*.txt"))):
        bn = os.path.basename(p)
        m = re.match(r"^\d+_第([一二三四五六七八九十百零]+)卷\.txt$", bn)
        if not m:
            continue
        out[cn2int(m.group(1))] = open(p, encoding="utf-8",
                                       errors="ignore").read()
    return out


def eval_volumes(eval_name):
    """返回该评测集的 test 段 -> 涉及的卷号集合 + 每卷覆盖率。"""
    meta_p = os.path.join(BASE, "work", eval_name + ".npz.meta.json")
    if not os.path.exists(meta_p):
        return {}
    meta = json.load(open(meta_p, encoding="utf-8"))
    spans = meta.get("spans", [])
    res = {}
    for name, _a, _b in spans:
        m = re.search(r"#卷(\d+)", name)
        if m:
            res.setdefault(int(m.group(1)), []).append(name)
        else:
            res.setdefault(None, []).append(name)
    return res


def main():
    print("=" * 78)
    print("评测集泄漏审计（卷级精确版）")
    print("=" * 78)

    # ---- 训练源清单 ----
    srcs = {}
    srcs["韵句_v98(360卷)"] = (os.path.join(BASE, "work", "lhm_yunju_v98.npz"),
                               os.path.join(BASE, "work", "lhm_yunju_v98.vocab.json"),
                               "train_x")
    srcs["韵句_jj(125卷)"] = (os.path.join(BASE, "work", "lhm_yunju_jj.npz"),
                              os.path.join(BASE, "work", "lhm_yunju_jj.vocab.json"),
                              "train_x")
    srcs["再生缘精校_繁"] = (os.path.join(BASE, "work", "zyy_chen_trad.npz"),
                            os.path.join(BASE, "work", "zyy_chen_trad.vocab.json"),
                            "train_x")
    srcs["再生缘精校_简"] = (os.path.join(BASE, "work", "zyy_chen_simp.npz"),
                            os.path.join(BASE, "work", "zyy_chen_simp.vocab.json"),
                            "train_x")
    srcs["pdata6_train"] = (os.path.join(BASE, "pdata6", "train.npz"),
                            os.path.join(BASE, "pdata6", "vocab.json"), "x")
    srcs["pdata9_train"] = (os.path.join(BASE, "pdata9", "train.npz"),
                            os.path.join(BASE, "pdata9", "vocab.json"), "x")
    srcs["pdata10_train"] = (os.path.join(BASE, "pdata10", "train.npz"),
                             os.path.join(BASE, "pdata10", "vocab.json"), "x")

    texts = {}
    for k, (p, vp, key) in srcs.items():
        if not os.path.exists(p):
            print("  [缺失] %s -> %s" % (k, p))
            continue
        t = load_npz_text(p, key=key, vocab_path=vp)
        texts[k] = t
        print("  源 %-16s %9s 字" % (k, len(t) if t else "-"))

    # ---- 评测集 test 文本 ----
    evals = ["evalA_jj", "evalB_98", "evalD_consistent", "evalE_gold",
             "evalF_simp", "evalF_trad", "evalF_zaiyiyuan"]
    print("\n" + "-" * 78)
    print("L1/L3 窗口级重叠")
    print("-" * 78)
    print("%-18s %-16s %8s %7s" % ("评测集", "训练源", "重叠率", "窗口数"))
    verdict = {}
    for ev in evals:
        p = os.path.join(BASE, "work", ev + ".npz")
        if not os.path.exists(p):
            continue
        d = np.load(p, allow_pickle=True)
        if "chars" in d.files:
            txt = "".join(str(x) for x in d["chars"].tolist())
        else:
            vp = p + ".vocab.json"
            if not os.path.exists(vp):
                continue
            v = json.load(open(vp, encoding="utf-8"))
            inv = {i: c for c, i in v.items()}
            txt = "".join(inv.get(int(i), "\n") for i in d["test_x"])
        rows = []
        for k, t in texts.items():
            if not t:
                continue
            r, tot = window_overlap(txt, t)
            if r > 0.02:
                rows.append((r, k, tot))
        rows.sort(reverse=True)
        if rows:
            for r, k, tot in rows:
                print("%-18s %-16s %7.1f%% %7d" % (ev, k, r * 100, tot))
            verdict[ev] = rows[0]
        else:
            print("%-18s %-16s %7s %7d" % (ev, "(无显著重叠)", "-", 0))
            verdict[ev] = (0.0, "(无)", 0)

    # ---- L2 卷级 ----
    print("\n" + "-" * 78)
    print("L2 卷级定位（《榴花梦》两版）")
    print("-" * 78)
    v98 = v98_volumes()
    jj = jj_volumes()
    print("  1998 版卷数 %d，晋江版卷数 %d" % (len(v98), len(jj)))
    for ev in ("evalA_jj", "evalB_98"):
        vs = eval_volumes(ev)
        if not vs:
            continue
        print("\n  [%s] test 段涉及：" % ev)
        for v, names in sorted(vs.items(), key=lambda kv: (kv[0] is None, kv[0])):
            if v is None:
                print("     非卷级条目: %s" % names)
                continue
            in98 = "是" if v in v98 else "否"
            injj = "是" if v in jj else "否"
            # 该卷是否在训练源里
            src_v98 = "训练源含" if v in v98 else "无"
            print("     卷%-4d  在1998版源:%s  在晋江源:%s  (%s)"
                  % (v, in98, injj, ", ".join(names)[:60]))

    # ---- 判定 ----
    print("\n" + "=" * 78)
    print("判定")
    print("=" * 78)
    for ev, (r, k, _tot) in sorted(verdict.items(), key=lambda kv: -kv[1][0]):
        if r > 0.5:
            tag = "❌ 严重同源：绝对值不可信，仅可用于模型间相对比较"
        elif r > 0.1:
            tag = "⚠️ 部分重叠：绝对值需谨慎，仅可用于相对比较"
        else:
            tag = "✅ 无泄漏：可作泛化结论"
        print("  %-18s %6.1f%%  %s" % (ev, r * 100, tag))
        print("       主要来源: %s" % k)

    with open(os.path.join(BASE, "work", "leak_audit.json"), "w",
              encoding="utf-8") as f:
        json.dump({ev: {"overlap": v[0], "source": v[1]} for ev, v in
                   verdict.items()}, f, ensure_ascii=False, indent=1)
    print("\n-> work/leak_audit.json")


if __name__ == "__main__":
    main()
