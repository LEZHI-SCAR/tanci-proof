# -*- coding: utf-8 -*-
"""回目补丁的应用器：把 work/hui_patch.json 的修正写回底稿单元序列。

补丁格式
--------
    {页码: {"replace": [[下标, 文本], ...],
            "insert":  [[下标, 文本], ...]}}

* replace：把该单元的文本整段替换（回号纠错，如「第十一1」→「第十二回」）
* insert ：在该单元**之前**插入一行（回号缺失时补写，如回15/23/28）

应用顺序
--------
先 replace（不改下标），再 insert（按下标**从大到小**插入，避免下标错位）。

为什么在标点推理**之前**应用
----------------------------
回目标题行必须**独占一行且不带标点**。若先跑标点模型，
「第X回」会被当成普通短句参与标点预测，随后再拆分就容易留下残缺标点。
在标点推理之前插入，回号行会作为一个完整单元进入后续流程，
再由 hui_authority.process 统一置空标点、保证「独占一行」。
"""
import os
import json

BASE = os.path.dirname(os.path.abspath(__file__))
PATCH_JSON = os.path.join(BASE, "work", "hui_patch.json")

_cache = None


def load_patch(path=None):
    global _cache
    if _cache is not None:
        return _cache
    p = path or PATCH_JSON
    if not os.path.exists(p):
        _cache = {}
        return _cache
    _cache = json.load(open(p, encoding="utf-8"))
    return _cache


def apply_patch(units, page_no, patch=None):
    """返回应用补丁后的新单元列表（原列表不变）。

    units  : 底稿单元（字符串列表）
    page_no: 页码
    """
    patch = patch if patch is not None else load_patch()
    ent = patch.get(str(page_no))
    if not ent:
        return units
    out = list(units)
    for idx, text in sorted(ent.get("replace", []), key=lambda x: -x[0]):
        if 0 <= idx < len(out):
            out[idx] = text
    for idx, text in sorted(ent.get("insert", []), key=lambda x: -x[0]):
        if 0 <= idx <= len(out):
            out.insert(idx, text)
    return out


def apply_to_pages(pages, patch=None):
    """pages: [{"p": 页码, "u": 单元, ...}, ...] -> 就地修改并返回。"""
    patch = patch if patch is not None else load_patch()
    n = 0
    for pg in pages:
        key = str(pg["p"])
        if key not in patch:
            continue
        pg["u"] = apply_patch(pg["u"], pg["p"], patch)
        n += 1
    print("  回目补丁：%d 页已应用（%d 处修正）"
          % (n, sum(len(v.get("replace", [])) + len(v.get("insert", []))
                    for v in patch.values())))
    return pages


if __name__ == "__main__":
    p = load_patch()
    print("补丁覆盖 %d 页，共 %d 处修正"
          % (len(p),
             sum(len(v.get("replace", [])) + len(v.get("insert", []))
                 for v in p.values())))
    for k in sorted(p, key=lambda x: int(x)):
        v = p[k]
        print("  p%-5s replace=%s insert=%s"
              % (k, v.get("replace"), v.get("insert")))
