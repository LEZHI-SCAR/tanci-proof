"""领域微调 BERT（弹词语料）——把通用中文 BERT 适配到清代弹词。

PyTorch 现已可用（此前被 WDAC 拦截）。
微调数据：《再生缘》（65 万字弹词）+ 其他明清白话，作为 MLM 继续预训练（CPT），
使模型熟悉：
  - 清代白话词汇与虚词用法
  - 弹词特有的说书腔、套语
  - 繁体字形（虽然 BERT 词表是简体的，但 subword 切分能覆盖）

产出：models/bert_tanci/
"""
import os, sys, json, time, math, random, re
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForMaskedLM, get_linear_schedule_with_warmup

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
SRC_DIR = r"D:\文稿夹\新书"
BERT = os.path.join(BASE, "models", "bert")
OUT = os.path.join(BASE, "models", "bert_tanci")

CORPUS = [
    ("再生缘-陈端生.txt", 3.0),
    ("荣耀笔记-20261002-230532-txt-多文件/0198、再生缘.txt", 1.0),
    ("金瓶梅-兰陵笑笑生 崇祯本.txt", 1.0),
    ("红楼梦-曹雪芹-前八十回庚辰本-後四十回程甲本.txt", 1.0),
    ("女仙外史.txt", 1.0),
]


class ChunkDataset(Dataset):
    """把语料切成定长块，随机遮蔽 15% 的 token。"""

    def __init__(self, blocks, block_len=256):
        self.blocks = blocks
        self.bl = block_len

    def __len__(self):
        return len(self.blocks)

    def __getitem__(self, i):
        ids = list(self.blocks[i])
        return torch.tensor(ids, dtype=torch.long)


def mask_tokens(inputs, tokenizer, mlm_prob=0.15):
    labels = inputs.clone()
    special = torch.tensor(
        [tokenizer.get_special_tokens_mask(v.tolist(), already_has_special_tokens=True) for v in inputs],
        dtype=torch.bool,
    )
    prob = torch.full(labels.shape, mlm_prob)
    prob.masked_fill_(special, 0.0)
    masked = torch.bernoulli(prob).bool()
    labels[~masked] = -100
    # 80% -> [MASK], 10% -> random, 10% -> keep
    replace = torch.bernoulli(torch.full(labels.shape, 0.8)).bool() & masked
    inputs[replace] = tokenizer.mask_token_id
    rand = torch.bernoulli(torch.full(labels.shape, 0.5)).bool() & masked & ~replace
    random_words = torch.randint(len(tokenizer), labels.shape, dtype=torch.long)
    inputs[rand] = random_words[rand]
    return inputs, labels


def build_corpus(tok, block_len=256, max_blocks=200000):
    """读取语料 -> token id 块。"""
    from opencc import OpenCC
    cc = OpenCC("t2s")     # BERT 词表是简体，统一在简体空间训练
    all_ids = []
    for rel, w in CORPUS:
        p = os.path.join(SRC_DIR, rel)
        if not os.path.exists(p):
            print("  跳过(不存在)", rel); continue
        t = open(p, encoding="utf-8", errors="ignore").read()
        t = re.sub(r"[\r\n]+", "\n", t)
        t = cc.convert(t)
        # 保留汉字与常用标点
        t = re.sub(r"[^一-鿿，。！？；：、\n]", "", t)
        t = t.replace("\n", "")
        ids = tok(t, add_special_tokens=False)["input_ids"]
        all_ids.append((ids, w))
        print(f"  {rel[:48]:50s} {len(ids):9d} tokens (权重 {w})")
    if not all_ids:
        return []
    # 按权重重复
    seq = []
    for ids, w in all_ids:
        reps = int(w)
        for _ in range(reps):
            seq.extend(ids)
    print(f"合并后 {len(seq)} tokens")
    blocks = [seq[i:i + block_len] for i in range(0, len(seq) - block_len, block_len)]
    if len(blocks) > max_blocks:
        random.shuffle(blocks)
        blocks = blocks[:max_blocks]
    print(f"块数 {len(blocks)} x {block_len}")
    return blocks


def main():
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)
    os.makedirs(OUT, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(BERT)
    model = AutoModelForMaskedLM.from_pretrained(BERT, use_safetensors=False)
    print("模型加载 OK")

    blocks = build_corpus(tok)
    if not blocks:
        print("无训练数据"); return
    ds = ChunkDataset(blocks)
    dl = DataLoader(ds, batch_size=8, shuffle=True, drop_last=True)

    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    steps = len(dl) * epochs
    opt = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, int(steps * 0.1), steps)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev)
    print(f"设备 {dev}, 总步数 {steps}, 线程 {torch.get_num_threads()}")

    model.train()
    t0 = time.time()
    step = 0
    for ep in range(epochs):
        tot = 0.0
        for batch in dl:
            inputs = batch
            inputs, labels = mask_tokens(inputs, tok)
            inputs = inputs.to(dev); labels = labels.to(dev)
            out = model(input_ids=inputs, labels=labels)
            loss = out.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad()
            tot += loss.item()
            step += 1
            if step % 100 == 0:
                el = time.time() - t0
                print(f"  ep{ep} step {step}/{steps} loss={tot/100:.4f} {el:.0f}s "
                      f"eta {el/step*(steps-step)/60:.1f}min", flush=True)
                tot = 0.0
    model.save_pretrained(OUT)
    tok.save_pretrained(OUT)
    print("saved", OUT, "耗时 %.1f min" % ((time.time() - t0) / 60))


if __name__ == "__main__":
    main()
