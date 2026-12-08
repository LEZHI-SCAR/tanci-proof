# -*- coding: utf-8 -*-
"""试点：单页竖排繁体古籍 OCR 质量评估"""
import base64, sys, yaml, time
from pathlib import Path
from openai import OpenAI

CFG = Path(r"C:\Users\27968\.workbuddy\skills\image-reader__skillhub\config.yaml")
conf = yaml.safe_load(CFG.read_text(encoding="utf-8"))
client = OpenAI(api_key=conf["api_key"], base_url=conf["api_base"])

PROMPT = """你是古籍整理专家。图中是清代弹词《筆生花》影印本的一页，繁体竖排、自右向左阅读。
请逐字准确转录页面全部文字，要求：
1. 严格保持原书用字（繁体、异体字照录），不要转换为简体；
2. 按阅读顺序（右起各栏、自上而下）转录为横排文本；
3. 保留原有段落分行；说白与唱词分段照录；
4. 页眉书名卷回信息与页码照录于最前/最后；
5. 只输出转录文字，不要任何解释、注释或标点增补以外的内容。"""

img_path = sys.argv[1]
b64 = base64.b64encode(Path(img_path).read_bytes()).decode()
t0 = time.time()
resp = client.chat.completions.create(
    model=conf["model"],
    messages=[{"role": "user", "content": [
        {"type": "text", "text": PROMPT},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
    ]}],
    temperature=0.1,
    max_tokens=16000,
)
out = resp.choices[0].message.content
Path(sys.argv[2]).write_text(out, encoding="utf-8")
print(f"elapsed: {time.time()-t0:.1f}s, chars: {len(out)}")
print(out)
