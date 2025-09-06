# モデルを読み込んでテキスト生成を行うサンプルコード

from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# モデルとトークナイザー読み込み
model_name = "elyza/ELYZA-japanese-Llama-2-7b-instruct"

tokenizer = AutoTokenizer.from_pretrained(
    model_name,
    trust_remote_code=True
)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map="cuda",       # GPU を使用
    torch_dtype="auto",      # 自動で dtype を選択
    trust_remote_code=True
)

# 入力プロンプト
prompt = "2011年に日本で起きた災害について説明して。"

# トークン化
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

# 生成
with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=100,     # 出力トークン数
        do_sample=True,         # サンプリングを有効化（多様性）
        top_p=0.9,              # nucleus sampling
        temperature=0.7         # 生成のランダム性
    )

# デコードして表示
print(tokenizer.decode(outputs[0], skip_special_tokens=True))