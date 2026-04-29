import re
import time
import requests
import pandas as pd
from tqdm import tqdm

# =========================
# 1. 讀資料
# =========================
input_path = "/home/tak/Time-LLM-mm/dataset/Environment/pipeline_output/environment_text.csv"
output_path = "/home/tak/Time-LLM-mm/dataset/Environment/pipeline_output/environment_text_with_summary.csv"

df = pd.read_csv(input_path)

# =========================
# 2. Ollama 設定
# =========================
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3.2:3b"   # 可改成 "llama3.2:3b"
REQUEST_TIMEOUT = 180

# =========================
# 3. 抓出所有 retrieved_text 欄位
# =========================
all_cols = df.columns.tolist()
retrieved_cols = [c for c in all_cols if c.startswith("retrieved_text_")]

raw_variables = [
    c for c in all_cols
    if not c.startswith("retrieved_text_")
    and c != "date"
    and not c.startswith("summary_")
]

def get_rank(col_name):
    m = re.search(r"_(\d+)$", col_name)
    return int(m.group(1)) if m else 999

variable_to_textcols = {}
for var in raw_variables:
    matched = [col for col in retrieved_cols if var in col]
    matched = sorted(matched, key=get_rank)
    variable_to_textcols[var] = matched

print("原始變量：")
for v in raw_variables:
    print("-", v)

print("\n每個變量對應的 retrieved_text 欄位數：")
for var, cols in variable_to_textcols.items():
    print(f"{var}: {len(cols)}")


# =========================
# 4. 工具函式
# =========================
def clip_text(text, max_chars=500):
    text = str(text).replace("\n", " ").strip()
    text = re.sub(r"\s+", " ", text)
    return text[:max_chars]

def clean_summary(text):
    text = str(text).strip().replace("\n", " ")
    text = re.sub(r"\s+", " ", text)

    prefixes_to_remove = [
        "Summary:",
        "Background:",
        "Background summary:",
        "Here is a summary:",
    ]
    for p in prefixes_to_remove:
        if text.startswith(p):
            text = text[len(p):].strip()

    # 有些模型會多補引號
    text = text.strip("\"' ")

    return text

def call_ollama(prompt, model=MODEL_NAME, num_predict=80, temperature=0.1):
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": num_predict,
            "top_p": 0.9,
            "repeat_penalty": 1.15,
        }
    }

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=REQUEST_TIMEOUT
    )
    response.raise_for_status()

    data = response.json()
    return clean_summary(data.get("response", ""))

# =========================
# 5. Prompt 模板
# =========================
def build_single_text_prompt(variable_name, text):
    text = clip_text(text, max_chars=700)

    return f"""
You are summarizing retrieved facts for a time-series variable.

Variable:
{variable_name}

Task:
Compress the retrieved text into one very short background statement.

Rules:
- Keep only general background knowledge and common patterns
- Remove all dates, source names, exact numbers, and unnecessary details
- Ignore duplicated or noisy facts
- Do not make predictions
- Output only 1 sentence
- Maximum 40 words
- No bullet points

Retrieved text:
{text}

Summary:
""".strip()

def build_final_prompt(variable_name, short_summaries):
    merged_text = "\n".join(
        f"- {clip_text(s, max_chars=160)}"
        for s in short_summaries
        if isinstance(s, str) and s.strip()
    )

    return f"""
You are summarizing retrieved facts for a time-series variable.

Variable:
{variable_name}

Task:
Combine the short summaries into one concise background paragraph.

Rules:
- Keep only shared background patterns and broad context
- Remove all dates, source names, exact numbers, and unnecessary details
- Ignore duplicated or noisy facts
- Do not make predictions
- Output only 1-2 sentences
- Maximum 60 words
- No bullet points

Short summaries:
{merged_text}

Final summary:
""".strip()

# =========================
# 6. Two-stage summarize
# =========================
def summarize_texts_two_stage(variable_name, texts, sleep_sec=0.0):
    valid_texts = [
        clip_text(t, max_chars=900)
        for t in texts
        if isinstance(t, str) and t.strip()
    ]

    if len(valid_texts) == 0:
        return ""

    # Stage 1: 每段各自摘要
    short_summaries = []
    for t in valid_texts:
        prompt = build_single_text_prompt(variable_name, t)
        try:
            s = call_ollama(prompt, num_predict=60, temperature=0.1)
            if s:
                short_summaries.append(s)
        except Exception as e:
            print(f"[Stage1 Error] {variable_name}: {e}")

        if sleep_sec > 0:
            time.sleep(sleep_sec)

    if len(short_summaries) == 0:
        return ""

    # 如果只有一段，就直接回傳
    if len(short_summaries) == 1:
        return clean_summary(short_summaries[0])

    # Stage 2: 合成 final summary
    final_prompt = build_final_prompt(variable_name, short_summaries)
    try:
        final_summary = call_ollama(final_prompt, num_predict=80, temperature=0.1)
        return clean_summary(final_summary)
    except Exception as e:
        print(f"[Stage2 Error] {variable_name}: {e}")
        # fallback：回傳前兩段合併
        return clean_summary(" ".join(short_summaries[:2]))

# =========================
# 7. 檢查 Ollama 是否可用
# =========================
def check_ollama():
    test_prompt = "Reply with only: OK"
    try:
        out = call_ollama(test_prompt, num_predict=5, temperature=0.0)
        print(f"Ollama 測試輸出: {out}")
        return True
    except Exception as e:
        print(f"Ollama 連線失敗: {e}")
        return False

if not check_ollama():
    raise RuntimeError("無法連線到 Ollama，請先確認 ollama serve 與模型已可使用")

# =========================
# 8. 逐列逐變量產生 summary
# =========================
SAVE_EVERY_N_ROWS = 50  # 每處理幾列先存一次，避免中途斷掉

for var, text_cols in variable_to_textcols.items():
    summary_col = f"summary_{var}"
    summaries = []

    print(f"\n開始處理變量: {var}")

    # 如果已存在欄位且你想續跑，可讀舊值
    existing_values = df[summary_col].tolist() if summary_col in df.columns else None

    for idx, row in tqdm(df.iterrows(), total=len(df)):
        # 續跑模式：已有結果就跳過
        if existing_values is not None:
            existing_val = existing_values[idx]
            if pd.notna(existing_val) and str(existing_val).strip():
                summaries.append(existing_val)
                continue

        texts = [row[c] for c in text_cols if c in row.index and pd.notna(row[c])]

        if len(texts) == 0:
            summaries.append("")
            continue

        summary = summarize_texts_two_stage(var, texts, sleep_sec=0.0)
        summaries.append(summary)

        # 定期存檔
        if (idx + 1) % SAVE_EVERY_N_ROWS == 0:
            df.loc[:idx, summary_col] = summaries
            df.to_csv(output_path, index=False)
            print(f"已暫存到: {output_path} (row {idx + 1})")

    df[summary_col] = summaries

# =========================
# 9. 存檔
# =========================
df.to_csv(output_path, index=False)
print(f"\n完成，已輸出到: {output_path}")