import re
import time
import json
import requests
import pandas as pd
from pathlib import Path
from tqdm import tqdm


# =========================
# 1. 路徑設定
# =========================
input_path = "/home/tak/Time-LLM-mm/environment_text.csv"
output_path = "/home/tak/Time-LLM-mm/environment_text_with_text_summary.csv"
cache_path = "/home/tak/Time-LLM-mm/retrieved_text_summary_cache.json"


# =========================
# 2. Ollama 設定
# =========================
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3.2:3b"
REQUEST_TIMEOUT = 180

SAVE_EVERY_N_TEXTS = 100


# =========================
# 3. 讀資料
# =========================
df = pd.read_csv(input_path)

all_cols = df.columns.tolist()

retrieved_text_cols = [
    c for c in all_cols
    if c.startswith("retrieved_text_")
]

print(f"retrieved_text 欄位數: {len(retrieved_text_cols)}")


# =========================
# 4. 工具函式
# =========================
def normalize_text(text):
    text = str(text).replace("\n", " ").strip()
    text = re.sub(r"\s+", " ", text)
    return text


def clip_text(text, max_chars=900):
    text = normalize_text(text)
    return text[:max_chars]


def clean_summary(text):
    text = str(text).strip().replace("\n", " ")
    text = re.sub(r"\s+", " ", text)

    prefixes_to_remove = [
        "Summary:",
        "Background:",
        "Background summary:",
        "Here is a summary:",
        "Final summary:",
    ]

    for p in prefixes_to_remove:
        if text.startswith(p):
            text = text[len(p):].strip()

    # remove years like 1990, 2008, 2024
    text = re.sub(r"\b(18|19|20|21)\d{2}\b", "", text)

    # remove date-like expressions
    text = re.sub(
        r"\b(January|February|March|April|May|June|July|August|September|October|November|December)\b",
        "",
        text,
        flags=re.IGNORECASE
    )
    text = re.sub(r"\b(Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\b", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\bQ[1-4]\b", "", text, flags=re.IGNORECASE)

    # remove exact numbers if you also want no numbers
    text = re.sub(r"\b\d+(?:\.\d+)?\b", "", text)

    text = re.sub(r"\s+", " ", text)
    text = text.strip("\"' ,.;:-")

    return text


def call_ollama(prompt, model=MODEL_NAME, num_predict=60, temperature=0.1):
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


def build_text_summary_prompt(text):
    text = clip_text(text, max_chars=900)

    return f"""
    You are summarizing retrieved event text for time-series forecasting.

    Task:
    Compress the retrieved text into one short trend-oriented background signal.

    Rules:
    - Focus on trend, direction, pressure, momentum, volatility, or market condition
    - Explain whether the text implies upward pressure, downward pressure, stability, uncertainty, or volatility
    - Remove all years, dates, source names, exact numbers, and unnecessary details
    - Do not mention any year
    - Do not copy any date-like expression
    - Do not make direct numerical predictions
    - Output only 1 sentence
    - Maximum 35 words
    - No bullet points

    Retrieved text:
    {text}

    Summary:
    """.strip()


def summarize_single_text(text):
    if not isinstance(text, str):
        return ""

    text = normalize_text(text)

    if not text:
        return ""

    prompt = build_text_summary_prompt(text)

    try:
        return call_ollama(
            prompt,
            num_predict=60,
            temperature=0.1
        )
    except Exception as e:
        print(f"[Summary Error] {e}")
        return ""


def load_cache(cache_path):
    path = Path(cache_path)

    if not path.exists():
        return {}

    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_cache(cache, cache_path):
    path = Path(cache_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)


def check_ollama():
    try:
        out = call_ollama(
            "Reply with only: OK",
            num_predict=5,
            temperature=0.0
        )
        print(f"Ollama 測試輸出: {out}")
        return True
    except Exception as e:
        print(f"Ollama 連線失敗: {e}")
        return False


if not check_ollama():
    raise RuntimeError("無法連線到 Ollama，請確認 ollama serve 與模型已啟動")


# =========================
# 5. 收集 unique retrieved text
# =========================
unique_texts = set()

for col in tqdm(retrieved_text_cols, desc="Collect unique texts"):
    values = df[col].dropna().astype(str)

    for v in values:
        v = normalize_text(v)

        if v:
            unique_texts.add(v)

unique_texts = sorted(unique_texts)

print(f"unique retrieved text 數量: {len(unique_texts)}")


# =========================
# 6. 對 unique text 做 summary
# =========================
summary_cache = load_cache(cache_path)

print(f"已存在 cache 數量: {len(summary_cache)}")

processed_count = 0

for text in tqdm(unique_texts, desc="Summarizing unique texts"):

    if text in summary_cache:
        continue

    summary = summarize_single_text(text)

    summary_cache[text] = summary

    processed_count += 1

    if processed_count % SAVE_EVERY_N_TEXTS == 0:
        save_cache(summary_cache, cache_path)
        print(f"已暫存 cache: {cache_path}，新增 {processed_count} 筆")

save_cache(summary_cache, cache_path)

print(f"summary cache 完成，總數: {len(summary_cache)}")


# =========================
# 7. 將 retrieved_text_* 替換成 retrieved_text_summary_*
# =========================
summary_cols = {}

for col in tqdm(retrieved_text_cols, desc="Replacing retrieved text with summaries"):

    summary_col = col.replace(
        "retrieved_text_",
        "retrieved_text_summary_",
        1
    )

    summary_cols[summary_col] = df[col].apply(
        lambda x: summary_cache.get(normalize_text(x), "")
        if pd.notna(x) and normalize_text(x)
        else ""
    )


summary_df = pd.DataFrame(summary_cols)


# =========================
# 8. 刪除原始 retrieved_text_*，保留 summary
# =========================
df = df.drop(
    columns=retrieved_text_cols,
    errors="ignore"
)

df = pd.concat(
    [df, summary_df],
    axis=1
)


# =========================
# 9. 輸出
# =========================
Path(output_path).parent.mkdir(parents=True, exist_ok=True)

df.to_csv(output_path, index=False)

print(f"\n完成，已輸出到: {output_path}")
print(f"刪除原始 retrieved_text 欄位數: {len(retrieved_text_cols)}")
print(f"新增 retrieved_text_summary 欄位數: {len(summary_df.columns)}")