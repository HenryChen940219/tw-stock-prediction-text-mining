"""
Step 4：文本前處理（對應報告第 3.2.3 節）
  - 自訂 jieba 詞庫、停用詞、詞形還原
  - clean_text()：去噪、去符號
  - segment_and_lemmatize()：斷詞 + 詞形還原
  - 輸出：data/news_{company_id}_preprocessed.csv

  對象：大盤（TWII）及四支個股（2330、3231、2368、3017）皆執行，
        與報告 3.2.3 節以 TWII 為主體說明的前處理流程一致。
"""

import jieba
import jieba.posseg as pseg
import pandas as pd
import re
import os
from config import COMPANIES, DATA_DIR

# ── 1. 自訂詞庫 ───────────────────────────────────────────────
CUSTOM_WORDS = [
    "金像電", "台積電", "AI伺服器", "半導體", "晶圓代工", "蘋果供應鏈",
    "聯發科", "鴻海", "緯創", "奇鋐", "2%", "上漲", "上升", "上揚",
    "下降", "下跌", "下滑", "大盤", "指數", "台積電", "散熱模組",
    "熱管理", "電子零組件", "PCB", "印刷電路板", "伺服器",
]
for w in CUSTOM_WORDS:
    jieba.add_word(w)

# ── 2. 停用詞 ─────────────────────────────────────────────────
STOPWORDS = set("""
的 了 是 在 有 與 也 就 都 會 被 這 那 來 去 要
人 大家 今天 昨天 明天 現在 真的 覺得 不是 怎麼 因為 所以 如果
請問 問卦 八卦 新聞 Re 開箱 問題 幫忙 更新 官方 網路
我 你 他 她 它 他們 她們 我們 你們 很多 非常 比較
啦 喔 呀 嗯 喂 XD QQ 一下 一個 可能 但是 然後 而且 因此
""".split())

# ── 3. 詞形還原 ───────────────────────────────────────────────
LEMMA_MAP = {
    "學習": "學", "學了": "學", "學過": "學",
    "影響力": "影響", "影響到": "影響", "受影響": "影響",
    "成長": "增長",
    "上揚": "上升", "攀升": "上升", "上漲": "上升",
    "下降": "下跌", "下滑": "下跌",
    "公司": "企業", "廠商": "企業",
    "報導": "新聞", "文章": "新聞",
}

# ── 4. 噪音短語 ───────────────────────────────────────────────
NOISE_PHRASES = [
    "閱讀全文", "延伸閱讀", "點我看更多", "更多內容", "點擊看全文",
    "限時免費中", "相關報導", "加入會員", "立即下載", "新聞來源",
    "立即報名", "更多精彩內容", "請按此", "立即看", "更多資訊",
    "推薦閱讀", "立即了解更多",
]


# ── 函式 ──────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    if pd.isna(text):
        return ""
    text = text.replace("\n", " ").strip().lower()
    text = re.sub(r"[—\-_]+", " ", text)
    text = re.sub(r"[^一-鿿\w\s%]", " ", text)  # 保留中文、英數、%
    for phrase in NOISE_PHRASES:
        text = text.replace(phrase, " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def segment_and_lemmatize(text: str) -> str:
    words  = jieba.lcut(text)
    result = []
    for w in words:
        w = w.strip()
        if len(w) <= 1 or w in STOPWORDS:
            continue
        w = LEMMA_MAP.get(w, w)
        result.append(w)
    return " ".join(result)


def preprocess_company(company_id: str, name: str):
    src  = os.path.join(DATA_DIR, f"news_{company_id}_with_content.csv")
    dest = os.path.join(DATA_DIR, f"news_{company_id}_preprocessed.csv")

    if not os.path.exists(src):
        print(f"  ⚠️ {src} 不存在，請先執行 03_fetch_content.py")
        return

    if os.path.exists(dest):
        print(f"  {name} 前處理檔已存在，跳過。")
        return

    df = pd.read_csv(src, parse_dates=["date"])
    df = df.dropna(subset=["content"]).copy()

    print(f"  {name}：共 {len(df)} 篇，開始前處理...")
    df["clean_text"] = df["content"].apply(clean_text)
    df["clean_text"] = df["clean_text"].apply(segment_and_lemmatize)

    # 移除前處理後空白的列
    df = df[df["clean_text"].str.strip() != ""].reset_index(drop=True)
    df.to_csv(dest, index=False, encoding="utf-8-sig")
    print(f"  ✅ {name} 前處理完成（{len(df)} 篇）→ {dest}")


def main():
    print("=== Step 4：文本前處理（報告 3.2.3 節） ===\n")
    for cid, info in COMPANIES.items():
        preprocess_company(cid, info["name"])
    print("\n所有公司文本前處理完成。")


if __name__ == "__main__":
    main()
