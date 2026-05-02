"""
Step 3：抓取新聞完整內文（對應報告第 3.2.2 節，屬新聞爬取的後半段）
  - 讀取 data/news_{company_id}_filtered.csv
  - 對每篇新聞的 URL 抓取內文（BeautifulSoup）
  - 支援斷點續傳：已抓過的 URL 不重複抓
  - 輸出：data/news_{company_id}_with_content.csv

  對象：大盤（TWII）及四支個股（2330、3231、2368、3017）皆執行，
        與報告 3.2.2 節以 TWII 為主體說明的流程一致。
"""

import requests
import pandas as pd
import os
import time
from bs4 import BeautifulSoup
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
from config import COMPANIES, DATA_DIR

WORKERS = 3   # 同時抓取的執行緒數


def fetch_article_content(url: str) -> str | None:
    """抓取鉅亨網單篇新聞內文"""
    time.sleep(0.3)
    try:
        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=6)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")

        # 新版結構
        main = soup.find("main", id="article-container")
        if main:
            paras = main.find_all("p")
            text  = " ".join(p.get_text(strip=True) for p in paras if p.get_text(strip=True))
            return text if text else None

        # 舊版結構（備援）
        paras = soup.select("div.lh-copy p, div[itemprop='articleBody'] p")
        text  = " ".join(p.get_text(strip=True) for p in paras if p.get_text(strip=True))
        return text if text else None

    except Exception as e:
        print(f"\n  ❌ 抓取失敗 {url}：{e}")
        return None


def fetch_content_for_company(company_id: str, name: str):
    filtered_path = os.path.join(DATA_DIR, f"news_{company_id}_filtered.csv")
    out_path      = os.path.join(DATA_DIR, f"news_{company_id}_with_content.csv")

    if not os.path.exists(filtered_path):
        print(f"  ⚠️ {filtered_path} 不存在，請先執行 02_crawl_news.py")
        return

    df = pd.read_csv(filtered_path, parse_dates=["date"])

    # 斷點續傳：若 out 已存在，載入已完成的 URL 集合
    done_urls = set()
    if os.path.exists(out_path):
        done_df   = pd.read_csv(out_path)
        done_urls = set(done_df["url"].dropna())
        print(f"  {name}：已抓 {len(done_urls)} 篇，剩餘 {len(df) - len(done_urls)} 篇")

    todo = df[~df["url"].isin(done_urls)].copy()
    if todo.empty:
        print(f"  {name}：全部已完成。")
        return

    rows_list = [row.to_dict() for _, row in todo.iterrows()]
    results   = [None] * len(rows_list)

    def fetch_one(idx_row):
        idx, row = idx_row
        content = fetch_article_content(row["url"])
        return idx, {**row, "content": content}

    with ThreadPoolExecutor(max_workers=WORKERS) as executor:
        futures = {executor.submit(fetch_one, (i, r)): i for i, r in enumerate(rows_list)}
        with tqdm(total=len(rows_list), desc=f"  {name} 抓內文") as pbar:
            for future in as_completed(futures):
                idx, result = future.result()
                results[idx] = result
                pbar.update(1)

    new_df = pd.DataFrame(results)

    # 合併舊資料
    if os.path.exists(out_path):
        old_df = pd.read_csv(out_path)
        final  = pd.concat([old_df, new_df], ignore_index=True)
    else:
        final = new_df

    # 去掉沒有內文的列，去重
    final = final.dropna(subset=["content"])
    final = final.drop_duplicates("url").reset_index(drop=True)
    final.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"  ✅ {name} 儲存完成，共 {len(final)} 篇有內文 → {out_path}")


def main():
    print("=== Step 3：抓取新聞內文（報告 3.2.2 節後段） ===\n")
    print("預估時間：每篇約 1.2 秒，全部可能需要 30 分鐘～2 小時")
    print("（支援中斷後繼續，重跑不會重複抓）\n")

    for cid, info in COMPANIES.items():
        print(f"\n── {info['name']}（{cid}）──")
        fetch_content_for_company(cid, info["name"])

    print("\n所有公司新聞內文抓取完成。")


if __name__ == "__main__":
    main()
