"""
Step 2：爬取鉅亨網新聞（對應報告第 3.2.2 節）
  流程：
    1. 逐年從鉅亨網 API 爬取台股新聞標題列表（全市場）
       → data/raw_news_{year}.csv
    2. 針對每家公司，用關鍵字過濾，並只保留交易日的新聞
       → data/news_{company_id}_filtered.csv

  注意：報告 3.2.2 節以大盤（TWII）為範例說明爬取流程；
        TWII 的新聞過濾結果（news_TWII_filtered.csv）僅供確認，
        後續步驟（內文抓取 → 前處理 → 建立標籤 → 模型訓練）
        只對 2330、3231、2368、3017 四支個股進行。

  斷點續傳：若 raw_news_{year}.csv 已存在則跳過。
"""

import requests
import pandas as pd
import os
import time
from datetime import datetime, timedelta
from config import COMPANIES, DATA_DIR, START_DATE, END_DATE, price_fname


# ── 工具函式 ─────────────────────────────────────────────────

def _year_ranges():
    """產生每一年的 (start, end) 字串列表"""
    start_y = int(START_DATE[:4])
    end_y   = int(END_DATE[:4])
    ranges  = []
    for y in range(start_y, end_y + 1):
        s = f"{y}-01-01"
        e = f"{y}-12-31" if y < end_y else END_DATE
        ranges.append((str(y), s, e))
    return ranges


def fetch_news_by_range(start_date: str, end_date: str, step_days: int = 10) -> list:
    """分段爬取 start_date ~ end_date 的新聞（每次爬 step_days 天）"""
    all_items = []
    cur = datetime.strptime(start_date, "%Y-%m-%d")
    end = datetime.strptime(end_date,   "%Y-%m-%d")

    while cur <= end:
        nxt      = min(cur + timedelta(days=step_days), end)
        start_ts = int(cur.timestamp())
        end_ts   = int(nxt.timestamp())

        page = 1
        while True:
            url = (
                "https://api.cnyes.com/media/api/v1/newslist/category/tw_stock_news"
                f"?startAt={start_ts}&endAt={end_ts}&page={page}&limit=30"
            )
            try:
                resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
                if resp.status_code != 200:
                    break
                data = resp.json().get("items", {}).get("data", [])
                if not data:
                    break
                for item in data:
                    ts = datetime.fromtimestamp(item["publishAt"])
                    all_items.append({
                        "date"  : ts.strftime("%Y-%m-%d"),
                        "title" : item["title"],
                        "newsId": item["newsId"],
                        "url"   : f"https://news.cnyes.com/news/id/{item['newsId']}",
                        "source": item.get("source", ""),
                    })
                page += 1
                time.sleep(0.4)
            except Exception as e:
                print(f"    ⚠️ 爬取失敗（{cur.date()} ~ {nxt.date()} p{page}）：{e}")
                break

        print(f"  ✅ {cur.strftime('%Y-%m-%d')} ~ {nxt.strftime('%Y-%m-%d')}，累積 {len(all_items)} 則")
        cur = nxt + timedelta(days=1)
        time.sleep(0.8)

    return all_items


def crawl_raw_news():
    """爬取每一年的原始台股新聞（斷點續傳）"""
    for year, s, e in _year_ranges():
        out = os.path.join(DATA_DIR, f"raw_news_{year}.csv")
        if os.path.exists(out):
            print(f"  raw_news_{year}.csv 已存在，跳過。")
            continue
        print(f"\n== 爬取 {year} 年新聞 ==")
        items = fetch_news_by_range(s, e)
        df = pd.DataFrame(items)
        if not df.empty:
            df["date"] = pd.to_datetime(df["date"])
            df = df.sort_values("date").drop_duplicates("url").reset_index(drop=True)
        df.to_csv(out, index=False, encoding="utf-8-sig")
        print(f"  ✅ {year} 年儲存完成，共 {len(df)} 則 → {out}")


# ── 取得交易日清單 ────────────────────────────────────────────

def get_trading_dates(company_id: str) -> set:
    price_path = os.path.join(DATA_DIR, price_fname(company_id))
    if not os.path.exists(price_path):
        print(f"  警告：找不到 {price_path}，請先執行 01_download_stock_price.py")
        return set()
    df = pd.read_csv(price_path, parse_dates=["date"])
    return set(df["date"].dt.date)


# ── 依公司關鍵字過濾 ──────────────────────────────────────────

def filter_company_news(company_id: str, info: dict, trading_dates: set):
    all_dfs = []
    for year, _, _ in _year_ranges():
        raw_path = os.path.join(DATA_DIR, f"raw_news_{year}.csv")
        if not os.path.exists(raw_path):
            print(f"  警告：{raw_path} 不存在，請先爬取原始新聞。")
            continue
        df = pd.read_csv(raw_path, parse_dates=["date"])
        df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.date

        # 只保留交易日
        df = df[df["date"].isin(trading_dates)].copy()

        # 關鍵字篩選（標題包含任一關鍵字）
        pattern = "|".join(info["keywords"])
        mask    = df["title"].str.contains(pattern, case=False, na=False)
        df      = df[mask].copy()

        all_dfs.append(df)

    if not all_dfs:
        return pd.DataFrame()

    merged = pd.concat(all_dfs, ignore_index=True)
    merged = merged.drop_duplicates("url").sort_values("date").reset_index(drop=True)
    return merged


def main():
    print("=== Step 2：爬取鉅亨網新聞（報告 3.2.2 節） ===\n")

    # 1. 爬原始新聞
    print("── 階段 1：爬取原始台股新聞 ──")
    crawl_raw_news()

    # 2. 依公司過濾
    print("\n── 階段 2：依公司關鍵字過濾 ──")
    for cid, info in COMPANIES.items():
        out = os.path.join(DATA_DIR, f"news_{cid}_filtered.csv")
        if os.path.exists(out):
            print(f"  {info['name']} 過濾新聞已存在，跳過。")
            continue
        trading_dates = get_trading_dates(cid)
        if not trading_dates:
            continue
        df = filter_company_news(cid, info, trading_dates)
        df.to_csv(out, index=False, encoding="utf-8-sig")
        print(f"  ✅ {info['name']} 過濾完成，共 {len(df)} 則 → {out}")

    print("\n新聞爬取與過濾完成。")


if __name__ == "__main__":
    main()
