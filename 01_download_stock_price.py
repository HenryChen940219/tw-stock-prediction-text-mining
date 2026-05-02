"""
Step 1：下載股價資料（對應報告第 3.2.1 節）
  - 使用 yfinance 下載各公司與大盤的歷史資料
  - 計算每日漲幅百分比
  - 輸出：data/{CID}_{START_YEAR}_{END_YEAR}.csv
      例：data/TWII_2020_2025.csv（即報告 3.2.1 節以大盤 TWII 為例說明的輸出檔）
          data/2330_2020_2025.csv、data/2368_2020_2025.csv、…（四支個股）

  注意：報告 3.2.1 節以大盤（TWII）為範例說明資料下載流程；
        TWII 在後續步驟中作為 Buy & Hold 基準，
        實際新聞分析與模型訓練對象為 2330、3231、2368、3017 四支個股。
"""

import yfinance as yf
import pandas as pd
import os
from config import COMPANIES, START_DATE, END_DATE, DATA_DIR, price_fname


def download_price(company_id: str, info: dict) -> pd.DataFrame:
    ticker = info["ticker"]
    print(f"  下載 {info['name']}（{ticker}）...")
    df = yf.download(ticker, start=START_DATE, end=END_DATE, auto_adjust=True, progress=False)

    if df.empty:
        print(f"  警告：{ticker} 無資料！")
        return pd.DataFrame()

    df = df.reset_index()

    # 相容 yfinance 多層欄位（新版本可能回傳 MultiIndex）
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0] if col[1] == "" else col[0] for col in df.columns]

    # 統一欄位名稱
    df.rename(columns={"Date": "date", "Close": "close", "Open": "open",
                        "High": "high", "Low": "low", "Volume": "volume"}, inplace=True)
    df["date"] = pd.to_datetime(df["date"])

    # 計算漲幅
    df["漲幅百分比"] = df["close"].pct_change() * 100
    df = df.dropna(subset=["漲幅百分比"]).reset_index(drop=True)

    return df[["date", "open", "high", "low", "close", "volume", "漲幅百分比"]]


def main():
    print("=== Step 1：下載股價資料（報告 3.2.1 節） ===")
    for cid, info in COMPANIES.items():
        out_path = os.path.join(DATA_DIR, price_fname(cid))
        if os.path.exists(out_path):
            print(f"  {info['name']} 已存在，跳過。")
            continue
        df = download_price(cid, info)
        if not df.empty:
            df.to_csv(out_path, index=False, encoding="utf-8-sig")
            print(f"  ✅ {info['name']} 儲存完成（{len(df)} 筆）→ {out_path}")

    print("\n所有股價資料下載完成。")


if __name__ == "__main__":
    main()
