import os

# ── 路徑設定 ────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_DIR  = os.path.join(BASE_DIR, "data")
RES_DIR   = os.path.join(DATA_DIR, "results")
CHART_DIR = os.path.join(BASE_DIR, "charts")

for _d in [DATA_DIR, RES_DIR, CHART_DIR]:
    os.makedirs(_d, exist_ok=True)

# ── 資料時間範圍 ─────────────────────────────────────────────
START_DATE = "2020-01-01"
END_DATE   = "2025-10-31"

START_YEAR = START_DATE[:4]   # "2020"
END_YEAR   = END_DATE[:4]     # "2025"

TRAIN_END = "2023-01-01"   # 訓練集截止（不含）
VAL_END   = "2024-01-01"   # 驗證集截止（不含）
# TEST = VAL_END ~ END_DATE


def price_fname(cid: str) -> str:
    """
    回傳股價 CSV 檔名，格式與報告 3.2.1 節一致。
    例：TWII → TWII_2020_2025.csv
        2330 → 2330_2020_2025.csv
    """
    return f"{cid}_{START_YEAR}_{END_YEAR}.csv"

# ── 漲幅門檻 ─────────────────────────────────────────────────
THRESHOLDS = [1, 2, 3, 4, 5, 6]

# ── 股票代號 & 公司資訊 & 關鍵字 ────────────────────────────
COMPANIES = {
    "TWII": {
        "name"    : "大盤",
        "ticker"  : "^TWII",
        "keywords": ["大盤", "TWII", "加權指數", "台股", "台灣股市", "股市", "指數"],
    },
    "2330": {
        "name"    : "台積電",
        "ticker"  : "2330.TW",
        "keywords": ["台積電", "2330TW", "2330", "台股", "台灣股市", "股市", "指數"],
    },
    "3231": {
        "name"    : "緯創",
        "ticker"  : "3231.TW",
        "keywords": [
            "緯創", "緯創股價", "緯創股市", "緯創股票", "緯創代工",
            "緯創營收", "緯創法人", "緯創外資", "緯創目標價",
            "緯創供應鏈", "緯創伺服器",
        ],
    },
    "2368": {
        "name"    : "金像電",
        "ticker"  : "2368.TW",
        "keywords": ["金像電", "2368", "台股", "台灣股市", "股市"],
    },
    "3017": {
        "name"    : "奇鋐",
        "ticker"  : "3017.TW",
        "keywords": [
            "奇鋐", "台股", "台灣股市", "散熱", "3017",
            "熱管理", "電子零組件", "電子設備",
        ],
    },
}

# ── TF-IDF 設定 ───────────────────────────────────────────────
TFIDF_MAX_FEATURES = 300

# ── 模型超參數 ────────────────────────────────────────────────
OCSVM_PARAMS = {"kernel": "rbf", "gamma": "scale", "nu": 0.1}
CNN_EPOCHS   = 15
CNN_BATCH    = 32
CNN_PATIENCE = 1
RF_PARAMS    = {"n_estimators": 100, "max_depth": 10, "random_state": 42, "n_jobs": -1}
SMOTE_K      = 2   # k_neighbors（少數樣本極少時用 2 避免報錯）
