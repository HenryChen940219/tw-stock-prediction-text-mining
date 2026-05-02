"""
Step 7：加入 SMOTETomek 混合採樣的模型（對應報告第 3.2.5 節）
  模型（皆使用 Walk-Forward Validation）：
    - SMOTETomek + OCSVM  → 與 Baseline 一致，用正類（label=1）訓練
    - SMOTETomek + CNN
    - SMOTETomek + RF
  輸出：data/results/smote_{company_id}_{N}pct_{model}.csv

  OCSVM 訓練邏輯（與 Step 6 一致）：
    - 先以 SMOTETomek 擴充少數類（高漲幅日，label=1）的樣本數
    - 再用擴充後的正類樣本訓練 OCSVM
    - 預測：OCSVM 輸出 1（在訓練分布內）→ pred=1（預測為高漲）
"""

import os
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import OneClassSVM
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from imblearn.combine import SMOTETomek
from imblearn.over_sampling import SMOTE
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv1D, GlobalMaxPooling1D, Dropout, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

from config import (COMPANIES, THRESHOLDS, DATA_DIR, RES_DIR,
                    TFIDF_MAX_FEATURES, OCSVM_PARAMS, CNN_EPOCHS,
                    CNN_BATCH, CNN_PATIENCE, RF_PARAMS, SMOTE_K)

tf.get_logger().setLevel("ERROR")


# ── 共用工具 ──────────────────────────────────────────────────

def load_merged(company_id: str, threshold: int) -> pd.DataFrame:
    path = os.path.join(DATA_DIR, f"merged_{company_id}_{threshold}pct.csv")
    if not os.path.exists(path):
        return pd.DataFrame()
    return pd.read_csv(path, parse_dates=["date"])


def build_cnn(input_dim: int) -> Sequential:
    model = Sequential([
        Input(shape=(input_dim, 1)),
        Conv1D(32, kernel_size=3, activation="relu"),
        GlobalMaxPooling1D(),
        Dense(64, activation="relu"),
        Dropout(0.5),
        Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=Adam(learning_rate=0.001),
                  loss="binary_crossentropy",
                  metrics=["accuracy"])
    return model


def make_smote():
    return SMOTETomek(
        random_state=42,
        smote=SMOTE(k_neighbors=SMOTE_K, random_state=42),
    )


# ── Walk-Forward 共用邏輯 ─────────────────────────────────────

def walk_forward_base(df: pd.DataFrame):
    """產生 (history_df, today_df, test_dates) 以供迭代"""
    test_df    = df[df["split"] == "test"].copy()
    test_dates = sorted(test_df["date"].unique())
    history_df = df[df["split"].isin(["train", "val"])].copy()
    return history_df, test_df, test_dates


def tfidf_and_smote(history_df, vec=None):
    """對歷史資料做 TF-IDF + SMOTETomek，回傳 vec, X_res, y_res"""
    if vec is None:
        vec = TfidfVectorizer(max_features=TFIDF_MAX_FEATURES)
    X_hist = vec.fit_transform(history_df["clean_text"])
    y_hist = history_df["label"].values

    # 若少數類樣本 < k_neighbors+1，調低或跳過採樣
    n_min = min(np.bincount(y_hist)) if len(np.unique(y_hist)) > 1 else 0
    if n_min < 2:
        return vec, X_hist, y_hist

    try:
        smt    = make_smote()
        X_res, y_res = smt.fit_resample(X_hist, y_hist)
    except Exception:
        X_res, y_res = X_hist, y_hist

    return vec, X_res, y_res


def save_result(daily_results, company_id, threshold, model_name):
    df = pd.DataFrame(daily_results)
    if df.empty:
        return
    y_true = df["true_label"].values
    y_pred = df["pred_label"].values
    print(f"    測試集結果：\n{classification_report(y_true, y_pred, digits=3, zero_division=0)}")
    fname = f"smote_{company_id}_{threshold}pct_{model_name}.csv"
    df.to_csv(os.path.join(RES_DIR, fname), index=False, encoding="utf-8-sig")


# ── SMOTETomek + OCSVM ───────────────────────────────────────

def run_ocsvm_smote(df, company_id, threshold):
    """
    靜態切割 + SMOTETomek 後用正類（label=1）訓練 OCSVM。
    與 Baseline OCSVM（Step 6）邏輯一致：
      - 以 SMOTETomek 擴充高漲幅日（label=1）的樣本數後，
        只取正類訓練 OCSVM，學習「高漲幅日」的特徵分布。
      - OCSVM 輸出 1（在訓練分布內）→ pred=1（預測為高漲）。
    """
    train_df = df[df["split"] == "train"].copy()
    test_df  = df[df["split"] == "test"].copy()

    # TF-IDF 向量化 + SMOTETomek 擴充訓練資料
    vec, X_res, y_res = tfidf_and_smote(train_df)

    # 與 Baseline 一致：只用正類（label=1，高漲幅日）訓練 OCSVM
    X_train_pos = X_res[y_res == 1]
    model = OneClassSVM(**OCSVM_PARAMS)
    model.fit(X_train_pos)

    X_test     = vec.transform(test_df["clean_text"])
    ocsvm_pred = model.predict(X_test)
    # OCSVM 輸出 1=在訓練分布內（預測為高漲）, -1=在分布外（預測為非高漲）
    y_test_pred = np.where(ocsvm_pred == 1, 1, 0)

    result_df = pd.DataFrame({
        "date"       : test_df["date"].values,
        "true_label" : test_df["label"].values,
        "pred_label" : y_test_pred,
        "漲幅百分比" : test_df["漲幅百分比"].values,
    })
    y_true = result_df["true_label"].values
    y_pred = result_df["pred_label"].values
    print(f"    測試集結果：\n{classification_report(y_true, y_pred, digits=3, zero_division=0)}")

    fname = f"smote_{company_id}_{threshold}pct_OCSVM.csv"
    result_df.to_csv(os.path.join(RES_DIR, fname), index=False, encoding="utf-8-sig")


# ── SMOTETomek + CNN（Walk-Forward） ────────────────────────

def run_cnn_smote(df, company_id, threshold):
    history_df, test_df, test_dates = walk_forward_base(df)
    daily_results = []

    for i, cur_date in enumerate(test_dates):
        vec, X_res, y_res = tfidf_and_smote(history_df)

        today_df = test_df[test_df["date"] == cur_date]
        if today_df.empty:
            continue
        X_today = vec.transform(today_df["clean_text"])

        X_train_3d = np.expand_dims(X_res.toarray(), axis=2)
        X_test_3d  = np.expand_dims(X_today.toarray(), axis=2)

        model = build_cnn(X_train_3d.shape[1])
        es    = EarlyStopping(monitor="loss", patience=CNN_PATIENCE, restore_best_weights=True)
        model.fit(X_train_3d, y_res,
                  validation_data=(X_train_3d, y_res),
                  epochs=CNN_EPOCHS, batch_size=CNN_BATCH,
                  callbacks=[es], verbose=0)

        pred = int((model.predict(X_test_3d, verbose=0)[0][0]) > 0.5)
        daily_results.append({
            "date"       : cur_date,
            "true_label" : today_df["label"].values[0],
            "pred_label" : pred,
            "漲幅百分比" : today_df["漲幅百分比"].values[0],
        })

        today_real = test_df[test_df["date"] == cur_date].copy()
        history_df = pd.concat([history_df, today_real], ignore_index=True)

        if (i + 1) % 20 == 0 or i == len(test_dates) - 1:
            print(f"    CNN+SMOTE 進度：{i+1}/{len(test_dates)} 天")

    save_result(daily_results, company_id, threshold, "CNN")


# ── SMOTETomek + RF（Walk-Forward） ─────────────────────────

def run_rf_smote(df, company_id, threshold):
    history_df, test_df, test_dates = walk_forward_base(df)
    daily_results = []

    for i, cur_date in enumerate(test_dates):
        vec, X_res, y_res = tfidf_and_smote(history_df)

        today_df = test_df[test_df["date"] == cur_date]
        if today_df.empty:
            continue
        X_today = vec.transform(today_df["clean_text"])

        rf = RandomForestClassifier(**RF_PARAMS)
        rf.fit(X_res, y_res)
        pred = rf.predict(X_today)[0]

        daily_results.append({
            "date"       : cur_date,
            "true_label" : today_df["label"].values[0],
            "pred_label" : pred,
            "漲幅百分比" : today_df["漲幅百分比"].values[0],
        })

        today_real = test_df[test_df["date"] == cur_date].copy()
        history_df = pd.concat([history_df, today_real], ignore_index=True)

        if (i + 1) % 20 == 0 or i == len(test_dates) - 1:
            print(f"    RF+SMOTE 進度：{i+1}/{len(test_dates)} 天")

    save_result(daily_results, company_id, threshold, "RF")


# ── 主程式 ────────────────────────────────────────────────────

def main():
    print("=== Step 7：SMOTETomek 採樣模型訓練（報告 3.2.5 節） ===\n")

    for cid, info in COMPANIES.items():
        for t in THRESHOLDS:
            print(f"\n── {info['name']} | 門檻 {t}% ──")
            df = load_merged(cid, t)
            if df.empty:
                print("  資料不存在，跳過。")
                continue
            if df[df["split"] == "test"].empty:
                print("  測試集為空，跳過。")
                continue

            # OCSVM + SMOTETomek
            ocsvm_out = os.path.join(RES_DIR, f"smote_{cid}_{t}pct_OCSVM.csv")
            if not os.path.exists(ocsvm_out):
                print("  [SMOTETomek + OCSVM]")
                run_ocsvm_smote(df, cid, t)
            else:
                print("  [SMOTETomek + OCSVM] 已完成，跳過。")

            # CNN + SMOTETomek
            cnn_out = os.path.join(RES_DIR, f"smote_{cid}_{t}pct_CNN.csv")
            if not os.path.exists(cnn_out):
                print("  [SMOTETomek + CNN - Walk-Forward]")
                run_cnn_smote(df, cid, t)
            else:
                print("  [SMOTETomek + CNN] 已完成，跳過。")

            # RF + SMOTETomek
            rf_out = os.path.join(RES_DIR, f"smote_{cid}_{t}pct_RF.csv")
            if not os.path.exists(rf_out):
                print("  [SMOTETomek + RF - Walk-Forward]")
                run_rf_smote(df, cid, t)
            else:
                print("  [SMOTETomek + RF] 已完成，跳過。")

    print("\nSMOTETomek 模型全部完成。")


if __name__ == "__main__":
    main()
