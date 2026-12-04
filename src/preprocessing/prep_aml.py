"""
W1 D2 - 反洗钱 AML：预处理
================================================
输入：data/raw/aml_100k.csv   (748,869 行 × 59 字段, 447MB)
输出：data/processed/aml_clean.csv  (建模可用的干净宽表)

⚠️ 两个核心难点，脚本就是为处理它们而写：

难点 1 —— 极端不平衡：全量只有 411 笔可疑 / 74.9 万（0.055%）
   做法：下采样。保留全部 411 笔可疑 + 随机抽 4,110 笔正常（1:10）
   原因：不平衡到这个程度，直接喂模型会"全预测正常"就有 99.95% 准确率，
         但一个坏人都抓不到。下采样后比例变成 1:10，模型才学得动。
         （副作用：丢掉大量正常样本，后面用 PR-AUC/召回率评估而非准确率）

难点 2 —— 文件 447MB，不能整份反复读
   做法：usecols 只读需要的 12 列 + 分批思路
   原因：读 59 列进内存既慢又浪费，我们只需要建模用得上的字段

其他处理：
   - 时间列解析 -> hour / dow（星期几）/ day，这是老师要的"时间维度"
   - 文字列 one-hot 编码（channel/category/currency 等，模型只认数字）
   - 金额取对数（交易金额跨度大）

运行：python src/preprocessing/prep_aml.py
"""

from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "aml_100k.csv"
OUT_DIR = ROOT / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT = OUT_DIR / "aml_clean.csv"

TARGET = "is_suspicious"
# 只挑建模用得上的列（447MB -> 只读这些，省内存）
KEEP = [
    "amount", "currency", "direction", "channel", "category",
    "location_country", "timestamp_initiated", "is_suspicious",
    "balance_before", "balance_after",
    "velocity_features.txn_count_24h", "velocity_features.amount_sum_24h",
    "velocity_features.amount_zscore", "velocity_features.unique_counterparties_24h",
]
NEG_RATIO = 10  # 1 笔可疑 : 10 笔正常
SEED = 42


def main():
    print("=" * 60)
    print("AML 数据预处理")
    print("=" * 60)

    # --- 第 1 步：只读需要的列 ---
    print(f"[1] 只读 {len(KEEP)} 个必要列（跳过其余 47 列，省内存）...")
    df = pd.read_csv(RAW, usecols=KEEP, low_memory=False)
    print(f"    读入: {df.shape[0]:,} 行 × {df.shape[1]} 列")

    # --- 第 2 步：确认不平衡程度 ---
    n_pos = int(df[TARGET].sum())
    print(f"[2] 可疑交易: {n_pos} 笔 / {len(df):,} = {n_pos/len(df):.4%}")

    # --- 第 3 步：时间维度 ---
    ts = pd.to_datetime(df["timestamp_initiated"], errors="coerce", utc=True)
    df["hour"] = ts.dt.hour
    df["dow"] = ts.dt.day_of_week   # pandas 3.x 用 day_of_week（dayofweek 已弃用）
    df["day"] = ts.dt.day
    df = df.drop(columns=["timestamp_initiated"])
    print(f"[3] 时间解析完成 -> 派生 hour / dow / day（时间维度硬指标）")

    # --- 第 4 步：缺失值处理 ---
    # 全量有 3 列少量缺失：balance_before/after (135条)、location_country (87条)
    # 标准做法：数值列用中位数填（不受极端值影响），文字列用众数填（出现最多的值）
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())
    df["location_country"] = df["location_country"].fillna(df["location_country"].mode()[0])
    print("[4] 缺失值已填充：数值列用中位数，文字列用众数")

    # --- 第 5 步：金额取对数（金额跨度大）---
    df["amount"] = np.log1p(df["amount"].clip(lower=0))
    print("[5] amount 已取 log1p")

    # --- 第 5 步：文字列 one-hot ---
    cat_cols = ["currency", "direction", "channel", "category", "location_country"]
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True, dtype=int)
    print(f"[6] 文字列 one-hot 完成 -> {df.shape[1]} 列")

    # --- 第 7 步：下采样（核心）---
    pos = df[df[TARGET]]
    neg = df[~df[TARGET]]
    n_neg_keep = min(len(neg), n_pos * NEG_RATIO)
    neg_sample = neg.sample(n=n_neg_keep, random_state=SEED)
    balanced = pd.concat([pos, neg_sample], axis=0)
    # 打乱顺序，避免前 411 行全是正样本导致训练偏差
    balanced = balanced.sample(frac=1, random_state=SEED).reset_index(drop=True)
    print(f"[7] 下采样: 全部 {len(pos)} 笔可疑 + {len(neg_sample):,} 笔正常 (1:{NEG_RATIO})")
    print(f"    结果: {len(balanced):,} 行, 可疑率 {balanced[TARGET].mean():.2%}")

    # --- 第 8 步：校验 ---
    # 坑：is_suspicious 是 True/False（bool），numpy 不认它是数值 -> 转成 0/1
    balanced[TARGET] = balanced[TARGET].astype(int)
    non_num = balanced.select_dtypes(exclude=[np.number]).columns.tolist()
    assert not non_num, f"还有非数值列: {non_num}"
    assert balanced.isna().sum().sum() == 0, "存在缺失值"
    print("[8] 校验通过：全部数值、0 缺失")

    # 目标列挪到最后
    cols = [c for c in balanced.columns if c != TARGET] + [TARGET]
    balanced = balanced[cols]

    balanced.to_csv(OUT, index=False, encoding="utf-8")
    print(f"[9] 已保存: {OUT}")
    print(f"    最终形状: {balanced.shape[0]:,} 行 × {balanced.shape[1]} 列")


if __name__ == "__main__":
    main()
