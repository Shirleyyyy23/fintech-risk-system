"""
W1 D2 - 信用风险评估：预处理
================================================
输入：data/raw/credit_risk_eda.csv   (31,415 行 / 16 字段)
输出：data/processed/credit_clean.csv  (建模可用的干净宽表)

预处理做 4 件事，每件都有原因：
  1. 文字列 -> 数字（one-hot 编码）
     原因：模型只认数字，不认 "RENT"/"MORTGAGE" 这种单词
  2. 金额列取对数（log1p）
     原因：年收入最高 203 万、贷款额最高 3.5 万，长尾极端值会把模型带偏；
           取对数后压缩量级差异，分布更接近正态
  3. 去掉冗余的分组列（LTI Group 等）
     原因：它们已经由数值列派生（如 LTI Group 来自 Loan % of Income），
           留着等于把同一个信息喂两次，影响可解释性
  4. 不做缺失值填充
     原因：EDA 已确认这份数据 0 缺失，无需多此一举

运行：python src/preprocessing/prep_credit.py
"""

from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "credit_risk_eda.csv"
OUT_DIR = ROOT / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT = OUT_DIR / "credit_clean.csv"

TARGET = "Default Status"

# 冗余分组列：由数值列派生而来，去掉避免重复信息
DROP_COLS = ["LTI Group", "Income Group", "Age Group", "Interest Rate Group"]
# 长尾金额列：取对数压缩
LOG_COLS = ["Annual Income", "Loan Amount"]


def main():
    print("=" * 60)
    print("信用数据预处理")
    print("=" * 60)

    df = pd.read_csv(RAW)
    print(f"[1] 读入原始数据: {df.shape[0]:,} 行 × {df.shape[1]} 列")
    print(f"    违约率: {df[TARGET].mean():.2%}")

    # --- 第 1 步：删冗余列 ---
    df = df.drop(columns=DROP_COLS)
    print(f"[2] 删除 {len(DROP_COLS)} 个冗余分组列 -> {df.shape[1]} 列")

    # --- 第 2 步：金额取对数 ---
    for c in LOG_COLS:
        df[c + "_log"] = np.log1p(df[c])
    df = df.drop(columns=LOG_COLS)  # 保留 log 版，删原始版
    print(f"[3] 金额列 {LOG_COLS} 已改为 log1p 版本")

    # --- 第 3 步：文字列 one-hot ---
    cat_cols = df.select_dtypes(include=["str", "object"]).columns.tolist()
    print(f"[4] 文字列 one-hot 编码: {cat_cols}")
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True, dtype=int)
    print(f"    编码后: {df.shape[1]} 列（目标列 stays {TARGET}）")

    # --- 第 4 步：全数值化检查 ---
    non_num = df.select_dtypes(exclude=[np.number]).columns.tolist()
    assert not non_num, f"还有非数值列没处理: {non_num}"
    assert df.isna().sum().sum() == 0, "存在缺失值，需先处理"
    print("[5] 校验通过：全部数值、0 缺失")

    # 把目标列挪到最后一列（习惯：标签放最后）
    cols = [c for c in df.columns if c != TARGET] + [TARGET]
    df = df[cols]

    df.to_csv(OUT, index=False, encoding="utf-8")
    print(f"[6] 已保存: {OUT}")
    print(f"    最终形状: {df.shape[0]:,} 行 × {df.shape[1]} 列")
    print(f"    列名预览: {list(df.columns[:8])} ... {list(df.columns[-3:])}")


if __name__ == "__main__":
    main()
