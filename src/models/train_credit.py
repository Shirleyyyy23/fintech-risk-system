"""
W1 D3 - 信用风险评估：建模 + SHAP 可解释
================================================
输入：data/processed/credit_clean.csv (31,415 × 22)
输出：
  - models/credit_model.json      (训练好的 XGBoost 模型)
  - outputs/credit_metrics.txt    (评估指标)
  - outputs/credit_shap.png       (SHAP 特征重要性图)

为什么用 XGBoost：表格数据上效果最好、速度快、能给出特征重要性。
为什么用 SHAP：监管要求"拒绝贷款必须给理由"，SHAP 能回答
              "这个人被拒，主要是哪几个因素造成的"——这是作品的核心亮点。

评估指标：AUC（不看准确率！违约率 21%，全预测不违约就有 78% 准确率但毫无用处）

运行：python src/models/train_credit.py
"""

from pathlib import Path
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed" / "credit_clean.csv"
MODELS = ROOT / "models"
OUT = ROOT / "outputs"
MODELS.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)

TARGET = "Default Status"
SEED = 42


def main():
    print("=" * 60)
    print("信用风险评估：XGBoost + SHAP")
    print("=" * 60)

    df = pd.read_csv(DATA)
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    print(f"[1] 特征 {X.shape[1]} 个，样本 {len(df):,}，违约率 {y.mean():.2%}")

    # 分层抽样：保证训练集/测试集的违约比例一致
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )
    print(f"[2] 切分: 训练 {len(X_tr):,} / 测试 {len(X_te):,}（分层抽样保持违约率）")

    # scale_pos_weight = 负样本数/正样本数，告诉模型"违约更重要"
    spw = (y_tr == 0).sum() / (y_tr == 1).sum()
    model = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=spw,     # 处理类别不平衡的关键参数
        eval_metric="auc",
        random_state=SEED,
        n_jobs=-1,
    )
    model.fit(X_tr, y_tr)
    print(f"[3] 训练完成（scale_pos_weight={spw:.2f} 平衡了违约/正常比例）")

    # 评估
    proba = model.predict_proba(X_te)[:, 1]
    pred = (proba >= 0.5).astype(int)
    auc = roc_auc_score(y_te, proba)
    print(f"[4] AUC = {auc:.4f}  (0.5=瞎猜, 1.0=完美, >0.8 算不错)")
    print("\n    分类报告:")
    print(classification_report(y_te, pred, target_names=["不违约", "违约"], digits=3))
    cm = confusion_matrix(y_te, pred)
    print(f"    混淆矩阵:\n{cm}")

    # 保存指标
    metrics = (
        f"信用风险评估 - XGBoost 结果\n"
        f"{'='*50}\n"
        f"样本: {len(df):,} | 特征: {X.shape[1]} | 违约率: {y.mean():.2%}\n"
        f"AUC: {auc:.4f}\n\n"
        f"{classification_report(y_te, pred, target_names=['不违约','违约'], digits=3)}\n"
        f"混淆矩阵:\n{cm}\n\n"
        f"Top 10 特征重要性:\n"
    )
    imp = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
    for name, val in imp.head(10).items():
        metrics += f"  {name}: {val:.4f}\n"
    (OUT / "credit_metrics.txt").write_text(metrics, encoding="utf-8")

    model.save_model(str(MODELS / "credit_model.json"))
    print(f"[5] 模型已保存: models/credit_model.json")

    # --- SHAP 可解释 ---
    print("[6] 计算 SHAP 值（解释每个预测）...")
    import shap
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 用测试集抽样算 SHAP（全量太慢）
    sample = X_te.sample(n=min(1000, len(X_te)), random_state=SEED)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(sample)
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, sample, show=False, max_display=12)
    plt.tight_layout()
    plt.savefig(OUT / "credit_shap.png", dpi=120, bbox_inches="tight")
    plt.close()
    print(f"    SHAP 图已保存: outputs/credit_shap.png")
    print("\n    最重要的 5 个特征:")
    for name, val in imp.head(5).items():
        print(f"      {name}: {val:.4f}")
    print(f"\n完整指标: {OUT / 'credit_metrics.txt'}")


if __name__ == "__main__":
    main()
