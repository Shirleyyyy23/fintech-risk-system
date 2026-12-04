"""
W1 D3 - 反洗钱 AML：异常检测 + 分类
================================================
输入：data/processed/aml_clean.csv (4,521 × 57，已下采样 1:10)
输出：
  - models/aml_model.json          (训练好的 XGBoost 分类器)
  - outputs/aml_metrics.txt        (评估指标)
  - outputs/aml_shap.png           (SHAP 特征重要性图)

做了两个模型对比（作品的"对比实验"亮点）：
  ① Isolation Forest：无监督异常检测，不需要标签，靠"偏离正常模式"找可疑
  ② XGBoost：监督分类，用下采样后的标签训练

评估指标：PR-AUC（平均精度）和召回率 —— 不用准确率！
   原因：极不平衡时准确率会骗人，我们关心的是"多少可疑交易被抓到"（召回）
        和"报警的里面多少是真的"（精确率）

运行：python src/models/train_aml.py
"""

from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, average_precision_score, classification_report,
    confusion_matrix, precision_recall_curve,
)
from sklearn.ensemble import IsolationForest
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed" / "aml_clean.csv"
MODELS = ROOT / "models"
OUT = ROOT / "outputs"
MODELS.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)

TARGET = "is_suspicious"
SEED = 42


def main():
    print("=" * 60)
    print("反洗钱 AML：异常检测 + 分类对比")
    print("=" * 60)

    df = pd.read_csv(DATA)
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    print(f"[1] 特征 {X.shape[1]} 个，样本 {len(df):,}，可疑率 {y.mean():.2%}（下采样后）")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )
    print(f"[2] 切分: 训练 {len(X_tr):,} / 测试 {len(X_te):,}")

    metrics = "反洗钱 AML - 模型对比结果\n" + "=" * 50 + "\n"
    metrics += f"样本: {len(df):,} | 特征: {X.shape[1]} | 可疑率(下采样后): {y.mean():.2%}\n\n"

    # ---------- 模型 1：Isolation Forest（无监督）----------
    print("\n[3] Isolation Forest（无监督异常检测）...")
    iso = IsolationForest(
        n_estimators=200,
        contamination=0.1,   # 预期异常比例 ~10%（下采样后的比例）
        random_state=SEED,
        n_jobs=-1,
    )
    iso.fit(X_tr)
    iso_pred = (iso.predict(X_te) == -1).astype(int)  # -1=异常 -> 1
    iso_recall = y_te[iso_pred == 1].sum() / y_te.sum()
    print(f"    召回率: {iso_recall:.4f}（抓到多少可疑交易）")
    metrics += f"【Isolation Forest - 无监督】\n召回率: {iso_recall:.4f}\n"
    metrics += f"混淆矩阵:\n{confusion_matrix(y_te, iso_pred)}\n\n"

    # ---------- 模型 2：XGBoost（监督分类）----------
    print("\n[4] XGBoost（监督分类）...")
    spw = (y_tr == 0).sum() / (y_tr == 1).sum()
    clf = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        scale_pos_weight=spw,
        eval_metric="aucpr",
        random_state=SEED,
        n_jobs=-1,
    )
    clf.fit(X_tr, y_tr)
    proba = clf.predict_proba(X_te)[:, 1]
    pred = (proba >= 0.5).astype(int)
    auc = roc_auc_score(y_te, proba)
    ap = average_precision_score(y_te, proba)  # PR-AUC
    recall = y_te[pred == 1].sum() / y_te.sum()
    print(f"    ROC-AUC: {auc:.4f}")
    print(f"    PR-AUC (平均精度): {ap:.4f}  ← 不平衡数据的核心指标")
    print(f"    召回率: {recall:.4f}")
    print("\n    分类报告:")
    print(classification_report(y_te, pred, target_names=["正常", "可疑"], digits=3))
    cm = confusion_matrix(y_te, pred)
    print(f"    混淆矩阵:\n{cm}")

    metrics += f"【XGBoost - 监督分类】\nROC-AUC: {auc:.4f}\nPR-AUC: {ap:.4f}\n召回率: {recall:.4f}\n\n"
    metrics += classification_report(y_te, pred, target_names=["正常", "可疑"], digits=3)
    metrics += f"\n混淆矩阵:\n{cm}\n"

    imp = pd.Series(clf.feature_importances_, index=X.columns).sort_values(ascending=False)
    metrics += "\nTop 10 特征重要性:\n"
    for name, val in imp.head(10).items():
        metrics += f"  {name}: {val:.4f}\n"

    (OUT / "aml_metrics.txt").write_text(metrics, encoding="utf-8")
    clf.save_model(str(MODELS / "aml_model.json"))
    print(f"\n[5] 模型已保存: models/aml_model.json")

    # ---------- SHAP ----------
    print("[6] 计算 SHAP 值...")
    import shap
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sample = X_te.sample(n=min(500, len(X_te)), random_state=SEED)
    explainer = shap.TreeExplainer(clf)
    shap_values = explainer.shap_values(sample)
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, sample, show=False, max_display=12)
    plt.tight_layout()
    plt.savefig(OUT / "aml_shap.png", dpi=120, bbox_inches="tight")
    plt.close()
    print(f"    SHAP 图已保存: outputs/aml_shap.png")
    print("\n    最重要的 5 个特征:")
    for name, val in imp.head(5).items():
        print(f"      {name}: {val:.4f}")
    print(f"\n完整指标: {OUT / 'aml_metrics.txt'}")


if __name__ == "__main__":
    main()
