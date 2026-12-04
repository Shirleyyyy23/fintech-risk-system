# 金融风控智能决策系统（fintech-risk-system）

> 一个"贷前信用评分 + 贷中/贷后反洗钱监控"双引擎的银行智能风控系统。
> 独立完成《智能决策综合实践》实验；目标：跑通 6 大模块 + AI 模块、学到东西、产出求职作品。
> 数据来源：Hugging Face（2026-01 后合规）；满足"≥1万条/≥8字段/含时间维度/多源集成"。

## 项目结构
```
fintech-risk-system/
├── README.md               # 本文件
├── requirements.txt        # Python 依赖
├── .gitignore
├── data/                   # 数据层（raw 不入库，processed 可入库）
│   ├── raw/                # 原始下载（HF 两个数据集）
│   ├── processed/          # 清洗后宽表
│   └── external/           # 自造维度（时间/节假日、客户桥接维）
├── sql/                    # 数仓建表与 OLAP 查询
├── notebooks/              # 探索与建模笔记本
├── src/                    # 可复用脚本（采集/预处理/建模/可视/AI）
├── models/                 # 训练好的模型与适配器
├── dashboard/              # BI 看板文件（Power BI / Tableau）
├── ai_assets/             # AI 模块素材（知识库/微调数据/提示词）
├── reports/               # 分析/设计文档（Markdown）
├── docs/                  # 环境配置与运行说明、方法日志
└── outputs/               # 图表、录屏等产出物
```

## 环境搭建（详见 docs/环境配置.md）
- Python 3.11+，虚拟环境 `venv`；依赖见 `requirements.txt`
- 数据库：本地 MySQL 8.0，库名 `fintech_risk`（Navicat 管理）
- IDE：VSCode；版本管理：GitHub

## 快速复现（Windows / PowerShell）
```powershell
cd D:\fintech-risk-system
.\venv\Scripts\Activate.ps1          # 激活虚拟环境；重开终端要重新激活

# 1. 采集数据（HF 走 hf-mirror.com 镜像，国内免翻墙）
python src/ingestion/download_datasets.py

# 2. 预处理（产出 data/processed/ 下两张干净宽表）
python src/preprocessing/prep_credit.py
python src/preprocessing/prep_aml.py

# 3. 建模（产出 models/ 下模型 + outputs/ 下指标和 SHAP 图）
python src/models/train_credit.py
python src/models/train_aml.py

# 4. 启动交互式看板（浏览器打开 http://localhost:8501）
streamlit run dashboard/app.py
```

## 当前进度
- [x] Day 0：环境搭建与项目骨架（venv / MySQL 8.0 / GitHub / VSCode）
- [x] W1：数据采集（信用 31,415 行 + AML 748,869 行）+ EDA + 预处理
- [x] W2 部分：预测建模（信用 AUC 0.9405 / AML PR-AUC 0.5334）+ SHAP 可解释
- [x] Streamlit 双标签交互看板（信用实时评分 + AML 可调阈值监控）
- [ ] 数仓落库（MySQL 星型模型 + OLAP 查询）
- [ ] AI 智能模块（RAG 洗钱手法问答 / 中文风控助手）
- [ ] 作品精修（技术博客 / README 完善）

## 数据集与关键结论
| 数据集 | 规模 | 标签 | 关键发现 |
|---|---|---|---|
| Uris001/credit-risk-eda | 31,415 × 16 | Default Status（违约率 21.56%） | 最强信号 Loan Grade（G 级 98% 违约）、贷收比 |
| VynFi/vynfi-aml-100k | 748,869 × 59 | is_suspicious（**0.055%**，仅 411 笔） | 极端不平衡 → 下采样 1:10 + PR-AUC 评估；带 3 个时间戳（时间维度） |

> 注：原 `VynFi/aml-100k` 已更名为 `vynfi-aml-100k`，采集脚本已更新。

## 核心亮点（作品差异化）
- 信用评分 XGBoost + **SHAP 可解释性**（面试官最爱问"为什么这么判"）
- 反洗钱 Isolation Forest / 分类（±GNN 图神经网络）
- 统一 BI 看板（双 Tab）+ Streamlit 交互应用
- AI 助手：中文信用风控 LoRA 微调 + 洗钱手法 RAG 问答
