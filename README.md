# NCAA 篮球疯狂三月预测

Kaggle 竞赛 [March Machine Learning Mania 2026](https://www.kaggle.com/competitions/march-machine-learning-mania-2026) 解决方案。

预测 NCAA 男篮/女篮锦标赛中任意两支球队的胜负概率。

## 项目结构

```
├── README.md                        # 本文件
├── 项目完成流程.md                   # 实验报告（特征工程、模型训练、结果分析）
│
├── data/                            # 原始数据
│   ├── M*.csv                       #   男子数据（球队、赛季、比赛结果、排名等）
│   ├── W*.csv                       #   女子数据
│   ├── Cities.csv / Conferences.csv #   辅助数据
│   ├── SampleSubmission*.csv        #   提交模板
│   └── *.txt                        #   数据字段说明文档
│
├── output/                          # 生成结果
│   ├── Final_Submission_Stage1.csv  #   最终提交（Stage1 验证，519k 行）
│   ├── Final_Submission_Stage2.csv  #   最终提交（Stage2 预测，132k 行）
│   ├── Submission_M_*.csv           #   男子单独预测
│   ├── Submission_W_*.csv           #   女子单独预测
│   ├── Mtrain_dataset.csv           #   男子训练数据集（2898×61）
│   └── Wtrain_dataset.csv           #   女子训练数据集（3434×56）
│
└── code/                            # 代码
    ├── run_men.py                   #   男子预测脚本（可直接运行）
    ├── run_women.py                 #   女子预测脚本（可直接运行）
    ├── save_datasets.py             #   保存训练数据集脚本
    ├── gen_notebooks.py             #   notebook 生成脚本
    ├── 男子比赛_完整预测.ipynb        #   男子完整流程 notebook
    ├── 女子比赛_完整预测.ipynb        #   女子完整流程 notebook
    └── experiments/                 #   实验过程（历史 notebook）
        ├── 4.2——读取数据.ipynb
        ├── 4.3——思路整理.ipynb
        ├── 男子比赛4.4——...ipynb
        ├── 男子比赛4.10——...ipynb
        └── 女子比赛4.4——...ipynb
```

## 快速运行

```bash
# 激活环境
conda activate pytorch

# 男子预测
python "code\run_men.py"

# 女子预测（含最终合并）
python "code\run_women.py"
```

## 模型结果

| 组别 | 模型 | 5折 AUC | 特征维度 | 训练样本 |
|------|------|---------|----------|----------|
| 男子 | LightGBM | 0.7769 ± 0.0144 | 60 | 2,898 |
| 女子 | LightGBM | 0.8714 ± 0.0095 | 55 | 3,434 |

详细实验过程见 [项目完成流程.md](项目完成流程.md)。
