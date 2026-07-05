# SentimentAnalysis

基于机器学习的微博/中文文本情感分析系统，支持二分类（正面/负面）和多分类（正面/负面/中性），集成 SVM、朴素贝叶斯、AdaBoost 等多种算法，包含完整的数据采集、预处理、训练、评估和可视化流程。

## 项目简介

本项目是一个完整的中文文本情感分析管线，参考 [weiboanalysis](https://github.com/Zephery/weiboanalysis) 项目设计，涵盖以下核心流程：

```
数据采集 → 文本预处理 → 特征工程 → 模型训练 → 模型评估 → 结果可视化
```

### 文本分类基本流程

1. **二分类**（正面/负面）：先使用 SVM 做初步分类，再用朴素贝叶斯 + AdaBoost 提升准确率
2. **多分类**（正面/负面/中性）：使用多项式朴素贝叶斯 + AdaBoost（SAMME / SAMME.R）进行分类

---

## 目录树设计

```
SentimentAnalysis/
│
├── README.md                    # 项目说明文档
├── requirements.txt             # Python 依赖包列表
├── config.py                    # 全局配置（路径、参数、分类标签等）
├── main.py                      # 主入口脚本，串联完整流程
│
├── data/                        # 数据模块 —— 原始数据、预处理结果、标注语料
│   ├── raw/                     #   原始微博文本数据（JSON / CSV）
│   ├── processed/               #   预处理后的分词结果（每行一条已分词文本）
│   ├── labeled/                 #   人工或半自动标注的训练语料
│   │   ├── train.txt            #     训练集
│   │   └── test.txt             #     测试集
│   └── dictionary/              #   外部情感词典
│       ├── ntusd-positive.txt   #     NTUSD 正面情感词
│       ├── ntusd-negative.txt   #     NTUSD 负面情感词
│       ├── stopwords.txt        #     停用词表
│       └── custom_dict.txt      #     自定义分词词典
│
├── crawler/                     # 数据采集模块 —— 爬取微博或其他中文文本数据
│   ├── __init__.py
│   ├── weibo_spider.py          #   微博 API / 爬虫数据采集
│   ├── weibo_parser.py          #   微博 JSON 解析与文本提取
│   └── db_exporter.py           #   从数据库导出数据（可选）
│
├── preprocess/                  # 文本预处理模块 —— 清洗、分词、去停用词
│   ├── __init__.py
│   ├── cleaner.py               #   文本清洗（去除 URL、@提及、表情符、HTML 标签等）
│   ├── segmenter.py             #   jieba 分词封装（加载自定义词典 + 停用词过滤）
│   ├── normalizer.py            #   文本规范化（繁简转换、全半角转换、去除非中文字符）
│   └── pipeline.py              #   预处理流水线（串联以上步骤，批处理文件）
│
├── features/                    # 特征工程模块 —— 文本向量化与特征提取
│   ├── __init__.py
│   ├── vocabulary.py            #   词表构建（词频统计 → 取 Top-K 构建特征词汇表）
│   ├── vectorizer.py            #   文本转向量（词袋模型 / TF-IDF / 词向量）
│   ├── tfidf.py                 #   TF-IDF 特征计算
│   └── word2vec.py              #   Word2Vec 词向量特征（可选，用于深度模型）
│
├── models/                      # 模型模块 —— 分类器定义、训练、保存、加载
│   ├── __init__.py
│   ├── base.py                  #   分类器基类（统一 fit / predict / save / load 接口）
│   ├── naive_bayes.py           #   朴素贝叶斯分类器（多项式 & 伯努利，支持从零实现 + sklearn）
│   ├── svm.py                   #   SVM 分类器（SMO 算法实现 + sklearn SVC 封装）
│   ├── adaboost.py              #   AdaBoost 集成分类器（基于朴素贝叶斯的弱分类器）
│   ├── multi_adaboost.py        #   多分类 AdaBoost（SAMME / SAMME.R 算法）
│   ├── ensemble.py              #   投票集成（VotingClassifier：组合多种模型投票）
│   ├── trainer.py               #   训练流程（交叉验证、超参数选择、模型持久化）
│   └── saved/                   #   训练好的模型文件（.pkl / .npy / .model）
│
├── evaluation/                  # 模型评估模块 —— 指标计算、对比分析
│   ├── __init__.py
│   ├── metrics.py               #   评估指标（准确率、精确率、召回率、F1、混淆矩阵）
│   ├── roc_curve.py             #   ROC 曲线绘制与 AUC 计算
│   ├── compare.py               #   多模型对比（准确率/训练时间/推断时间对比表）
│   └── report.py                #   生成评估报告（Markdown / HTML 格式）
│
├── visualization/               # 可视化模块 —— 图表、词云、结果展示
│   ├── __init__.py
│   ├── wordcloud.py             #   词云生成（正面/负面/中性分别生成，支持自定义字体）
│   ├── accuracy_curve.py        #   准确率曲线（迭代次数 vs 准确率 / 误差率）
│   ├── confusion_matrix.py      #   混淆矩阵热力图
│   ├── feature_importance.py    #   特征重要性 / 权重分布可视化
│   └── fonts/                   #   中文字体文件（如 simhei.ttf）
│
├── utils/                       # 工具模块 —— 通用辅助函数
│   ├── __init__.py
│   ├── file_io.py               #   文件读写工具（批量读取、编码检测、路径处理）
│   ├── logger.py                #   日志工具（统一日志格式、多级输出）
│   ├── timer.py                 #   计时装饰器（函数耗时统计）
│   └── text_utils.py            #   文本工具（正则提取、中英文检测、emoji 处理）
│
├── notebooks/                   # Jupyter Notebook 实验记录
│   ├── 01_data_exploration.ipynb   # 数据探索分析
│   ├── 02_preprocessing_test.ipynb # 预处理效果测试
│   ├── 03_model_training.ipynb     # 模型训练与调参实验
│   └── 04_result_analysis.ipynb    # 结果分析与可视化
│
├── tests/                       # 单元测试
│   ├── __init__.py
│   ├── test_preprocess.py       #   测试预处理模块
│   ├── test_features.py         #   测试特征工程模块
│   ├── test_models.py           #   测试模型模块
│   └── test_evaluation.py       #   测试评估模块
│
└── scripts/                     # 独立运行脚本
    ├── run_train.sh             #   一键训练脚本（Linux/macOS）
    ├── run_train.bat            #   一键训练脚本（Windows）
    ├── run_predict.sh           #   批量预测脚本
    └── docker_entrypoint.sh     #   Docker 容器入口脚本
```

---

## 各文件夹功能详解

### 1. `data/` —— 数据模块

存放项目的所有数据文件，按处理阶段分为三个子目录：

| 子目录 | 功能说明 |
|--------|----------|
| `raw/` | 存放从微博或其他数据源采集的原始文本数据（JSON / CSV 格式），**只读不写**，保留数据原始面貌 |
| `processed/` | 存放经过预处理（清洗 + 分词）后的中间结果，每条文本以空格分隔的词语序列存储 |
| `labeled/` | 存放标注好情感标签的训练集和测试集，格式为 `标签\t文本内容`，标签：`1`=正面、`2`=负面、`3`=中性 |
| `dictionary/` | 外部情感词典资源：NTUSD 正负面词表、停用词表、自定义分词词典（用于 jieba 加载用户词典） |

### 2. `crawler/` —— 数据采集模块

负责从微博或其他中文文本平台获取原始数据：

| 文件 | 功能说明 |
|------|----------|
| `weibo_spider.py` | 调用微博 API 或模拟请求采集指定用户/话题的微博文本，支持按时间范围、关键词过滤 |
| `weibo_parser.py` | 解析微博返回的 JSON 数据，提取正文、转发内容、点赞/评论/转发数等结构化字段 |
| `db_exporter.py` | 从 MySQL / MongoDB 等数据库中导出已存储的微博数据，用于二次分析 |

### 3. `preprocess/` —— 文本预处理模块

中文文本分析的预处理流水线，将原始微博文本转化为干净的分词序列：

| 文件 | 功能说明 |
|------|----------|
| `cleaner.py` | 正则清洗：去除 URL 链接、`@用户名` 提及、`#话题#` 标记、HTML 标签、邮箱地址、多余空白 |
| `segmenter.py` | jieba 分词封装：加载自定义词典和停用词表，支持精确模式/全模式/搜索引擎模式，返回过滤后的词列表 |
| `normalizer.py` | 文本规范化：繁体→简体转换、全角→半角转换、去除纯英文/数字/标点行、Unicode 标准化 |
| `pipeline.py` | 将 cleaner → normalizer → segmenter 串联为批处理流水线，支持单文件和大批量数据处理 |

### 4. `features/` —— 特征工程模块

将分词后的文本转换为机器学习模型可用的数值特征向量：

| 文件 | 功能说明 |
|------|----------|
| `vocabulary.py` | 词汇表构建：统计训练集词频，取前 K%（默认 20%）高频词构建特征词汇表，去除停用词后输出词表文件 |
| `vectorizer.py` | 文本转向量核心：将每条分词文本与词汇表匹配，输出词频向量（词袋模型），支持二值化和计数两种模式 |
| `tfidf.py` | TF-IDF 特征计算：基于词频-逆文档频率的加权向量化，提升区分度，封装 sklearn 的 `TfidfVectorizer` |
| `word2vec.py` | Word2Vec 词向量：使用 gensim 训练词向量，通过平均池化将文本表示为固定维度向量（可选，适用于深度模型） |

### 5. `models/` —— 模型模块

定义、训练、保存和加载分类模型：

| 文件 | 功能说明 |
|------|----------|
| `base.py` | 分类器基类：定义 `fit(X, y)` / `predict(X)` / `save(path)` / `load(path)` 统一接口 |
| `naive_bayes.py` | 朴素贝叶斯分类器：包含从零实现的多项式朴素贝叶斯（拉普拉斯平滑），以及 sklearn `MultinomialNB` 封装 |
| `svm.py` | SVM 支持向量机：从零实现 SMO 算法（线性核/二次核），并封装 sklearn `SVC`，用于二分类初筛 |
| `adaboost.py` | 二分类 AdaBoost：以朴素贝叶斯为弱分类器，通过迭代调整样本权重和特征权重（DS 向量），集成多个弱分类器形成强分类器 |
| `multi_adaboost.py` | 多分类 AdaBoost：实现 SAMME 和 SAMME.R 两种多类扩展算法，以决策树或朴素贝叶斯为基分类器 |
| `ensemble.py` | 投票集成：使用 sklearn `VotingClassifier` 组合多种模型（LR + RF + NB），支持硬投票和软投票 |
| `trainer.py` | 训练管理器：统一的训练流程（训练/验证集划分 → 交叉验证 → 最优模型保存 → 训练日志记录） |
| `saved/` | 训练产出的模型文件（`.pkl` / `.npy` / `.model`），供预测时直接加载 |

### 6. `evaluation/` —— 模型评估模块

评估分类模型的性能，生成对比报告：

| 文件 | 功能说明 |
|------|----------|
| `metrics.py` | 计算准确率（Accuracy）、精确率（Precision）、召回率（Recall）、F1 值、混淆矩阵，支持宏平均/微平均 |
| `roc_curve.py` | 绘制 ROC 曲线，计算 AUC 值，支持多分类的 One-vs-Rest ROC |
| `compare.py` | 多模型横向对比：生成准确率、训练时间、推理时间的对比表和柱状图 |
| `report.py` | 生成完整的评估报告（Markdown 格式），汇总所有指标、图表和对比结果 |

### 7. `visualization/` —— 可视化模块

生成图表和可视化结果：

| 文件 | 功能说明 |
|------|----------|
| `wordcloud.py` | 词云生成器：基于词频生成词云图，支持按正面/负面/中性分别生成不同颜色的词云，使用 `wordcloud` 库 + 中文字体 |
| `accuracy_curve.py` | 绘制准确率随迭代次数变化的曲线、AdaBoost 误差率下降曲线 |
| `confusion_matrix.py` | 绘制混淆矩阵热力图，使用 matplotlib / seaborn |
| `feature_importance.py` | 特征重要性可视化：展示 AdaBoost 中权重最高的 Top-N 词汇 |
| `fonts/` | 存放中文字体文件（如 `simhei.ttf`），确保图表中文正常显示 |

### 8. `utils/` —— 工具模块

项目通用的辅助工具函数：

| 文件 | 功能说明 |
|------|----------|
| `file_io.py` | 文件读写封装：批量读取目录文件、自动检测编码（UTF-8 / GBK）、安全写入 |
| `logger.py` | 统一日志工具：支持 DEBUG / INFO / WARNING / ERROR 四级，同时输出到控制台和日志文件 |
| `timer.py` | 计时装饰器：`@timer` 自动打印函数执行耗时 |
| `text_utils.py` | 文本处理小工具：中英文检测、emoji 过滤、正则模式集合 |

### 9. `notebooks/` —— 实验 Notebook

Jupyter Notebook 文件，用于交互式数据探索和实验记录：

| 文件 | 功能说明 |
|------|----------|
| `01_data_exploration.ipynb` | 数据探索：样本分布统计、文本长度分布、标签分布、高频词分析 |
| `02_preprocessing_test.ipynb` | 预处理效果验证：对比清洗前后、分词质量检查 |
| `03_model_training.ipynb` | 模型训练实验：调参记录、交叉验证结果 |
| `04_result_analysis.ipynb` | 结果分析：误分类样本分析、特征重要性解读 |

### 10. `tests/` —— 单元测试

每个核心模块的单元测试，使用 `pytest` 框架：

| 文件 | 功能说明 |
|------|----------|
| `test_preprocess.py` | 测试清洗、分词、规范化的正确性 |
| `test_features.py` | 测试词表构建、向量化的维度一致性 |
| `test_models.py` | 测试模型训练、预测、保存/加载的端到端流程 |
| `test_evaluation.py` | 测试指标计算的正确性（与 sklearn 对照验证） |

---

## 技术栈

| 分类 | 技术 |
|------|------|
| 语言 | Python 3.8+ |
| 分词 | jieba |
| 数据处理 | numpy, pandas |
| 机器学习 | scikit-learn（sklearn） |
| 可视化 | matplotlib, seaborn, wordcloud |
| 科学计算 | scipy |
| 数据库 | pymysql（MySQL 连接，可选） |
| 开发工具 | Jupyter Notebook, pytest |

## 快速开始

### 环境安装

```bash
# 创建虚拟环境（推荐）
python -m venv venv
source venv/bin/activate  # Linux/macOS
venv\Scripts\activate     # Windows

# 安装依赖
pip install -r requirements.txt
```

### 运行完整流程

```bash
# 方式一：一键运行
python main.py

# 方式二：分步执行
python main.py --step preprocess   # 仅预处理
python main.py --step train        # 仅训练
python main.py --step evaluate     # 仅评估
python main.py --step visualize    # 仅可视化

# 方式三：使用 shell 脚本
bash scripts/run_train.sh
```

### 配置文件说明

编辑 `config.py` 设置全局参数：

```python
# 数据路径
DATA_RAW_PATH = "data/raw/"
DATA_PROCESSED_PATH = "data/processed/"

# 训练参数
TEST_SIZE = 0.2          # 测试集比例
ADABOOST_ITERS = 50      # AdaBoost 迭代次数
FEATURE_TOP_K = 0.2      # 取前 20% 高频词作为特征

# 分类类别
CLASSES = {
    1: "正面",
    2: "负面",
    3: "中性"
}
```

## 核心算法流程图

```
                        ┌──────────────┐
                        │  微博原始文本  │
                        └──────┬───────┘
                               │
                        ┌──────▼───────┐
                        │  文本清洗     │ (URL/@/#/表情符/HTML 去除)
                        └──────┬───────┘
                               │
                        ┌──────▼───────┐
                        │  jieba 分词   │ (加载自定义词典 + 停用词)
                        └──────┬───────┘
                               │
                        ┌──────▼───────┐
                        │  词汇表构建   │ (Top-K 高频词)
                        └──────┬───────┘
                               │
                        ┌──────▼───────┐
                        │  文本向量化   │ (词袋模型 / TF-IDF)
                        └──────┬───────┘
                               │
                   ┌───────────┼───────────┐
                   │                       │
            ┌──────▼───────┐       ┌──────▼───────┐
            │  SVM 初步分类  │       │ 朴素贝叶斯   │
            │  (二分类)     │       │ (三分类)     │
            └──────┬───────┘       └──────┬───────┘
                   │                       │
                   │               ┌──────▼───────┐
                   │               │  AdaBoost    │
                   │               │  集成增强     │
                   │               │  (SAMME/R)   │
                   │               └──────┬───────┘
                   │                       │
            ┌──────▼───────────────────────▼───────┐
            │           模型评估 & 对比              │
            │   (准确率/精确率/召回率/F1/ROC/AUC)    │
            └──────────────────┬───────────────────┘
                               │
                        ┌──────▼───────┐
                        │   结果可视化   │
                        │  (词云/曲线/矩阵) │
                        └──────────────┘
```

## 参考项目

- [weiboanalysis](https://github.com/Zephery/weiboanalysis) —— 微博情感分析毕业设计项目（Apache-2.0 License）
- 论文文档：《基于 AdaBoost 算法的情感分析研究》

## License

本项目采用 Apache License 2.0 开源许可证。
