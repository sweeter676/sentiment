"""
全局配置文件 —— 统一管理所有路径、参数和常量
"""

import os

# ============================================================
# 项目根目录
# ============================================================
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# ============================================================
# 数据路径
# ============================================================
DATA_RAW_PATH = os.path.join(PROJECT_ROOT, "data", "raw")
DATA_PROCESSED_PATH = os.path.join(PROJECT_ROOT, "data", "processed")
DATA_LABELED_PATH = os.path.join(PROJECT_ROOT, "data", "labeled")
DATA_DICT_PATH = os.path.join(PROJECT_ROOT, "data", "dictionary")

# 词典文件
STOPWORDS_FILE = os.path.join(DATA_DICT_PATH, "stopwords.txt")
NTUSD_POSITIVE_FILE = os.path.join(DATA_DICT_PATH, "ntusd-positive.txt")
NTUSD_NEGATIVE_FILE = os.path.join(DATA_DICT_PATH, "ntusd-negative.txt")
CUSTOM_DICT_FILE = os.path.join(DATA_DICT_PATH, "custom_dict.txt")

# 训练 / 测试数据
TRAIN_FILE = os.path.join(DATA_LABELED_PATH, "train.txt")
TEST_FILE = os.path.join(DATA_LABELED_PATH, "test.txt")

# ============================================================
# 模型路径
# ============================================================
MODEL_SAVED_PATH = os.path.join(PROJECT_ROOT, "models", "saved")

# ============================================================
# 可视化
# ============================================================
FONTS_PATH = os.path.join(PROJECT_ROOT, "visualization", "fonts")
FONT_FILE = os.path.join(FONTS_PATH, "simhei.ttf")  # 中文字体

# ============================================================
# 训练参数
# ============================================================
TEST_SIZE = 0.2                # 测试集比例
RANDOM_SEED = 42               # 随机种子
ADABOOST_ITERS = 50            # AdaBoost 迭代次数
FEATURE_TOP_K = 0.2            # 取前 K% 高频词作为特征词汇

# ============================================================
# 分类标签
# ============================================================
CLASSES = {
    1: "正面",
    2: "负面",
    3: "中性",
}

# ============================================================
# 日志
# ============================================================
LOG_DIR = os.path.join(PROJECT_ROOT, "logs")
LOG_LEVEL = "INFO"
