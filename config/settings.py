"""
项目配置文件
"""
import os
from pathlib import Path

# 项目根目录
PROJECT_ROOT = Path(__file__).parent.parent

# 数据路径
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
RESULTS_DIR = DATA_DIR / "results"

# 模型参数
LDA_NUM_TOPICS = 5  # LDA主题数量
LDA_PASSES = 10     # LDA训练轮数
LDA_ALPHA = 0.1     # LDA alpha参数
LDA_BETA = 0.1      # LDA beta参数

# TF-IDF参数
TFIDF_MAX_FEATURES = 1000
TFIDF_MIN_DF = 2
TFIDF_MAX_DF = 0.95

# 文本预处理参数
MIN_MESSAGE_LENGTH = 3  # 最小消息长度
MAX_MESSAGE_LENGTH = 500  # 最大消息长度

# 可视化参数
FIGURE_SIZE = (12, 8)
DPI = 300

# 停用词文件路径
STOPWORDS_FILE = PROJECT_ROOT / "data" / "stopwords.txt"

# 确保目录存在
for directory in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, RESULTS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)
