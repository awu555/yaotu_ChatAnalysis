# 聊天数据分析项目

## 项目简介

本项目旨在通过对日本旅游地陪服务平台上的游客与地陪的聊天记录进行数据分析，探索下单前的对话特征，并为平台的付费聊天定价提供数据支撑。

## 分析目标

- **量化聊天特征**：统计游客与地陪在下单前的平均消息数、对话时长、关键词频率
- **识别对话主题**：使用TF-IDF提取关键词，结合LDA主题建模，区分行程规划类、价格交易类、闲聊类等主题
- **理解聊天模式与转化关系**：比较不同主题分布下的下单概率，寻找高频对话特征与转化行为的关系
- **支持商业决策**：为平台设计合理的付费聊天定价模型提供数据依据

## 项目结构

```
yaotu_ChatAnalysis/
├── requirements.txt          # 项目依赖
├── README.md                 # 项目说明
├── config/                   # 配置文件
│   └── settings.py
├── data/                     # 数据目录
│   ├── raw/                  # 原始数据
│   ├── processed/            # 处理后数据
│   └── results/              # 分析结果
├── src/                      # 源代码
│   ├── data_preprocessing/   # 数据预处理
│   ├── feature_extraction/  # 特征提取
│   ├── topic_modeling/      # 主题建模
│   ├── conversion_analysis/ # 转化分析
│   ├── visualization/       # 可视化
│   └── main.py              # 主程序
├── notebooks/               # Jupyter笔记本
│   └── example_analysis.ipynb  # 示例分析
└── tests/                   # 测试文件
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 运行完整分析

```bash
# 使用示例数据运行完整分析
python src/main.py --mode full --output results

# 使用自定义数据文件
python src/main.py --data your_data.csv --mode full --output results
```

### 3. 运行快速分析

```bash
# 快速分析（仅核心功能）
python src/main.py --mode quick --output results
```

### 4. 使用Jupyter笔记本

```bash
# 启动Jupyter
jupyter notebook notebooks/example_analysis.ipynb
```

## 功能模块

### 数据预处理模块 (`data_preprocessing/`)
- **DataLoader**: 数据加载器，支持CSV、JSON、Excel格式
- **TextCleaner**: 文本清洗器，支持中文分词、停用词过滤、数据脱敏
- **DataValidator**: 数据验证器，检查数据质量和结构

### 特征提取模块 (`feature_extraction/`)
- **TFIDFExtractor**: TF-IDF特征提取器，提取关键词和权重
- **ConversationFeatureExtractor**: 对话特征提取器，提取时间、交互等特征
- **KeywordAnalyzer**: 关键词分析器，分析转化相关关键词

### 主题建模模块 (`topic_modeling/`)
- **LDAModel**: LDA主题建模器，发现对话主题
- **TopicAnalyzer**: 主题分析器，分析主题分布和演化
- **TopicVisualizer**: 主题可视化器，生成pyLDAvis等可视化

### 转化分析模块 (`conversion_analysis/`)
- **ConversionAnalyzer**: 转化分析器，分析转化模式和特征
- **ConversionPredictor**: 转化预测器，建立预测模型
- **PricingModel**: 定价模型，生成动态定价建议

### 可视化模块 (`visualization/`)
- **ChartGenerator**: 图表生成器，创建各种分析图表
- **DashboardCreator**: 仪表板创建器，生成交互式仪表板
- **ReportGenerator**: 报告生成器，生成分析报告

## 分析流程

1. **数据预处理**：对游客与地陪的聊天文本进行清洗、分词和脱敏
2. **文本特征提取**：通过TF-IDF提取高权重关键词，分析下单相关高频问题
3. **主题建模**：利用LDA模型发现主要对话主题，并探索主题分布与订单转化的关系
4. **转化分析**：结合订单数据，建立聊天特征与下单概率的统计模型
5. **定价分析**：基于对话特征和价值评估，生成动态定价建议
6. **可视化**：使用pyLDAvis、关键词云和分布图，直观展示主题与对话模式

## 输出结果

### 分析报告
- `analysis_report.md`: 综合分析报告
- `analysis_report.json`: 结构化分析数据

### 可视化文件
- `charts/`: 各种分析图表（PNG格式）
- `dashboards/`: 交互式仪表板（HTML格式）
  - `conversion_dashboard.html`: 转化分析仪表板
  - `topic_dashboard.html`: 主题分析仪表板
  - `pricing_dashboard.html`: 定价分析仪表板
  - `comprehensive_dashboard.html`: 综合分析仪表板

### 数据文件
- `analysis_results.json`: 完整分析结果
- `chat_analysis.log`: 分析日志

## 配置说明

### 模型参数配置 (`config/settings.py`)
```python
# LDA主题建模参数
LDA_NUM_TOPICS = 5      # 主题数量
LDA_PASSES = 10         # 训练轮数
LDA_ALPHA = 0.1         # alpha参数
LDA_BETA = 0.1          # beta参数

# TF-IDF参数
TFIDF_MAX_FEATURES = 1000
TFIDF_MIN_DF = 2
TFIDF_MAX_DF = 0.95

# 文本预处理参数
MIN_MESSAGE_LENGTH = 5   # 最小消息长度
MAX_MESSAGE_LENGTH = 500 # 最大消息长度
```

## 数据格式要求

### 输入数据格式
数据文件应包含以下列：
- `conversation_id`: 对话ID
- `user_id`: 用户ID
- `guide_id`: 导游ID
- `message_content`: 消息内容
- `message_type`: 消息类型（user/guide）
- `timestamp`: 时间戳
- `is_converted`: 是否转化（True/False）

### 支持的文件格式
- CSV文件 (`.csv`)
- JSON文件 (`.json`)
- Excel文件 (`.xlsx`)

## 使用示例

### 1. 基本使用
```python
from src.main import ChatAnalysisPipeline

# 创建分析流水线
pipeline = ChatAnalysisPipeline()

# 运行完整分析
results = pipeline.run_complete_analysis('data.csv', 'output')
```

### 2. 快速分析
```python
# 运行快速分析
results = pipeline.run_quick_analysis('data.csv')
```

### 3. 自定义分析
```python
# 加载数据
raw_data = pipeline.data_loader.load_chat_data('data.csv')

# 预处理
processed_data = pipeline.text_cleaner.process_dataframe(raw_data)

# 特征提取
processed_data = pipeline.conversation_extractor.extract_conversation_features(processed_data)

# 主题建模
documents = processed_data['words'].tolist()
lda_model = pipeline.lda_model.train(documents)
topics = pipeline.lda_model.get_topics()
```

## 主要发现

### 1. 转化特征分析
- 高转化对话通常具有特定的消息模式
- 对话时长和消息数量与转化率相关
- 特定关键词的出现频率影响转化概率

### 2. 主题分布
- 行程规划类对话转化率较高
- 价格谈判类对话需要更多轮次
- 闲聊类对话转化率相对较低

### 3. 定价建议
- 基于价值的定价策略更有效
- 动态定价可以优化收入
- 不同主题的对话应采用差异化定价

## 技术栈

- **Python 3.8+**
- **pandas**: 数据处理
- **numpy**: 数值计算
- **scikit-learn**: 机器学习
- **gensim**: 主题建模
- **jieba**: 中文分词
- **pyLDAvis**: 主题可视化
- **matplotlib/seaborn**: 图表绘制
- **plotly**: 交互式可视化
- **streamlit**: Web应用

## 贡献指南

1. Fork 项目
2. 创建功能分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 打开 Pull Request

## 许可证

本项目采用 MIT 许可证 - 查看 [LICENSE](LICENSE) 文件了解详情

## 联系方式

如有问题或建议，请通过以下方式联系：
- 项目Issues: [GitHub Issues](https://github.com/your-repo/yaotu_ChatAnalysis/issues)
- 邮箱: your-email@example.com

## 更新日志

### v1.0.0 (2024-01-01)
- 初始版本发布
- 实现完整的聊天数据分析流程
- 支持多种数据格式和可视化
- 提供交互式仪表板和报告生成
