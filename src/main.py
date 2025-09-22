"""
聊天数据分析主程序
"""
import pandas as pd
import numpy as np
import logging
from pathlib import Path
from typing import Dict, List, Optional
import warnings
warnings.filterwarnings('ignore')

# 导入项目模块
from config.settings import *
from data_preprocessing import DataLoader, TextCleaner, DataValidator
from feature_extraction import TFIDFExtractor, ConversationFeatureExtractor, KeywordAnalyzer
from topic_modeling import LDAModel, TopicAnalyzer, TopicVisualizer
from conversion_analysis import ConversionAnalyzer, ConversionPredictor, PricingModel
from visualization import ChartGenerator, DashboardCreator, ReportGenerator

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('chat_analysis.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

class ChatAnalysisPipeline:
    """聊天数据分析流水线"""
    
    def __init__(self, data_path: str = None):
        """
        初始化分析流水线
        
        Args:
            data_path: 数据文件路径
        """
        self.data_path = data_path
        self.raw_data = None
        self.processed_data = None
        self.analysis_results = {}
        
        # 初始化组件
        self.data_loader = DataLoader(RAW_DATA_DIR)
        self.text_cleaner = TextCleaner()
        self.data_validator = DataValidator()
        
        self.tfidf_extractor = TFIDFExtractor()
        self.conversation_extractor = ConversationFeatureExtractor()
        self.keyword_analyzer = KeywordAnalyzer()
        
        self.lda_model = LDAModel()
        self.topic_analyzer = TopicAnalyzer()
        self.topic_visualizer = TopicVisualizer()
        
        self.conversion_analyzer = ConversionAnalyzer()
        self.conversion_predictor = ConversionPredictor()
        self.pricing_model = PricingModel()
        
        self.chart_generator = ChartGenerator()
        self.dashboard_creator = DashboardCreator()
        self.report_generator = ReportGenerator()
        
    def run_complete_analysis(self, 
                             data_file: str = None,
                             output_dir: str = None) -> Dict:
        """
        运行完整分析流程
        
        Args:
            data_file: 数据文件路径
            output_dir: 输出目录
            
        Returns:
            分析结果字典
        """
        logger.info("开始完整分析流程")
        
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
        else:
            output_dir = RESULTS_DIR
            
        try:
            # 1. 数据加载和预处理
            logger.info("步骤1: 数据加载和预处理")
            self._load_and_preprocess_data(data_file)
            
            # 2. 特征提取
            logger.info("步骤2: 特征提取")
            self._extract_features()
            
            # 3. 主题建模
            logger.info("步骤3: 主题建模")
            self._perform_topic_modeling()
            
            # 4. 转化分析
            logger.info("步骤4: 转化分析")
            self._analyze_conversion()
            
            # 5. 定价分析
            logger.info("步骤5: 定价分析")
            self._analyze_pricing()
            
            # 6. 生成报告和可视化
            logger.info("步骤6: 生成报告和可视化")
            self._generate_reports_and_visualizations(output_dir)
            
            logger.info("完整分析流程完成")
            
        except Exception as e:
            logger.error(f"分析流程失败: {e}")
            raise
            
        return self.analysis_results
        
    def _load_and_preprocess_data(self, data_file: str = None):
        """加载和预处理数据"""
        # 加载数据
        if data_file:
            self.raw_data = self.data_loader.load_chat_data(data_file)
        else:
            # 使用示例数据
            self.raw_data = self.data_loader.load_sample_data()
            logger.info("使用示例数据进行演示")
            
        # 验证数据结构
        if not self.data_validator.validate_chat_data_structure(self.raw_data):
            raise ValueError("数据结构验证失败")
            
        # 数据质量检查
        quality_results = self.data_validator.validate_data_quality(self.raw_data)
        logger.info(f"数据质量分数: {quality_results['quality_score']:.1f}")
        
        # 文本清洗和分词
        self.processed_data = self.text_cleaner.process_dataframe(
            self.raw_data,
            min_length=MIN_MESSAGE_LENGTH,
            max_length=MAX_MESSAGE_LENGTH
        )
        
        # 数据脱敏
        self.processed_data = self.text_cleaner.anonymize_data(self.processed_data)
        
        logger.info(f"数据预处理完成，共 {len(self.processed_data)} 条记录")
        
    def _extract_features(self):
        """提取特征"""
        # 提取对话特征
        self.processed_data = self.conversation_extractor.extract_conversation_features(
            self.processed_data
        )
        
        # 提取时间特征
        self.processed_data = self.conversation_extractor.extract_temporal_features(
            self.processed_data
        )
        
        # 提取交互特征
        self.processed_data = self.conversation_extractor.extract_interaction_features(
            self.processed_data
        )
        
        # 修复转化列名称（由于多次合并导致的列名冲突）
        if 'is_converted_x' in self.processed_data.columns:
            self.processed_data['is_converted'] = self.processed_data['is_converted_x']
        elif 'is_converted_y' in self.processed_data.columns:
            self.processed_data['is_converted'] = self.processed_data['is_converted_y']
        
        # TF-IDF特征提取
        documents = self.processed_data['words'].tolist()
        tfidf_matrix = self.tfidf_extractor.fit_transform(documents)
        
        # 关键词分析
        keyword_results = self.keyword_analyzer.analyze_keyword_frequency(
            self.processed_data
        )
        
        # 转化关键词分析
        if 'is_converted' in self.processed_data.columns:
            conversion_keywords = self.keyword_analyzer.analyze_conversion_keywords(
                self.processed_data
            )
            keyword_results['conversion_keywords'] = conversion_keywords
            
        self.analysis_results['feature_extraction'] = {
            'tfidf_matrix': tfidf_matrix,
            'keyword_analysis': keyword_results,
            'feature_names': self.tfidf_extractor.get_feature_names()
        }
        
        logger.info("特征提取完成")
        
    def _perform_topic_modeling(self):
        """执行主题建模"""
        # 准备文档
        documents = self.processed_data['words'].tolist()
        
        # 训练LDA模型
        lda_model = self.lda_model.train(documents)
        
        # 获取主题分布
        topic_distributions = self.lda_model.get_document_topics(documents)
        
        # 获取主题关键词
        topics = self.lda_model.get_topics()
        
        # 主题分析
        topic_analysis = self.topic_analyzer.analyze_topic_distribution(
            self.processed_data, topic_distributions
        )
        
        # 主题标签
        topic_labels = self.topic_analyzer.identify_topic_labels(topics)
        
        # 主题演化分析
        topic_evolution = self.topic_analyzer.analyze_topic_evolution(
            self.processed_data, topic_distributions
        )
        
        # 主题与转化关系
        if 'is_converted' in self.processed_data.columns:
            topic_conversion = self.lda_model.analyze_topic_conversion(
                self.processed_data, topic_distributions
            )
            topic_analysis['topic_conversion_analysis'] = topic_conversion
            
        self.analysis_results['topic_analysis'] = {
            'lda_model': lda_model,
            'topic_distributions': topic_distributions,
            'topics': topics,
            'topic_labels': topic_labels,
            'topic_analysis': topic_analysis,
            'topic_evolution': topic_evolution
        }
        
        logger.info("主题建模完成")
        
    def _analyze_conversion(self):
        """分析转化"""
        # 转化模式分析
        conversion_analysis = self.conversion_analyzer.analyze_conversion_patterns(
            self.processed_data
        )
        
        # 主题与转化关系
        if 'topic_analysis' in self.analysis_results:
            topic_distributions = self.analysis_results['topic_analysis']['topic_distributions']
            topic_conversion = self.conversion_analyzer.analyze_topic_conversion_relationship(
                topic_distributions, self.processed_data
            )
            conversion_analysis['topic_conversion_relationship'] = topic_conversion
            
        # 转化预测
        if 'conversation_data' in conversion_analysis:
            conv_df = conversion_analysis['conversation_data']
            
            # 准备特征
            feature_columns = [col for col in conv_df.columns 
                              if col not in ['conversation_id', 'is_converted'] and 
                              conv_df[col].dtype in ['int64', 'float64']]
            
            if feature_columns:
                X, y = self.conversion_predictor.prepare_features(conv_df, feature_columns)
                
                # 训练预测模型
                model_results = self.conversion_predictor.train_models(X, y, feature_columns)
                conversion_analysis['prediction_models'] = model_results
                
        self.analysis_results['conversion_analysis'] = conversion_analysis
        
        logger.info("转化分析完成")
        
    def _analyze_pricing(self):
        """分析定价"""
        # 定价因素分析
        pricing_analysis = self.pricing_model.analyze_pricing_factors(
            self.processed_data
        )
        
        # 训练定价模型
        if 'conversation_features' in pricing_analysis:
            conv_df = pricing_analysis['conversation_features']
            pricing_model_results = self.pricing_model.train_pricing_model(conv_df)
        elif 'conversation_data' in self.analysis_results.get('conversion_analysis', {}):
            # 如果转化分析中有对话数据，使用它
            conv_df = self.analysis_results['conversion_analysis']['conversation_data']
            pricing_model_results = self.pricing_model.train_pricing_model(conv_df)
            pricing_analysis['pricing_model'] = pricing_model_results
            
        # 生成定价建议
        pricing_recommendations = self.pricing_model.generate_pricing_recommendations(
            self.processed_data
        )
        pricing_analysis['pricing_recommendations'] = pricing_recommendations
        
        # 分析定价影响
        conversion_data = {}
        for conv_id, group in self.processed_data.groupby('conversation_id'):
            conversion_data[conv_id] = group['is_converted'].iloc[0] if len(group) > 0 else False
            
        revenue_analysis = self.pricing_model.analyze_pricing_impact(
            pricing_recommendations, conversion_data
        )
        pricing_analysis['revenue_analysis'] = revenue_analysis
        
        self.analysis_results['pricing_analysis'] = pricing_analysis
        
        logger.info("定价分析完成")
        
    def _generate_reports_and_visualizations(self, output_dir: Path):
        """生成报告和可视化"""
        # 创建输出目录
        charts_dir = output_dir / 'charts'
        dashboards_dir = output_dir / 'dashboards'
        reports_dir = output_dir / 'reports'
        
        for dir_path in [charts_dir, dashboards_dir, reports_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
            
        # 生成图表
        logger.info("生成分析图表")
        chart_paths = self.chart_generator.create_conversion_analysis_charts(
            self.analysis_results['conversion_analysis'], str(charts_dir)
        )
        
        if 'topic_analysis' in self.analysis_results:
            topic_chart_paths = self.chart_generator.create_topic_analysis_charts(
                self.analysis_results['topic_analysis'], str(charts_dir)
            )
            chart_paths.update(topic_chart_paths)
            
        # 生成仪表板
        logger.info("生成交互式仪表板")
        conversion_dashboard = self.dashboard_creator.create_conversion_dashboard(
            self.analysis_results['conversion_analysis'],
            str(dashboards_dir / 'conversion_dashboard.html')
        )
        
        if 'topic_analysis' in self.analysis_results:
            topic_dashboard = self.dashboard_creator.create_topic_dashboard(
                self.analysis_results['topic_analysis'],
                str(dashboards_dir / 'topic_dashboard.html')
            )
            
        if 'pricing_analysis' in self.analysis_results:
            pricing_dashboard = self.dashboard_creator.create_pricing_dashboard(
                self.analysis_results['pricing_analysis'],
                str(dashboards_dir / 'pricing_dashboard.html')
            )
            
        # 生成综合仪表板
        comprehensive_dashboard = self.dashboard_creator.create_comprehensive_dashboard(
            self.analysis_results,
            str(dashboards_dir / 'comprehensive_dashboard.html')
        )
        
        # 生成报告
        logger.info("生成分析报告")
        report_path = self.report_generator.generate_comprehensive_report(
            self.analysis_results,
            str(reports_dir / 'analysis_report')
        )
        
        # 生成摘要统计
        summary_stats = self.report_generator.generate_summary_statistics(
            self.analysis_results
        )
        
        # 保存分析结果
        import json
        results_file = output_dir / 'analysis_results.json'
        with open(results_file, 'w', encoding='utf-8') as f:
            # 转换numpy数组为列表以便JSON序列化
            serializable_results = self._make_serializable(self.analysis_results)
            json.dump(serializable_results, f, ensure_ascii=False, indent=2)
            
        logger.info(f"分析结果已保存到: {results_file}")
        logger.info(f"图表已保存到: {charts_dir}")
        logger.info(f"仪表板已保存到: {dashboards_dir}")
        logger.info(f"报告已保存到: {reports_dir}")
        
    def _make_serializable(self, obj):
        """将对象转换为可序列化的格式"""
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {key: self._make_serializable(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [self._make_serializable(item) for item in obj]
        else:
            return obj
            
    def run_quick_analysis(self, data_file: str = None) -> Dict:
        """
        运行快速分析（仅核心功能）
        
        Args:
            data_file: 数据文件路径
            
        Returns:
            分析结果字典
        """
        logger.info("开始快速分析")
        
        try:
            # 数据加载和预处理
            self._load_and_preprocess_data(data_file)
            
            # 基本特征提取
            self.processed_data = self.conversation_extractor.extract_conversation_features(
                self.processed_data
            )
            
            # 转化分析
            conversion_analysis = self.conversion_analyzer.analyze_conversion_patterns(
                self.processed_data
            )
            
            self.analysis_results = {
                'conversion_analysis': conversion_analysis,
                'processed_data': self.processed_data
            }
            
            logger.info("快速分析完成")
            
        except Exception as e:
            logger.error(f"快速分析失败: {e}")
            raise
            
        return self.analysis_results

def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='聊天数据分析系统')
    parser.add_argument('--data', type=str, help='数据文件路径')
    parser.add_argument('--output', type=str, default='results', help='输出目录')
    parser.add_argument('--mode', type=str, choices=['full', 'quick'], 
                       default='full', help='分析模式')
    
    args = parser.parse_args()
    
    # 创建分析流水线
    pipeline = ChatAnalysisPipeline(args.data)
    
    try:
        if args.mode == 'full':
            # 完整分析
            results = pipeline.run_complete_analysis(args.data, args.output)
            print("完整分析完成！")
        else:
            # 快速分析
            results = pipeline.run_quick_analysis(args.data)
            print("快速分析完成！")
            
        print(f"分析结果已保存到: {args.output}")
        
    except Exception as e:
        logger.error(f"分析失败: {e}")
        print(f"分析失败: {e}")

if __name__ == "__main__":
    main()
