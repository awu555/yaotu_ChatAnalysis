"""
基本功能测试
"""
import sys
import os
sys.path.append('../src')

import unittest
import pandas as pd
import numpy as np
from pathlib import Path

# 导入测试模块
from data_preprocessing import DataLoader, TextCleaner, DataValidator
from feature_extraction import TFIDFExtractor, ConversationFeatureExtractor
from topic_modeling import LDAModel, TopicAnalyzer
from conversion_analysis import ConversionAnalyzer, PricingModel

class TestBasicFunctionality(unittest.TestCase):
    """基本功能测试类"""
    
    def setUp(self):
        """测试前准备"""
        # 创建测试数据
        self.test_data = pd.DataFrame({
            'conversation_id': ['conv_001', 'conv_001', 'conv_002', 'conv_002'],
            'user_id': ['user_001', 'user_001', 'user_002', 'user_002'],
            'guide_id': ['guide_001', 'guide_001', 'guide_002', 'guide_002'],
            'message_content': [
                '你好，我想咨询一下东京的旅游路线',
                '好的，我可以为您推荐几个热门景点',
                '请问富士山一日游的价格是多少？',
                '富士山一日游的价格是500元'
            ],
            'message_type': ['user', 'guide', 'user', 'guide'],
            'timestamp': [
                '2024-01-01 10:00:00',
                '2024-01-01 10:05:00',
                '2024-01-01 11:00:00',
                '2024-01-01 11:05:00'
            ],
            'is_converted': [True, True, False, False]
        })
        
    def test_data_loader(self):
        """测试数据加载器"""
        loader = DataLoader('data/raw')
        
        # 测试示例数据加载
        sample_data = loader.load_sample_data()
        self.assertIsInstance(sample_data, pd.DataFrame)
        self.assertGreater(len(sample_data), 0)
        
        # 测试数据结构验证
        self.assertTrue(loader.validate_data_structure(sample_data))
        
    def test_text_cleaner(self):
        """测试文本清洗器"""
        cleaner = TextCleaner()
        
        # 测试文本清洗
        test_text = "你好，我想咨询一下东京的旅游路线！"
        cleaned_text = cleaner.clean_text(test_text)
        self.assertIsInstance(cleaned_text, str)
        
        # 测试分词
        words = cleaner.segment_text(cleaned_text)
        self.assertIsInstance(words, list)
        self.assertGreater(len(words), 0)
        
        # 测试DataFrame处理
        processed_data = cleaner.process_dataframe(self.test_data)
        self.assertIsInstance(processed_data, pd.DataFrame)
        self.assertIn('words', processed_data.columns)
        
    def test_data_validator(self):
        """测试数据验证器"""
        validator = DataValidator()
        
        # 测试数据质量验证
        quality_results = validator.validate_data_quality(self.test_data)
        self.assertIn('quality_score', quality_results)
        self.assertIsInstance(quality_results['quality_score'], float)
        
        # 测试聊天数据结构验证
        self.assertTrue(validator.validate_chat_data_structure(self.test_data))
        
    def test_tfidf_extractor(self):
        """测试TF-IDF提取器"""
        extractor = TFIDFExtractor()
        
        # 准备测试文档
        documents = [
            ['你好', '咨询', '东京', '旅游', '路线'],
            ['推荐', '热门', '景点', '东京', '旅游'],
            ['富士山', '一日游', '价格', '多少'],
            ['富士山', '一日游', '价格', '500元']
        ]
        
        # 测试TF-IDF训练
        tfidf_matrix = extractor.fit_transform(documents)
        self.assertIsNotNone(tfidf_matrix)
        self.assertEqual(tfidf_matrix.shape[0], len(documents))
        
        # 测试特征名称获取
        feature_names = extractor.get_feature_names()
        self.assertIsInstance(feature_names, list)
        
    def test_conversation_extractor(self):
        """测试对话特征提取器"""
        extractor = ConversationFeatureExtractor()
        
        # 测试对话特征提取
        processed_data = extractor.extract_conversation_features(self.test_data)
        self.assertIsInstance(processed_data, pd.DataFrame)
        
        # 检查是否添加了新的特征列
        new_columns = [col for col in processed_data.columns 
                      if col not in self.test_data.columns]
        self.assertGreater(len(new_columns), 0)
        
    def test_lda_model(self):
        """测试LDA模型"""
        model = LDAModel(num_topics=2)
        
        # 准备测试文档
        documents = [
            ['你好', '咨询', '东京', '旅游', '路线'],
            ['推荐', '热门', '景点', '东京', '旅游'],
            ['富士山', '一日游', '价格', '多少'],
            ['富士山', '一日游', '价格', '500元']
        ]
        
        # 测试模型训练
        lda_model = model.train(documents)
        self.assertIsNotNone(lda_model)
        
        # 测试主题获取
        topics = model.get_topics()
        self.assertIsInstance(topics, list)
        self.assertEqual(len(topics), 2)
        
    def test_conversion_analyzer(self):
        """测试转化分析器"""
        analyzer = ConversionAnalyzer()
        
        # 测试转化模式分析
        analysis_results = analyzer.analyze_conversion_patterns(self.test_data)
        self.assertIn('basic_stats', analysis_results)
        self.assertIn('conversion_rate', analysis_results['basic_stats'])
        
    def test_pricing_model(self):
        """测试定价模型"""
        model = PricingModel()
        
        # 测试定价因素分析
        pricing_analysis = model.analyze_pricing_factors(self.test_data)
        self.assertIn('conversation_features', pricing_analysis)
        
        # 测试定价计算
        test_features = {
            'message_count': 10,
            'avg_message_length': 20,
            'conversation_duration_minutes': 30
        }
        
        price = model.calculate_dynamic_pricing(test_features, 'value_based')
        self.assertIsInstance(price, float)
        self.assertGreater(price, 0)
        
    def test_integration(self):
        """测试集成功能"""
        # 测试完整的数据处理流程
        cleaner = TextCleaner()
        processed_data = cleaner.process_dataframe(self.test_data)
        
        extractor = ConversationFeatureExtractor()
        processed_data = extractor.extract_conversation_features(processed_data)
        
        # 验证处理后的数据
        self.assertIsInstance(processed_data, pd.DataFrame)
        self.assertGreater(len(processed_data), 0)
        
        # 验证关键列存在
        required_columns = ['message_count', 'user_message_count', 'guide_message_count']
        for col in required_columns:
            self.assertIn(col, processed_data.columns)

if __name__ == '__main__':
    # 运行测试
    unittest.main(verbosity=2)
