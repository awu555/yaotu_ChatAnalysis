"""
LDA主题建模模块
"""
import pandas as pd
import numpy as np
from gensim import corpora, models
from gensim.models import LdaModel
from gensim.models.coherencemodel import CoherenceModel
from typing import List, Dict, Tuple, Optional
import logging
from sklearn.model_selection import ParameterGrid

logger = logging.getLogger(__name__)

class LDAModel:
    """LDA主题建模器"""
    
    def __init__(self, 
                 num_topics: int = 5,
                 passes: int = 10,
                 alpha: float = 0.1,
                 beta: float = 0.1,
                 random_state: int = 42):
        """
        初始化LDA模型
        
        Args:
            num_topics: 主题数量
            passes: 训练轮数
            alpha: alpha参数
            beta: beta参数
            random_state: 随机种子
        """
        self.num_topics = num_topics
        self.passes = passes
        self.alpha = alpha
        self.beta = beta
        self.random_state = random_state
        
        self.model = None
        self.dictionary = None
        self.corpus = None
        self.is_trained = False
        
    def prepare_data(self, documents: List[List[str]]) -> Tuple:
        """
        准备LDA训练数据
        
        Args:
            documents: 文档列表，每个文档是词汇列表
            
        Returns:
            (dictionary, corpus) 元组
        """
        # 创建词典
        self.dictionary = corpora.Dictionary(documents)
        
        # 过滤极低频和极高频词汇（对于小数据集调整参数）
        if len(documents) < 5:
            self.dictionary.filter_extremes(no_below=1, no_above=1.0)
        else:
            self.dictionary.filter_extremes(no_below=2, no_above=0.95)
        
        # 创建语料库
        self.corpus = [self.dictionary.doc2bow(doc) for doc in documents]
        
        logger.info(f"数据准备完成，词典大小: {len(self.dictionary)}, 语料库大小: {len(self.corpus)}")
        
        return self.dictionary, self.corpus
        
    def train(self, documents: List[List[str]]) -> LdaModel:
        """
        训练LDA模型
        
        Args:
            documents: 文档列表
            
        Returns:
            训练好的LDA模型
        """
        # 准备数据
        self.prepare_data(documents)
        
        # 训练模型
        self.model = LdaModel(
            corpus=self.corpus,
            id2word=self.dictionary,
            num_topics=self.num_topics,
            passes=self.passes,
            alpha=self.alpha,
            eta=self.beta,
            random_state=self.random_state
        )
        
        self.is_trained = True
        logger.info(f"LDA模型训练完成，主题数: {self.num_topics}")
        
        return self.model
        
    def get_topics(self, num_words: int = 10) -> List[List[Tuple[str, float]]]:
        """
        获取主题关键词
        
        Args:
            num_words: 每个主题返回的关键词数量
            
        Returns:
            主题关键词列表
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练")
            
        topics = []
        for topic_id in range(self.num_topics):
            topic_words = self.model.show_topic(topic_id, num_words)
            topics.append(topic_words)
            
        return topics
        
    def get_document_topics(self, documents: List[List[str]]) -> np.ndarray:
        """
        获取文档主题分布
        
        Args:
            documents: 文档列表
            
        Returns:
            文档主题分布矩阵
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练")
            
        # 转换文档为词袋格式
        doc_corpus = [self.dictionary.doc2bow(doc) for doc in documents]
        
        # 获取文档主题分布
        doc_topics = []
        for doc in doc_corpus:
            topic_dist = self.model.get_document_topics(doc, minimum_probability=0.0)
            topic_probs = [prob for _, prob in topic_dist]
            doc_topics.append(topic_probs)
            
        return np.array(doc_topics)
        
    def predict_topic(self, document: List[str]) -> Tuple[int, float]:
        """
        预测单个文档的主题
        
        Args:
            document: 文档词汇列表
            
        Returns:
            (主题ID, 概率) 元组
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练")
            
        doc_bow = self.dictionary.doc2bow(document)
        topic_dist = self.model.get_document_topics(doc_bow)
        
        # 找到概率最高的主题
        best_topic = max(topic_dist, key=lambda x: x[1])
        
        return best_topic[0], best_topic[1]
        
    def calculate_coherence(self, documents: List[List[str]], 
                          coherence_measure: str = 'c_v') -> float:
        """
        计算主题一致性
        
        Args:
            documents: 文档列表
            coherence_measure: 一致性度量方法
            
        Returns:
            一致性分数
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练")
            
        coherence_model = CoherenceModel(
            model=self.model,
            texts=documents,
            dictionary=self.dictionary,
            coherence=coherence_measure
        )
        
        coherence_score = coherence_model.get_coherence()
        logger.info(f"主题一致性分数: {coherence_score:.4f}")
        
        return coherence_score
        
    def find_optimal_topics(self, 
                          documents: List[List[str]],
                          topic_range: range = range(2, 11),
                          coherence_measure: str = 'c_v') -> Dict:
        """
        寻找最优主题数
        
        Args:
            documents: 文档列表
            topic_range: 主题数范围
            coherence_measure: 一致性度量
            
        Returns:
            最优主题数分析结果
        """
        coherence_scores = []
        perplexity_scores = []
        
        for num_topics in topic_range:
            logger.info(f"测试主题数: {num_topics}")
            
            # 训练模型
            model = LdaModel(
                corpus=self.corpus,
                id2word=self.dictionary,
                num_topics=num_topics,
                passes=self.passes,
                alpha=self.alpha,
                eta=self.beta,
                random_state=self.random_state
            )
            
            # 计算一致性
            coherence_model = CoherenceModel(
                model=model,
                texts=documents,
                dictionary=self.dictionary,
                coherence=coherence_measure
            )
            coherence_score = coherence_model.get_coherence()
            coherence_scores.append(coherence_score)
            
            # 计算困惑度
            perplexity = model.log_perplexity(self.corpus)
            perplexity_scores.append(perplexity)
            
        # 找到最优主题数
        best_idx = np.argmax(coherence_scores)
        optimal_topics = topic_range[best_idx]
        
        results = {
            'topic_range': list(topic_range),
            'coherence_scores': coherence_scores,
            'perplexity_scores': perplexity_scores,
            'optimal_topics': optimal_topics,
            'best_coherence': coherence_scores[best_idx]
        }
        
        logger.info(f"最优主题数: {optimal_topics}, 一致性分数: {coherence_scores[best_idx]:.4f}")
        
        return results
        
    def analyze_topic_conversion(self, 
                               df: pd.DataFrame,
                               topic_distributions: np.ndarray,
                               conversion_column: str = 'is_converted') -> Dict:
        """
        分析主题与转化的关系
        
        Args:
            df: 包含转化信息的数据
            topic_distributions: 文档主题分布矩阵
            conversion_column: 转化列名
            
        Returns:
            主题转化分析结果
        """
        if conversion_column not in df.columns:
            raise ValueError(f"数据中缺少转化列: {conversion_column}")
            
        # 按对话分组分析
        conversation_topics = []
        conversation_conversions = []
        
        for conv_id, group in df.groupby('conversation_id'):
            # 获取对话的主题分布（取平均）
            conv_indices = group.index.tolist()
            conv_topic_dist = topic_distributions[conv_indices].mean(axis=0)
            conversation_topics.append(conv_topic_dist)
            
            # 获取转化信息
            conversion = group[conversion_column].iloc[0] if len(group) > 0 else False
            conversation_conversions.append(conversion)
            
        conversation_topics = np.array(conversation_topics)
        conversation_conversions = np.array(conversation_conversions)
        
        # 分析每个主题与转化的关系
        topic_conversion_analysis = {}
        
        for topic_id in range(self.num_topics):
            topic_scores = conversation_topics[:, topic_id]
            
            # 分离转化和非转化组
            converted_scores = topic_scores[conversation_conversions]
            non_converted_scores = topic_scores[~conversation_conversions]
            
            # 计算统计量
            topic_conversion_analysis[topic_id] = {
                'converted_mean': np.mean(converted_scores),
                'non_converted_mean': np.mean(non_converted_scores),
                'converted_std': np.std(converted_scores),
                'non_converted_std': np.std(non_converted_scores),
                'difference': np.mean(converted_scores) - np.mean(non_converted_scores),
                'conversion_rate': np.mean(conversation_conversions)
            }
            
        return {
            'topic_conversion_analysis': topic_conversion_analysis,
            'conversation_topics': conversation_topics,
            'conversation_conversions': conversation_conversions
        }
        
    def save_model(self, filepath: str):
        """保存模型"""
        if not self.is_trained:
            raise ValueError("模型尚未训练")
            
        self.model.save(filepath)
        logger.info(f"模型已保存到: {filepath}")
        
    def load_model(self, filepath: str):
        """加载模型"""
        self.model = LdaModel.load(filepath)
        self.is_trained = True
        logger.info(f"模型已从 {filepath} 加载")
