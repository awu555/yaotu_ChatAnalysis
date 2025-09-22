"""
主题分析模块
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import logging
from collections import Counter

logger = logging.getLogger(__name__)

class TopicAnalyzer:
    """主题分析器"""
    
    def __init__(self):
        self.topic_labels = {}
        self.topic_keywords = {}
        
    def analyze_topic_distribution(self, 
                                 df: pd.DataFrame,
                                 topic_distributions: np.ndarray) -> Dict:
        """
        分析主题分布
        
        Args:
            df: 聊天数据
            topic_distributions: 主题分布矩阵
            
        Returns:
            主题分布分析结果
        """
        # 获取每个文档的主要主题
        main_topics = np.argmax(topic_distributions, axis=1)
        
        # 统计主题分布
        topic_counts = Counter(main_topics)
        total_docs = len(main_topics)
        
        topic_distribution = {
            topic_id: {
                'count': count,
                'percentage': count / total_docs * 100,
                'avg_probability': np.mean(topic_distributions[main_topics == topic_id, topic_id])
            }
            for topic_id, count in topic_counts.items()
        }
        
        # 按对话分组分析主题分布
        conversation_topics = []
        for conv_id, group in df.groupby('conversation_id'):
            conv_indices = group.index.tolist()
            conv_topic_dist = topic_distributions[conv_indices].mean(axis=0)
            main_topic = np.argmax(conv_topic_dist)
            conversation_topics.append({
                'conversation_id': conv_id,
                'main_topic': main_topic,
                'topic_distribution': conv_topic_dist.tolist()
            })
            
        return {
            'topic_distribution': topic_distribution,
            'conversation_topics': conversation_topics,
            'total_documents': total_docs
        }
        
    def identify_topic_labels(self, 
                            topics: List[List[Tuple[str, float]]],
                            custom_labels: Dict[int, str] = None) -> Dict[int, str]:
        """
        识别主题标签
        
        Args:
            topics: 主题关键词列表
            custom_labels: 自定义主题标签
            
        Returns:
            主题标签字典
        """
        if custom_labels:
            self.topic_labels = custom_labels
            return custom_labels
            
        # 基于关键词自动生成标签
        topic_labels = {}
        
        for topic_id, topic_words in enumerate(topics):
            # 获取前5个关键词
            top_words = [word for word, _ in topic_words[:5]]
            
            # 根据关键词生成标签
            label = self._generate_topic_label(top_words)
            topic_labels[topic_id] = label
            
        self.topic_labels = topic_labels
        logger.info(f"主题标签生成完成: {topic_labels}")
        
        return topic_labels
        
    def _generate_topic_label(self, keywords: List[str]) -> str:
        """根据关键词生成主题标签"""
        # 定义关键词类别映射
        category_mapping = {
            'price': ['价格', '费用', '收费', '多少钱', '预算', '便宜', '贵', '优惠'],
            'location': ['地点', '位置', '地址', '怎么去', '交通', '地铁', '公交'],
            'time': ['时间', '几点', '什么时候', '日期', '安排', '行程'],
            'service': ['服务', '导游', '陪同', '翻译', '介绍', '推荐'],
            'travel': ['旅游', '景点', '观光', '游玩', '参观', '体验'],
            'food': ['美食', '餐厅', '料理', '吃', '食物', '推荐'],
            'shopping': ['购物', '商店', '买', '商品', '纪念品']
        }
        
        # 计算每个类别的匹配度
        category_scores = {}
        for category, words in category_mapping.items():
            score = sum(1 for keyword in keywords if any(word in keyword for word in words))
            category_scores[category] = score
            
        # 找到得分最高的类别
        if category_scores:
            best_category = max(category_scores, key=category_scores.get)
            if category_scores[best_category] > 0:
                return f"{best_category}_related"
                
        # 如果没有匹配的类别，使用前两个关键词
        return "_".join(keywords[:2])
        
    def analyze_topic_evolution(self, 
                              df: pd.DataFrame,
                              topic_distributions: np.ndarray,
                              time_column: str = 'timestamp') -> Dict:
        """
        分析主题演化
        
        Args:
            df: 聊天数据
            topic_distributions: 主题分布矩阵
            time_column: 时间列名
            
        Returns:
            主题演化分析结果
        """
        if time_column not in df.columns:
            raise ValueError(f"数据中缺少时间列: {time_column}")
            
        # 确保时间列是datetime类型
        df_time = df.copy()
        df_time[time_column] = pd.to_datetime(df_time[time_column])
        
        # 按时间分组
        df_time['date'] = df_time[time_column].dt.date
        df_time['hour'] = df_time[time_column].dt.hour
        
        # 分析每日主题分布
        daily_topics = {}
        for date, group in df_time.groupby('date'):
            group_indices = group.index.tolist()
            daily_topic_dist = topic_distributions[group_indices].mean(axis=0)
            daily_topics[date] = daily_topic_dist.tolist()
            
        # 分析每小时主题分布
        hourly_topics = {}
        for hour, group in df_time.groupby('hour'):
            group_indices = group.index.tolist()
            hourly_topic_dist = topic_distributions[group_indices].mean(axis=0)
            hourly_topics[hour] = hourly_topic_dist.tolist()
            
        return {
            'daily_topics': daily_topics,
            'hourly_topics': hourly_topics
        }
        
    def analyze_topic_sentiment(self, 
                               df: pd.DataFrame,
                               topic_distributions: np.ndarray,
                               sentiment_column: str = 'sentiment') -> Dict:
        """
        分析主题情感
        
        Args:
            df: 聊天数据
            topic_distributions: 主题分布矩阵
            sentiment_column: 情感列名
            
        Returns:
            主题情感分析结果
        """
        if sentiment_column not in df.columns:
            logger.warning(f"数据中缺少情感列: {sentiment_column}")
            return {}
            
        # 获取每个文档的主要主题
        main_topics = np.argmax(topic_distributions, axis=1)
        
        # 分析每个主题的情感分布
        topic_sentiment = {}
        for topic_id in range(topic_distributions.shape[1]):
            topic_mask = main_topics == topic_id
            topic_sentiments = df.loc[topic_mask, sentiment_column]
            
            if len(topic_sentiments) > 0:
                sentiment_counts = topic_sentiments.value_counts()
                sentiment_dist = sentiment_counts / len(topic_sentiments)
                
                topic_sentiment[topic_id] = {
                    'sentiment_distribution': sentiment_dist.to_dict(),
                    'total_documents': len(topic_sentiments),
                    'dominant_sentiment': sentiment_dist.idxmax()
                }
                
        return topic_sentiment
        
    def find_topic_transitions(self, 
                              df: pd.DataFrame,
                              topic_distributions: np.ndarray) -> Dict:
        """
        分析主题转换
        
        Args:
            df: 聊天数据
            topic_distributions: 主题分布矩阵
            
        Returns:
            主题转换分析结果
        """
        # 按对话分组分析主题转换
        transition_matrix = np.zeros((topic_distributions.shape[1], topic_distributions.shape[1]))
        
        for conv_id, group in df.groupby('conversation_id'):
            conv_indices = group.index.tolist()
            if len(conv_indices) > 1:
                # 按时间排序
                conv_df = df.loc[conv_indices].sort_values('timestamp')
                conv_topics = topic_distributions[conv_df.index]
                
                # 计算主题转换
                for i in range(len(conv_topics) - 1):
                    current_topic = np.argmax(conv_topics[i])
                    next_topic = np.argmax(conv_topics[i + 1])
                    transition_matrix[current_topic, next_topic] += 1
                    
        # 归一化转换矩阵
        row_sums = transition_matrix.sum(axis=1)
        transition_probabilities = np.divide(transition_matrix, row_sums[:, np.newaxis], 
                                          out=np.zeros_like(transition_matrix), 
                                          where=row_sums[:, np.newaxis] != 0)
        
        return {
            'transition_matrix': transition_matrix.tolist(),
            'transition_probabilities': transition_probabilities.tolist()
        }
        
    def get_topic_summary(self, 
                         topics: List[List[Tuple[str, float]]],
                         topic_distributions: np.ndarray,
                         df: pd.DataFrame) -> Dict:
        """
        获取主题摘要
        
        Args:
            topics: 主题关键词列表
            topic_distributions: 主题分布矩阵
            df: 聊天数据
            
        Returns:
            主题摘要
        """
        # 分析主题分布
        distribution_analysis = self.analyze_topic_distribution(df, topic_distributions)
        
        # 生成主题标签
        topic_labels = self.identify_topic_labels(topics)
        
        # 创建主题摘要
        topic_summary = {}
        for topic_id, topic_words in enumerate(topics):
            topic_summary[topic_id] = {
                'label': topic_labels.get(topic_id, f"Topic_{topic_id}"),
                'keywords': topic_words,
                'distribution': distribution_analysis['topic_distribution'].get(topic_id, {}),
                'top_keywords': [word for word, _ in topic_words[:5]]
            }
            
        return topic_summary
