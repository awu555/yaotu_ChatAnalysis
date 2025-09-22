"""
关键词分析模块
"""
import pandas as pd
import numpy as np
from collections import Counter, defaultdict
from typing import Dict, List, Tuple, Set
import logging
import re

logger = logging.getLogger(__name__)

class KeywordAnalyzer:
    """关键词分析器"""
    
    def __init__(self):
        self.keyword_stats = {}
        self.topic_keywords = {}
        
    def analyze_keyword_frequency(self, 
                                df: pd.DataFrame,
                                text_column: str = 'words',
                                top_k: int = 50) -> Dict:
        """
        分析关键词频率
        
        Args:
            df: 包含分词数据的DataFrame
            text_column: 文本列名
            top_k: 返回前k个关键词
            
        Returns:
            关键词分析结果
        """
        # 合并所有词汇
        all_words = []
        for words in df[text_column]:
            if isinstance(words, list):
                all_words.extend(words)
                
        # 统计词频
        word_freq = Counter(all_words)
        total_words = len(all_words)
        
        # 获取top关键词
        top_keywords = word_freq.most_common(top_k)
        
        # 计算TF（词频）
        tf_scores = {word: count / total_words for word, count in top_keywords}
        
        # 计算IDF（逆文档频率）
        doc_count = len(df)
        idf_scores = {}
        for word in word_freq.keys():
            doc_freq = sum(1 for words in df[text_column] 
                          if isinstance(words, list) and word in words)
            idf_scores[word] = np.log(doc_count / max(doc_freq, 1))
            
        # 计算TF-IDF
        tfidf_scores = {word: tf_scores.get(word, 0) * idf_scores.get(word, 0) 
                        for word in word_freq.keys()}
        
        # 按TF-IDF排序
        sorted_tfidf = sorted(tfidf_scores.items(), key=lambda x: x[1], reverse=True)
        top_tfidf_keywords = sorted_tfidf[:top_k]
        
        self.keyword_stats = {
            'total_words': total_words,
            'unique_words': len(word_freq),
            'top_frequency': top_keywords,
            'top_tfidf': top_tfidf_keywords,
            'tf_scores': tf_scores,
            'idf_scores': idf_scores,
            'tfidf_scores': tfidf_scores
        }
        
        logger.info(f"关键词分析完成，共 {total_words} 个词，{len(word_freq)} 个唯一词")
        
        return self.keyword_stats
        
    def analyze_conversion_keywords(self, 
                                  df: pd.DataFrame,
                                  text_column: str = 'words',
                                  conversion_column: str = 'is_converted') -> Dict:
        """
        分析转化相关关键词
        
        Args:
            df: 包含转化信息的数据
            text_column: 文本列名
            conversion_column: 转化列名
            
        Returns:
            转化关键词分析结果
        """
        if conversion_column not in df.columns:
            raise ValueError(f"数据中缺少转化列: {conversion_column}")
            
        # 分离转化和非转化数据
        converted_df = df[df[conversion_column] == True]
        non_converted_df = df[df[conversion_column] == False]
        
        # 分析转化组关键词
        converted_keywords = self._extract_keywords_from_group(converted_df, text_column)
        non_converted_keywords = self._extract_keywords_from_group(non_converted_df, text_column)
        
        # 计算关键词差异
        all_keywords = set(converted_keywords.keys()) | set(non_converted_keywords.keys())
        keyword_differences = {}
        
        for keyword in all_keywords:
            converted_freq = converted_keywords.get(keyword, 0)
            non_converted_freq = non_converted_keywords.get(keyword, 0)
            
            # 计算相对频率差异
            converted_ratio = converted_freq / max(len(converted_df), 1)
            non_converted_ratio = non_converted_freq / max(len(non_converted_df), 1)
            
            difference = converted_ratio - non_converted_ratio
            
            keyword_differences[keyword] = {
                'converted_frequency': converted_freq,
                'non_converted_frequency': non_converted_freq,
                'converted_ratio': converted_ratio,
                'non_converted_ratio': non_converted_ratio,
                'difference': difference
            }
            
        # 按差异排序
        sorted_differences = sorted(keyword_differences.items(), 
                                  key=lambda x: x[1]['difference'], reverse=True)
        
        # 获取促进转化的关键词
        conversion_positive = [item for item in sorted_differences if item[1]['difference'] > 0]
        conversion_negative = [item for item in sorted_differences if item[1]['difference'] < 0]
        
        return {
            'conversion_positive_keywords': conversion_positive[:20],
            'conversion_negative_keywords': conversion_negative[-20:],
            'conversion_rate': df[conversion_column].mean(),
            'keyword_differences': dict(sorted_differences)
        }
        
    def _extract_keywords_from_group(self, df: pd.DataFrame, text_column: str) -> Dict[str, int]:
        """从数据组中提取关键词频率"""
        keyword_freq = Counter()
        
        for words in df[text_column]:
            if isinstance(words, list):
                keyword_freq.update(words)
                
        return dict(keyword_freq)
        
    def analyze_topic_keywords(self, 
                              df: pd.DataFrame,
                              topic_column: str = 'topic',
                              text_column: str = 'words') -> Dict:
        """
        分析主题相关关键词
        
        Args:
            df: 包含主题信息的数据
            topic_column: 主题列名
            text_column: 文本列名
            
        Returns:
            主题关键词分析结果
        """
        if topic_column not in df.columns:
            raise ValueError(f"数据中缺少主题列: {topic_column}")
            
        topic_keywords = {}
        
        for topic in df[topic_column].unique():
            topic_df = df[df[topic_column] == topic]
            topic_keywords[topic] = self._extract_keywords_from_group(topic_df, text_column)
            
        self.topic_keywords = topic_keywords
        
        # 计算主题间关键词差异
        topic_differences = self._calculate_topic_differences(topic_keywords)
        
        return {
            'topic_keywords': topic_keywords,
            'topic_differences': topic_differences
        }
        
    def _calculate_topic_differences(self, topic_keywords: Dict) -> Dict:
        """计算主题间关键词差异"""
        topics = list(topic_keywords.keys())
        differences = {}
        
        for i, topic1 in enumerate(topics):
            for topic2 in topics[i+1:]:
                # 计算两个主题的关键词差异
                all_keywords = set(topic_keywords[topic1].keys()) | set(topic_keywords[topic2].keys())
                
                topic_diff = {}
                for keyword in all_keywords:
                    freq1 = topic_keywords[topic1].get(keyword, 0)
                    freq2 = topic_keywords[topic2].get(keyword, 0)
                    
                    # 计算相对频率差异
                    total1 = sum(topic_keywords[topic1].values())
                    total2 = sum(topic_keywords[topic2].values())
                    
                    ratio1 = freq1 / max(total1, 1)
                    ratio2 = freq2 / max(total2, 1)
                    
                    topic_diff[keyword] = {
                        'topic1_frequency': freq1,
                        'topic2_frequency': freq2,
                        'topic1_ratio': ratio1,
                        'topic2_ratio': ratio2,
                        'difference': ratio1 - ratio2
                    }
                    
                differences[f"{topic1}_vs_{topic2}"] = topic_diff
                
        return differences
        
    def extract_business_keywords(self, 
                                df: pd.DataFrame,
                                text_column: str = 'words') -> Dict:
        """
        提取业务相关关键词
        
        Args:
            df: 聊天数据
            text_column: 文本列名
            
        Returns:
            业务关键词分析结果
        """
        # 定义业务关键词类别
        business_categories = {
            'price_related': ['价格', '费用', '收费', '多少钱', '预算', '便宜', '贵', '优惠', '折扣'],
            'location_related': ['地点', '位置', '地址', '怎么去', '交通', '地铁', '公交', '出租车'],
            'time_related': ['时间', '几点', '什么时候', '日期', '安排', '行程', '计划'],
            'service_related': ['服务', '导游', '陪同', '翻译', '介绍', '推荐', '建议'],
            'travel_related': ['旅游', '景点', '观光', '游玩', '参观', '体验', '文化']
        }
        
        category_keywords = {}
        
        for category, keywords in business_categories.items():
            category_freq = Counter()
            
            for words in df[text_column]:
                if isinstance(words, list):
                    for word in words:
                        if word in keywords:
                            category_freq[word] += 1
                            
            category_keywords[category] = dict(category_freq)
            
        return category_keywords
        
    def get_keyword_cooccurrence(self, 
                               df: pd.DataFrame,
                               text_column: str = 'words',
                               min_cooccurrence: int = 2) -> Dict:
        """
        分析关键词共现
        
        Args:
            df: 聊天数据
            text_column: 文本列名
            min_cooccurrence: 最小共现次数
            
        Returns:
            关键词共现矩阵
        """
        cooccurrence_matrix = defaultdict(lambda: defaultdict(int))
        
        for words in df[text_column]:
            if isinstance(words, list) and len(words) > 1:
                # 计算词汇对
                for i, word1 in enumerate(words):
                    for word2 in words[i+1:]:
                        cooccurrence_matrix[word1][word2] += 1
                        cooccurrence_matrix[word2][word1] += 1
                        
        # 过滤低频共现
        filtered_cooccurrence = {}
        for word1, cooccurrences in cooccurrence_matrix.items():
            filtered_cooccurrence[word1] = {
                word2: count for word2, count in cooccurrences.items() 
                if count >= min_cooccurrence
            }
            
        return dict(filtered_cooccurrence)
