"""
TF-IDF特征提取模块
"""
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction.text import CountVectorizer
from typing import List, Dict, Tuple, Optional
import logging
from collections import Counter

logger = logging.getLogger(__name__)

class TFIDFExtractor:
    """TF-IDF特征提取器"""
    
    def __init__(self, 
                 max_features: int = 1000,
                 min_df: int = 1,
                 max_df: float = 1.0,
                 ngram_range: Tuple[int, int] = (1, 2)):
        """
        初始化TF-IDF提取器
        
        Args:
            max_features: 最大特征数
            min_df: 最小文档频率
            max_df: 最大文档频率
            ngram_range: N-gram范围
        """
        self.max_features = max_features
        self.min_df = min_df
        self.max_df = max_df
        self.ngram_range = ngram_range
        
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            min_df=min_df,
            max_df=max_df,
            ngram_range=ngram_range,
            stop_words=None  # 使用自定义停用词
        )
        
        self.is_fitted = False
        
    def fit_transform(self, documents: List[List[str]]) -> np.ndarray:
        """
        训练TF-IDF模型并转换文档
        
        Args:
            documents: 文档列表，每个文档是词汇列表
            
        Returns:
            TF-IDF特征矩阵
        """
        try:
            # 将词汇列表转换为字符串
            documents_str = [' '.join(doc) if isinstance(doc, list) else doc for doc in documents]
            tfidf_matrix = self.vectorizer.fit_transform(documents_str)
            self.is_fitted = True
            logger.info(f"TF-IDF模型训练完成，特征维度: {tfidf_matrix.shape}")
            return tfidf_matrix
        except Exception as e:
            logger.error(f"TF-IDF训练失败: {e}")
            raise
            
    def transform(self, documents: List[List[str]]) -> np.ndarray:
        """
        转换新文档
        
        Args:
            documents: 新文档列表，每个文档是词汇列表
            
        Returns:
            TF-IDF特征矩阵
        """
        if not self.is_fitted:
            raise ValueError("模型尚未训练，请先调用fit_transform")
            
        # 将词汇列表转换为字符串
        documents_str = [' '.join(doc) if isinstance(doc, list) else doc for doc in documents]
        return self.vectorizer.transform(documents_str)
        
    def get_feature_names(self) -> List[str]:
        """获取特征名称"""
        if not self.is_fitted:
            raise ValueError("模型尚未训练")
        return self.vectorizer.get_feature_names_out().tolist()
        
    def get_top_keywords(self, 
                        tfidf_matrix: np.ndarray, 
                        top_k: int = 20) -> List[Tuple[str, float]]:
        """
        获取每个文档的top关键词
        
        Args:
            tfidf_matrix: TF-IDF矩阵
            top_k: 返回前k个关键词
            
        Returns:
            关键词和权重列表
        """
        if not self.is_fitted:
            raise ValueError("模型尚未训练")
            
        feature_names = self.get_feature_names()
        top_keywords = []
        
        for i in range(tfidf_matrix.shape[0]):
            # 获取当前文档的非零特征
            row = tfidf_matrix[i].toarray().flatten()
            non_zero_indices = np.where(row > 0)[0]
            
            # 按权重排序
            sorted_indices = non_zero_indices[np.argsort(row[non_zero_indices])[::-1]]
            
            # 获取top关键词
            doc_keywords = []
            for idx in sorted_indices[:top_k]:
                if row[idx] > 0:
                    doc_keywords.append((feature_names[idx], row[idx]))
                    
            top_keywords.append(doc_keywords)
            
        return top_keywords
        
    def get_global_top_keywords(self, 
                              tfidf_matrix: np.ndarray, 
                              top_k: int = 50) -> List[Tuple[str, float]]:
        """
        获取全局top关键词
        
        Args:
            tfidf_matrix: TF-IDF矩阵
            top_k: 返回前k个关键词
            
        Returns:
            全局关键词和权重列表
        """
        if not self.is_fitted:
            raise ValueError("模型尚未训练")
            
        # 计算每个特征的平均TF-IDF权重
        mean_scores = np.array(tfidf_matrix.mean(axis=0)).flatten()
        
        # 获取特征名称
        feature_names = self.get_feature_names()
        
        # 按权重排序
        sorted_indices = np.argsort(mean_scores)[::-1]
        
        # 返回top关键词
        top_keywords = []
        for idx in sorted_indices[:top_k]:
            if mean_scores[idx] > 0:
                top_keywords.append((feature_names[idx], mean_scores[idx]))
                
        return top_keywords
        
    def analyze_conversion_keywords(self, 
                                  df: pd.DataFrame,
                                  tfidf_matrix: np.ndarray,
                                  conversion_column: str = 'is_converted') -> Dict:
        """
        分析转化相关的关键词
        
        Args:
            df: 包含转化信息的数据
            tfidf_matrix: TF-IDF矩阵
            conversion_column: 转化列名
            
        Returns:
            转化分析结果
        """
        if conversion_column not in df.columns:
            raise ValueError(f"数据中缺少转化列: {conversion_column}")
            
        # 分离转化和非转化文档
        converted_mask = df[conversion_column] == True
        converted_matrix = tfidf_matrix[converted_mask]
        non_converted_matrix = tfidf_matrix[~converted_mask]
        
        # 计算平均TF-IDF权重
        converted_mean = np.array(converted_matrix.mean(axis=0)).flatten()
        non_converted_mean = np.array(non_converted_matrix.mean(axis=0)).flatten()
        
        # 计算差异
        difference = converted_mean - non_converted_mean
        
        # 获取特征名称
        feature_names = self.get_feature_names()
        
        # 找出差异最大的关键词
        sorted_indices = np.argsort(difference)[::-1]
        
        # 转化相关关键词（在转化组中权重更高）
        conversion_keywords = []
        for idx in sorted_indices[:20]:
            if difference[idx] > 0:
                conversion_keywords.append({
                    'keyword': feature_names[idx],
                    'converted_weight': converted_mean[idx],
                    'non_converted_weight': non_converted_mean[idx],
                    'difference': difference[idx]
                })
                
        # 非转化相关关键词（在非转化组中权重更高）
        non_conversion_keywords = []
        for idx in sorted_indices[-20:]:
            if difference[idx] < 0:
                non_conversion_keywords.append({
                    'keyword': feature_names[idx],
                    'converted_weight': converted_mean[idx],
                    'non_converted_weight': non_converted_mean[idx],
                    'difference': difference[idx]
                })
                
        return {
            'conversion_keywords': conversion_keywords,
            'non_conversion_keywords': non_conversion_keywords,
            'conversion_rate': df[conversion_column].mean()
        }
