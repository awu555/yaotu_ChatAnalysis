"""
数据验证模块
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

class DataValidator:
    """数据验证器"""
    
    def __init__(self):
        self.validation_results = {}
        
    def validate_data_quality(self, df: pd.DataFrame) -> Dict[str, any]:
        """
        验证数据质量
        
        Args:
            df: 数据DataFrame
            
        Returns:
            验证结果字典
        """
        results = {
            'total_records': len(df),
            'missing_values': {},
            'data_types': {},
            'duplicates': 0,
            'outliers': {},
            'quality_score': 0.0
        }
        
        # 检查缺失值
        missing_values = df.isnull().sum()
        results['missing_values'] = missing_values[missing_values > 0].to_dict()
        
        # 检查数据类型
        results['data_types'] = df.dtypes.to_dict()
        
        # 检查重复记录
        results['duplicates'] = df.duplicated().sum()
        
        # 检查数值型字段的异常值
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        for col in numeric_columns:
            if col in df.columns:
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
                results['outliers'][col] = len(outliers)
        
        # 计算数据质量分数
        quality_score = self._calculate_quality_score(results)
        results['quality_score'] = quality_score
        
        self.validation_results = results
        logger.info(f"数据质量验证完成，质量分数: {quality_score:.2f}")
        
        return results
        
    def _calculate_quality_score(self, results: Dict) -> float:
        """计算数据质量分数"""
        score = 100.0
        
        # 缺失值扣分
        total_missing = sum(results['missing_values'].values())
        if results['total_records'] > 0:
            missing_ratio = total_missing / results['total_records']
            score -= missing_ratio * 50
            
        # 重复记录扣分
        if results['total_records'] > 0:
            duplicate_ratio = results['duplicates'] / results['total_records']
            score -= duplicate_ratio * 30
            
        # 异常值扣分
        total_outliers = sum(results['outliers'].values())
        if results['total_records'] > 0:
            outlier_ratio = total_outliers / results['total_records']
            score -= outlier_ratio * 20
            
        return max(0.0, score)
        
    def validate_chat_data_structure(self, df: pd.DataFrame) -> bool:
        """
        验证聊天数据结构
        
        Args:
            df: 聊天数据DataFrame
            
        Returns:
            是否通过验证
        """
        required_columns = [
            'conversation_id', 'user_id', 'guide_id',
            'message_content', 'message_type', 'timestamp'
        ]
        
        # 检查必要列
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            logger.error(f"缺少必要列: {missing_columns}")
            return False
            
        # 检查message_type的值
        valid_message_types = ['user', 'guide', 'system']
        invalid_types = df[~df['message_type'].isin(valid_message_types)]['message_type'].unique()
        if len(invalid_types) > 0:
            logger.warning(f"发现无效的message_type: {invalid_types}")
            
        # 检查时间戳格式
        try:
            pd.to_datetime(df['timestamp'])
        except Exception as e:
            logger.error(f"时间戳格式错误: {e}")
            return False
            
        logger.info("聊天数据结构验证通过")
        return True
        
    def get_data_summary(self, df: pd.DataFrame) -> Dict:
        """
        获取数据摘要
        
        Args:
            df: 数据DataFrame
            
        Returns:
            数据摘要字典
        """
        summary = {
            'shape': df.shape,
            'columns': list(df.columns),
            'dtypes': df.dtypes.to_dict(),
            'memory_usage': df.memory_usage(deep=True).sum(),
            'null_counts': df.isnull().sum().to_dict(),
            'unique_counts': df.nunique().to_dict()
        }
        
        # 如果是聊天数据，添加特定统计
        if 'conversation_id' in df.columns:
            summary['conversations'] = df['conversation_id'].nunique()
            summary['users'] = df['user_id'].nunique() if 'user_id' in df.columns else 0
            summary['guides'] = df['guide_id'].nunique() if 'guide_id' in df.columns else 0
            
        if 'is_converted' in df.columns:
            summary['conversion_rate'] = df['is_converted'].mean()
            
        return summary
