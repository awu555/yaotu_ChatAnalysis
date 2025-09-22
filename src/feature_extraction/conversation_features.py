"""
对话特征提取模块
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import logging
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)

class ConversationFeatureExtractor:
    """对话特征提取器"""
    
    def __init__(self):
        self.features = {}
        
    def extract_conversation_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        提取对话特征
        
        Args:
            df: 聊天数据DataFrame
            
        Returns:
            包含特征的DataFrame
        """
        df_features = df.copy()
        
        # 确保时间戳是datetime类型
        if 'timestamp' in df_features.columns:
            df_features['timestamp'] = pd.to_datetime(df_features['timestamp'])
            
        # 按对话分组计算特征
        conversation_features = []
        
        for conv_id, group in df_features.groupby('conversation_id'):
            features = self._extract_single_conversation_features(group)
            features['conversation_id'] = conv_id
            conversation_features.append(features)
            
        # 合并特征
        features_df = pd.DataFrame(conversation_features)
        
        # 将特征合并回原始数据
        df_features = df_features.merge(features_df, on='conversation_id', how='left')
        
        logger.info(f"提取对话特征完成，共 {len(features_df)} 个对话")
        
        return df_features
        
    def _extract_single_conversation_features(self, group: pd.DataFrame) -> Dict:
        """提取单个对话的特征"""
        features = {}
        
        # 基本统计特征
        features['message_count'] = len(group)
        features['user_message_count'] = len(group[group['message_type'] == 'user'])
        features['guide_message_count'] = len(group[group['message_type'] == 'guide'])
        
        # 消息长度特征
        if 'message_content' in group.columns:
            message_lengths = group['message_content'].str.len()
            features['avg_message_length'] = message_lengths.mean()
            features['max_message_length'] = message_lengths.max()
            features['min_message_length'] = message_lengths.min()
            
        # 对话时长特征
        if 'timestamp' in group.columns and len(group) > 1:
            timestamps = pd.to_datetime(group['timestamp']).sort_values()
            features['conversation_duration_minutes'] = (
                timestamps.max() - timestamps.min()
            ).total_seconds() / 60
            
            # 消息间隔
            intervals = timestamps.diff().dropna()
            features['avg_message_interval_minutes'] = intervals.mean().total_seconds() / 60
            features['max_message_interval_minutes'] = intervals.max().total_seconds() / 60
            
        # 对话模式特征
        features['user_guide_ratio'] = (
            features['user_message_count'] / max(features['guide_message_count'], 1)
        )
        
        # 对话活跃度（每小时消息数）
        if 'conversation_duration_minutes' in features and features['conversation_duration_minutes'] > 0:
            features['messages_per_hour'] = (
                features['message_count'] / (features['conversation_duration_minutes'] / 60)
            )
        else:
            features['messages_per_hour'] = 0
            
        # 转化特征
        if 'is_converted' in group.columns:
            features['is_converted'] = group['is_converted'].iloc[0] if len(group) > 0 else False
            
        return features
        
    def extract_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        提取时间相关特征
        
        Args:
            df: 聊天数据DataFrame
            
        Returns:
            包含时间特征的DataFrame
        """
        df_temporal = df.copy()
        
        if 'timestamp' in df_temporal.columns:
            df_temporal['timestamp'] = pd.to_datetime(df_temporal['timestamp'])
            
            # 提取时间特征
            df_temporal['hour'] = df_temporal['timestamp'].dt.hour
            df_temporal['day_of_week'] = df_temporal['timestamp'].dt.dayofweek
            df_temporal['day_of_month'] = df_temporal['timestamp'].dt.day
            df_temporal['month'] = df_temporal['timestamp'].dt.month
            df_temporal['year'] = df_temporal['timestamp'].dt.year
            
            # 时间段分类
            df_temporal['time_period'] = df_temporal['hour'].apply(self._classify_time_period)
            df_temporal['is_weekend'] = df_temporal['day_of_week'].isin([5, 6])
            
        return df_temporal
        
    def _classify_time_period(self, hour: int) -> str:
        """分类时间段"""
        if 6 <= hour < 12:
            return 'morning'
        elif 12 <= hour < 18:
            return 'afternoon'
        elif 18 <= hour < 22:
            return 'evening'
        else:
            return 'night'
            
    def extract_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        提取交互特征
        
        Args:
            df: 聊天数据DataFrame
            
        Returns:
            包含交互特征的DataFrame
        """
        df_interaction = df.copy()
        
        # 按对话分组
        interaction_features = []
        
        for conv_id, group in df_interaction.groupby('conversation_id'):
            features = self._extract_interaction_patterns(group)
            features['conversation_id'] = conv_id
            interaction_features.append(features)
            
        features_df = pd.DataFrame(interaction_features)
        df_interaction = df_interaction.merge(features_df, on='conversation_id', how='left')
        
        return df_interaction
        
    def _extract_interaction_patterns(self, group: pd.DataFrame) -> Dict:
        """提取交互模式"""
        features = {}
        
        if len(group) < 2:
            return features
            
        # 消息类型序列
        message_types = group['message_type'].tolist()
        
        # 计算连续相同类型消息的数量
        consecutive_counts = []
        current_count = 1
        current_type = message_types[0]
        
        for i in range(1, len(message_types)):
            if message_types[i] == current_type:
                current_count += 1
            else:
                consecutive_counts.append(current_count)
                current_count = 1
                current_type = message_types[i]
        consecutive_counts.append(current_count)
        
        features['max_consecutive_messages'] = max(consecutive_counts)
        features['avg_consecutive_messages'] = np.mean(consecutive_counts)
        
        # 交替模式（用户-导游-用户-导游）
        alternations = 0
        for i in range(1, len(message_types)):
            if message_types[i] != message_types[i-1]:
                alternations += 1
                
        features['alternation_count'] = alternations
        features['alternation_ratio'] = alternations / max(len(message_types) - 1, 1)
        
        return features
        
    def get_feature_summary(self, df: pd.DataFrame) -> Dict:
        """
        获取特征摘要
        
        Args:
            df: 包含特征的DataFrame
            
        Returns:
            特征摘要字典
        """
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        
        summary = {}
        for col in numeric_columns:
            summary[col] = {
                'mean': df[col].mean(),
                'std': df[col].std(),
                'min': df[col].min(),
                'max': df[col].max(),
                'median': df[col].median()
            }
            
        return summary
