"""
转化分析模块
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns

logger = logging.getLogger(__name__)

class ConversionAnalyzer:
    """转化分析器"""
    
    def __init__(self):
        self.analysis_results = {}
        
    def analyze_conversion_patterns(self, 
                                  df: pd.DataFrame,
                                  conversion_column: str = 'is_converted') -> Dict:
        """
        分析转化模式
        
        Args:
            df: 聊天数据
            conversion_column: 转化列名
            
        Returns:
            转化模式分析结果
        """
        if conversion_column not in df.columns:
            raise ValueError(f"数据中缺少转化列: {conversion_column}")
            
        # 基本转化统计
        total_conversations = df['conversation_id'].nunique()
        converted_conversations = df[df[conversion_column] == True]['conversation_id'].nunique()
        conversion_rate = converted_conversations / total_conversations if total_conversations > 0 else 0
        
        # 按对话分组分析
        conversation_analysis = []
        
        for conv_id, group in df.groupby('conversation_id'):
            conv_features = self._extract_conversation_features(group)
            conv_features['conversation_id'] = conv_id
            conv_features['is_converted'] = group[conversion_column].iloc[0] if len(group) > 0 else False
            conversation_analysis.append(conv_features)
            
        conv_df = pd.DataFrame(conversation_analysis)
        
        # 分析转化相关特征
        conversion_features = self._analyze_conversion_features(conv_df)
        
        # 时间模式分析
        time_patterns = self._analyze_time_patterns(df, conversion_column)
        
        # 消息模式分析
        message_patterns = self._analyze_message_patterns(df, conversion_column)
        
        self.analysis_results = {
            'basic_stats': {
                'total_conversations': total_conversations,
                'converted_conversations': converted_conversations,
                'conversion_rate': conversion_rate
            },
            'conversion_features': conversion_features,
            'time_patterns': time_patterns,
            'message_patterns': message_patterns,
            'conversation_data': conv_df
        }
        
        logger.info(f"转化分析完成，转化率: {conversion_rate:.2%}")
        
        return self.analysis_results
        
    def _extract_conversation_features(self, group: pd.DataFrame) -> Dict:
        """提取对话特征"""
        features = {}
        
        # 基本统计
        features['message_count'] = len(group)
        features['user_message_count'] = len(group[group['message_type'] == 'user'])
        features['guide_message_count'] = len(group[group['message_type'] == 'guide'])
        
        # 消息长度
        if 'message_content' in group.columns:
            message_lengths = group['message_content'].str.len()
            features['avg_message_length'] = message_lengths.mean()
            features['max_message_length'] = message_lengths.max()
            features['min_message_length'] = message_lengths.min()
            
        # 对话时长
        if 'timestamp' in group.columns and len(group) > 1:
            timestamps = pd.to_datetime(group['timestamp']).sort_values()
            features['conversation_duration_minutes'] = (
                timestamps.max() - timestamps.min()
            ).total_seconds() / 60
            
            # 消息间隔
            intervals = timestamps.diff().dropna()
            features['avg_message_interval_minutes'] = intervals.mean().total_seconds() / 60
            features['max_message_interval_minutes'] = intervals.max().total_seconds() / 60
            
        # 对话模式
        features['user_guide_ratio'] = (
            features['user_message_count'] / max(features['guide_message_count'], 1)
        )
        
        # 活跃度
        if features.get('conversation_duration_minutes', 0) > 0:
            features['messages_per_hour'] = (
                features['message_count'] / (features['conversation_duration_minutes'] / 60)
            )
        else:
            features['messages_per_hour'] = 0
            
        return features
        
    def _analyze_conversion_features(self, conv_df: pd.DataFrame) -> Dict:
        """分析转化相关特征"""
        numeric_columns = conv_df.select_dtypes(include=[np.number]).columns
        numeric_columns = [col for col in numeric_columns if col != 'conversation_id']
        
        feature_analysis = {}
        
        for col in numeric_columns:
            if col in conv_df.columns:
                # 分离转化和非转化组
                converted = conv_df[conv_df['is_converted'] == True][col]
                non_converted = conv_df[conv_df['is_converted'] == False][col]
                
                if len(converted) > 0 and len(non_converted) > 0:
                    # 计算统计量
                    feature_analysis[col] = {
                        'converted_mean': converted.mean(),
                        'converted_std': converted.std(),
                        'non_converted_mean': non_converted.mean(),
                        'non_converted_std': non_converted.std(),
                        'difference': converted.mean() - non_converted.mean(),
                        'effect_size': self._calculate_effect_size(converted, non_converted)
                    }
                    
        return feature_analysis
        
    def _calculate_effect_size(self, group1: pd.Series, group2: pd.Series) -> float:
        """计算效应大小（Cohen's d）"""
        n1, n2 = len(group1), len(group2)
        if n1 == 0 or n2 == 0:
            return 0
            
        pooled_std = np.sqrt(((n1 - 1) * group1.var() + (n2 - 1) / (n1 + n2 - 2)))
        if pooled_std == 0:
            return 0
            
        return (group1.mean() - group2.mean()) / pooled_std
        
    def _analyze_time_patterns(self, df: pd.DataFrame, conversion_column: str) -> Dict:
        """分析时间模式"""
        if 'timestamp' not in df.columns:
            return {}
            
        df_time = df.copy()
        df_time['timestamp'] = pd.to_datetime(df_time['timestamp'])
        df_time['hour'] = df_time['timestamp'].dt.hour
        df_time['day_of_week'] = df_time['timestamp'].dt.dayofweek
        df_time['is_weekend'] = df_time['day_of_week'].isin([5, 6])
        
        # 按对话分组
        time_patterns = {}
        
        for conv_id, group in df_time.groupby('conversation_id'):
            conversion = group[conversion_column].iloc[0] if len(group) > 0 else False
            
            # 提取时间特征
            hour = group['hour'].iloc[0]
            day_of_week = group['day_of_week'].iloc[0]
            is_weekend = group['is_weekend'].iloc[0]
            
            time_patterns[conv_id] = {
                'hour': hour,
                'day_of_week': day_of_week,
                'is_weekend': is_weekend,
                'is_converted': conversion
            }
            
        time_df = pd.DataFrame(list(time_patterns.values()))
        
        # 分析时间与转化的关系
        time_analysis = {}
        
        # 按小时分析
        hourly_conversion = time_df.groupby('hour')['is_converted'].agg(['count', 'sum', 'mean'])
        time_analysis['hourly_conversion'] = hourly_conversion.to_dict()
        
        # 按星期分析
        daily_conversion = time_df.groupby('day_of_week')['is_converted'].agg(['count', 'sum', 'mean'])
        time_analysis['daily_conversion'] = daily_conversion.to_dict()
        
        # 周末vs工作日
        weekend_conversion = time_df.groupby('is_weekend')['is_converted'].agg(['count', 'sum', 'mean'])
        time_analysis['weekend_conversion'] = weekend_conversion.to_dict()
        
        return time_analysis
        
    def _analyze_message_patterns(self, df: pd.DataFrame, conversion_column: str) -> Dict:
        """分析消息模式"""
        message_patterns = {}
        
        for conv_id, group in df.groupby('conversation_id'):
            conversion = group[conversion_column].iloc[0] if len(group) > 0 else False
            
            # 消息类型序列
            message_types = group['message_type'].tolist()
            
            # 计算交替模式
            alternations = 0
            for i in range(1, len(message_types)):
                if message_types[i] != message_types[i-1]:
                    alternations += 1
                    
            # 计算连续相同类型消息
            consecutive_counts = []
            current_count = 1
            current_type = message_types[0] if message_types else 'user'
            
            for i in range(1, len(message_types)):
                if message_types[i] == current_type:
                    current_count += 1
                else:
                    consecutive_counts.append(current_count)
                    current_count = 1
                    current_type = message_types[i]
            consecutive_counts.append(current_count)
            
            message_patterns[conv_id] = {
                'alternation_count': alternations,
                'alternation_ratio': alternations / max(len(message_types) - 1, 1),
                'max_consecutive': max(consecutive_counts) if consecutive_counts else 0,
                'avg_consecutive': np.mean(consecutive_counts) if consecutive_counts else 0,
                'is_converted': conversion
            }
            
        pattern_df = pd.DataFrame(list(message_patterns.values()))
        
        # 分析模式与转化的关系
        pattern_analysis = {}
        numeric_columns = ['alternation_count', 'alternation_ratio', 'max_consecutive', 'avg_consecutive']
        
        for col in numeric_columns:
            if col in pattern_df.columns:
                converted = pattern_df[pattern_df['is_converted'] == True][col]
                non_converted = pattern_df[pattern_df['is_converted'] == False][col]
                
                if len(converted) > 0 and len(non_converted) > 0:
                    pattern_analysis[col] = {
                        'converted_mean': converted.mean(),
                        'non_converted_mean': non_converted.mean(),
                        'difference': converted.mean() - non_converted.mean()
                    }
                    
        return pattern_analysis
        
    def analyze_topic_conversion_relationship(self, 
                                            topic_distributions: np.ndarray,
                                            df: pd.DataFrame,
                                            conversion_column: str = 'is_converted') -> Dict:
        """
        分析主题与转化的关系
        
        Args:
            topic_distributions: 主题分布矩阵
            conversion_column: 转化列名
            
        Returns:
            主题转化关系分析结果
        """
        if conversion_column not in df.columns:
            raise ValueError(f"数据中缺少转化列: {conversion_column}")
            
        # 按对话分组分析
        conversation_topics = []
        conversation_conversions = []
        
        for conv_id, group in df.groupby('conversation_id'):
            conv_indices = group.index.tolist()
            conv_topic_dist = topic_distributions[conv_indices].mean(axis=0)
            conversation_topics.append(conv_topic_dist)
            
            conversion = group[conversion_column].iloc[0] if len(group) > 0 else False
            conversation_conversions.append(conversion)
            
        conversation_topics = np.array(conversation_topics)
        conversation_conversions = np.array(conversation_conversions)
        
        # 分析每个主题与转化的关系
        topic_conversion_analysis = {}
        
        for topic_id in range(topic_distributions.shape[1]):
            topic_scores = conversation_topics[:, topic_id]
            
            # 分离转化和非转化组
            converted_scores = topic_scores[conversation_conversions]
            non_converted_scores = topic_scores[~conversation_conversions]
            
            if len(converted_scores) > 0 and len(non_converted_scores) > 0:
                # 计算统计量
                topic_conversion_analysis[topic_id] = {
                    'converted_mean': np.mean(converted_scores),
                    'converted_std': np.std(converted_scores),
                    'non_converted_mean': np.mean(non_converted_scores),
                    'non_converted_std': np.std(non_converted_scores),
                    'difference': np.mean(converted_scores) - np.mean(non_converted_scores),
                    'effect_size': self._calculate_effect_size(
                        pd.Series(converted_scores), 
                        pd.Series(non_converted_scores)
                    )
                }
                
        return {
            'topic_conversion_analysis': topic_conversion_analysis,
            'conversation_topics': conversation_topics,
            'conversation_conversions': conversation_conversions
        }
        
    def plot_conversion_analysis(self, 
                               analysis_results: Dict,
                               output_dir: str = None) -> Dict[str, str]:
        """
        绘制转化分析图表
        
        Args:
            analysis_results: 分析结果
            output_dir: 输出目录
            
        Returns:
            输出文件路径字典
        """
        if output_dir:
            output_paths = {}
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # 绘制转化率分布
            conv_df = analysis_results['conversation_data']
            
            # 特征对比图
            feature_analysis = analysis_results['conversion_features']
            if feature_analysis:
                self._plot_feature_comparison(feature_analysis, output_dir)
                
            # 时间模式图
            time_patterns = analysis_results['time_patterns']
            if time_patterns:
                self._plot_time_patterns(time_patterns, output_dir)
                
            return output_paths
            
        return {}
        
    def _plot_feature_comparison(self, feature_analysis: Dict, output_dir: Path):
        """绘制特征对比图"""
        # 选择差异最大的特征
        significant_features = []
        for feature, analysis in feature_analysis.items():
            if abs(analysis['difference']) > 0.1:  # 设置阈值
                significant_features.append((feature, analysis))
                
        if not significant_features:
            return
            
        # 创建对比图
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.flatten()
        
        for i, (feature, analysis) in enumerate(significant_features[:4]):
            if i < len(axes):
                ax = axes[i]
                
                # 绘制箱线图
                data = [
                    [analysis['converted_mean']] * 100,  # 模拟数据
                    [analysis['non_converted_mean']] * 100
                ]
                
                ax.boxplot(data, labels=['Converted', 'Non-converted'])
                ax.set_title(f'{feature} Comparison')
                ax.set_ylabel('Value')
                
        plt.tight_layout()
        plt.savefig(output_dir / 'feature_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        
    def _plot_time_patterns(self, time_patterns: Dict, output_dir: Path):
        """绘制时间模式图"""
        if 'hourly_conversion' in time_patterns:
            hourly_data = time_patterns['hourly_conversion']
            
            fig, ax = plt.subplots(figsize=(12, 6))
            
            hours = list(range(24))
            conversion_rates = [hourly_data['mean'].get(hour, 0) for hour in hours]
            
            ax.plot(hours, conversion_rates, marker='o')
            ax.set_xlabel('Hour of Day')
            ax.set_ylabel('Conversion Rate')
            ax.set_title('Conversion Rate by Hour')
            ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(output_dir / 'hourly_conversion.png', dpi=300, bbox_inches='tight')
            plt.close()
