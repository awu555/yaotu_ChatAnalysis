"""
定价模型模块
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns

logger = logging.getLogger(__name__)

class PricingModel:
    """定价模型"""
    
    def __init__(self, 
                 base_price: float = 1.0,
                 max_price: float = 10.0,
                 min_price: float = 0.1):
        """
        初始化定价模型
        
        Args:
            base_price: 基础价格
            max_price: 最大价格
            min_price: 最小价格
        """
        self.base_price = base_price
        self.max_price = max_price
        self.min_price = min_price
        
        self.pricing_factors = {}
        self.price_model = None
        self.is_trained = False
        
    def analyze_pricing_factors(self, 
                               df: pd.DataFrame,
                               conversion_column: str = 'is_converted') -> Dict:
        """
        分析定价因素
        
        Args:
            df: 聊天数据
            conversion_column: 转化列名
            
        Returns:
            定价因素分析结果
        """
        # 按对话分组分析
        conversation_features = []
        
        for conv_id, group in df.groupby('conversation_id'):
            features = self._extract_pricing_features(group)
            features['conversation_id'] = conv_id
            features['is_converted'] = group[conversion_column].iloc[0] if len(group) > 0 else False
            conversation_features.append(features)
            
        conv_df = pd.DataFrame(conversation_features)
        
        # 分析定价因素
        pricing_analysis = self._analyze_pricing_impact(conv_df)
        
        # 计算价值指标
        value_metrics = self._calculate_value_metrics(conv_df)
        
        self.pricing_factors = {
            'conversation_features': conv_df,
            'pricing_analysis': pricing_analysis,
            'value_metrics': value_metrics
        }
        
        logger.info("定价因素分析完成")
        
        return self.pricing_factors
        
    def _extract_pricing_features(self, group: pd.DataFrame) -> Dict:
        """提取定价相关特征"""
        features = {}
        
        # 基本对话特征
        features['message_count'] = len(group)
        features['user_message_count'] = len(group[group['message_type'] == 'user'])
        features['guide_message_count'] = len(group[group['message_type'] == 'guide'])
        
        # 消息长度特征
        if 'message_content' in group.columns:
            message_lengths = group['message_content'].str.len()
            features['avg_message_length'] = message_lengths.mean()
            features['total_message_length'] = message_lengths.sum()
            
        # 对话时长
        if 'timestamp' in group.columns and len(group) > 1:
            timestamps = pd.to_datetime(group['timestamp']).sort_values()
            features['conversation_duration_minutes'] = (
                timestamps.max() - timestamps.min()
            ).total_seconds() / 60
            
        # 对话复杂度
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
        
    def _analyze_pricing_impact(self, conv_df: pd.DataFrame) -> Dict:
        """分析定价影响"""
        # 计算转化价值（基于对话特征）
        conv_df['conversion_value'] = self._calculate_conversion_value(conv_df)
        
        # 分析特征与价值的关系
        numeric_columns = conv_df.select_dtypes(include=[np.number]).columns
        numeric_columns = [col for col in numeric_columns 
                          if col not in ['conversation_id', 'is_converted', 'conversion_value']]
        
        feature_value_correlation = {}
        for col in numeric_columns:
            if col in conv_df.columns:
                correlation = conv_df[col].corr(conv_df['conversion_value'])
                feature_value_correlation[col] = correlation
                
        # 按转化状态分析价值
        converted_df = conv_df[conv_df['is_converted'] == True]
        non_converted_df = conv_df[conv_df['is_converted'] == False]
        
        value_analysis = {
            'converted_value_mean': converted_df['conversion_value'].mean() if len(converted_df) > 0 else 0,
            'non_converted_value_mean': non_converted_df['conversion_value'].mean() if len(non_converted_df) > 0 else 0,
            'value_difference': 0
        }
        
        if len(converted_df) > 0 and len(non_converted_df) > 0:
            value_analysis['value_difference'] = (
                value_analysis['converted_value_mean'] - value_analysis['non_converted_value_mean']
            )
            
        return {
            'feature_value_correlation': feature_value_correlation,
            'value_analysis': value_analysis,
            'conversion_values': conv_df['conversion_value'].tolist()
        }
        
    def _calculate_conversion_value(self, conv_df: pd.DataFrame) -> pd.Series:
        """计算转化价值"""
        # 基于多个因素计算价值分数
        value_score = (
            conv_df['message_count'] * 0.1 +  # 消息数量权重
            conv_df['avg_message_length'] * 0.05 +  # 平均消息长度
            conv_df['conversation_duration_minutes'] * 0.02 +  # 对话时长
            conv_df['messages_per_hour'] * 0.1  # 活跃度
        )
        
        # 归一化到0-1范围
        value_score = (value_score - value_score.min()) / (value_score.max() - value_score.min() + 1e-8)
        
        return value_score
        
    def _calculate_value_metrics(self, conv_df: pd.DataFrame) -> Dict:
        """计算价值指标"""
        # 基础价值指标
        total_conversations = len(conv_df)
        converted_conversations = len(conv_df[conv_df['is_converted'] == True])
        conversion_rate = converted_conversations / total_conversations if total_conversations > 0 else 0
        
        # 价值分布
        value_distribution = {
            'mean_value': conv_df['conversion_value'].mean(),
            'std_value': conv_df['conversion_value'].std(),
            'min_value': conv_df['conversion_value'].min(),
            'max_value': conv_df['conversion_value'].max()
        }
        
        # 高价值对话比例
        high_value_threshold = conv_df['conversion_value'].quantile(0.8)
        high_value_conversations = len(conv_df[conv_df['conversion_value'] > high_value_threshold])
        high_value_ratio = high_value_conversations / total_conversations if total_conversations > 0 else 0
        
        return {
            'total_conversations': total_conversations,
            'conversion_rate': conversion_rate,
            'value_distribution': value_distribution,
            'high_value_ratio': high_value_ratio,
            'high_value_threshold': high_value_threshold
        }
        
    def train_pricing_model(self, 
                           conv_df: pd.DataFrame,
                           target_column: str = 'conversion_value') -> Dict:
        """
        训练定价模型
        
        Args:
            conv_df: 对话特征数据
            target_column: 目标列名
            
        Returns:
            训练结果
        """
        # 准备特征
        feature_columns = [col for col in conv_df.columns 
                          if col not in ['conversation_id', 'is_converted', target_column]]
        
        X = conv_df[feature_columns].fillna(0)
        y = conv_df[target_column]
        
        # 分割数据
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # 训练多个模型
        models = {
            'linear_regression': LinearRegression(),
            'random_forest': RandomForestRegressor(random_state=42)
        }
        
        model_results = {}
        
        for model_name, model in models.items():
            # 训练模型
            model.fit(X_train, y_train)
            
            # 预测
            y_pred = model.predict(X_test)
            
            # 计算指标
            mse = mean_squared_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            
            model_results[model_name] = {
                'model': model,
                'mse': mse,
                'r2': r2,
                'y_test': y_test,
                'y_pred': y_pred
            }
            
        # 选择最佳模型
        best_model_name = max(model_results.keys(), key=lambda x: model_results[x]['r2'])
        self.price_model = model_results[best_model_name]['model']
        self.is_trained = True
        
        logger.info(f"定价模型训练完成，最佳模型: {best_model_name}")
        
        return model_results
        
    def calculate_dynamic_pricing(self, 
                                 conversation_features: Dict,
                                 pricing_strategy: str = 'value_based') -> float:
        """
        计算动态定价
        
        Args:
            conversation_features: 对话特征
            pricing_strategy: 定价策略
            
        Returns:
            建议价格
        """
        if pricing_strategy == 'value_based':
            return self._calculate_value_based_pricing(conversation_features)
        elif pricing_strategy == 'usage_based':
            return self._calculate_usage_based_pricing(conversation_features)
        elif pricing_strategy == 'conversion_based':
            return self._calculate_conversion_based_pricing(conversation_features)
        else:
            return self.base_price
            
    def _calculate_value_based_pricing(self, features: Dict) -> float:
        """基于价值的定价"""
        # 计算价值分数
        value_score = (
            features.get('message_count', 0) * 0.1 +
            features.get('avg_message_length', 0) * 0.05 +
            features.get('conversation_duration_minutes', 0) * 0.02 +
            features.get('messages_per_hour', 0) * 0.1
        )
        
        # 转换为价格
        price = self.base_price + (value_score * (self.max_price - self.base_price))
        
        return max(self.min_price, min(price, self.max_price))
        
    def _calculate_usage_based_pricing(self, features: Dict) -> float:
        """基于使用量的定价"""
        # 消息数量定价
        message_price = features.get('message_count', 0) * 0.1
        
        # 时长定价
        duration_price = features.get('conversation_duration_minutes', 0) * 0.02
        
        # 总价格
        price = self.base_price + message_price + duration_price
        
        return max(self.min_price, min(price, self.max_price))
        
    def _calculate_conversion_based_pricing(self, features: Dict) -> float:
        """基于转化概率的定价"""
        if not self.is_trained:
            return self.base_price
            
        # 使用训练好的模型预测价值
        feature_array = np.array([list(features.values())]).reshape(1, -1)
        predicted_value = self.price_model.predict(feature_array)[0]
        
        # 转换为价格
        price = self.base_price + (predicted_value * (self.max_price - self.base_price))
        
        return max(self.min_price, min(price, self.max_price))
        
    def generate_pricing_recommendations(self, 
                                        conv_df: pd.DataFrame,
                                        pricing_strategies: List[str] = None) -> Dict:
        """
        生成定价建议
        
        Args:
            conv_df: 对话数据
            pricing_strategies: 定价策略列表
            
        Returns:
            定价建议结果
        """
        if pricing_strategies is None:
            pricing_strategies = ['value_based', 'usage_based', 'conversion_based']
            
        pricing_recommendations = {}
        
        for conv_id, group in conv_df.groupby('conversation_id'):
            features = self._extract_pricing_features(group)
            
            conv_pricing = {}
            for strategy in pricing_strategies:
                price = self.calculate_dynamic_pricing(features, strategy)
                conv_pricing[strategy] = price
                
            pricing_recommendations[conv_id] = {
                'features': features,
                'pricing': conv_pricing,
                'recommended_price': np.mean(list(conv_pricing.values()))
            }
            
        return pricing_recommendations
        
    def analyze_pricing_impact(self, 
                              pricing_recommendations: Dict,
                              conversion_data: Dict) -> Dict:
        """
        分析定价影响
        
        Args:
            pricing_recommendations: 定价建议
            conversion_data: 转化数据
            
        Returns:
            定价影响分析结果
        """
        # 计算不同定价策略的收入预测
        revenue_analysis = {}
        
        for strategy in ['value_based', 'usage_based', 'conversion_based']:
            total_revenue = 0
            conversion_revenue = 0
            
            for conv_id, data in pricing_recommendations.items():
                price = data['pricing'][strategy]
                total_revenue += price
                
                # 如果该对话转化了，计算转化收入
                if conv_id in conversion_data and conversion_data[conv_id]:
                    conversion_revenue += price
                    
            revenue_analysis[strategy] = {
                'total_revenue': total_revenue,
                'conversion_revenue': conversion_revenue,
                'revenue_per_conversation': total_revenue / len(pricing_recommendations)
            }
            
        return revenue_analysis
        
    def plot_pricing_analysis(self, 
                            pricing_recommendations: Dict,
                            output_dir: str = None) -> Dict[str, str]:
        """
        绘制定价分析图表
        
        Args:
            pricing_recommendations: 定价建议
            output_dir: 输出目录
            
        Returns:
            输出文件路径字典
        """
        output_paths = {}
        
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # 1. 定价分布图
            self._plot_pricing_distribution(pricing_recommendations, output_dir)
            output_paths['pricing_distribution'] = str(output_dir / 'pricing_distribution.png')
            
            # 2. 定价策略对比
            self._plot_pricing_strategies(pricing_recommendations, output_dir)
            output_paths['pricing_strategies'] = str(output_dir / 'pricing_strategies.png')
            
        return output_paths
        
    def _plot_pricing_distribution(self, pricing_recommendations: Dict, output_dir: Path):
        """绘制定价分布图"""
        # 提取推荐价格
        recommended_prices = [data['recommended_price'] for data in pricing_recommendations.values()]
        
        plt.figure(figsize=(10, 6))
        plt.hist(recommended_prices, bins=20, alpha=0.7, color='skyblue', edgecolor='black')
        plt.xlabel('Recommended Price')
        plt.ylabel('Frequency')
        plt.title('Distribution of Recommended Prices')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_dir / 'pricing_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        
    def _plot_pricing_strategies(self, pricing_recommendations: Dict, output_dir: Path):
        """绘制定价策略对比图"""
        strategies = ['value_based', 'usage_based', 'conversion_based']
        strategy_prices = {strategy: [] for strategy in strategies}
        
        for data in pricing_recommendations.values():
            for strategy in strategies:
                strategy_prices[strategy].append(data['pricing'][strategy])
                
        # 创建箱线图
        fig, ax = plt.subplots(figsize=(12, 6))
        
        data_to_plot = [strategy_prices[strategy] for strategy in strategies]
        box_plot = ax.boxplot(data_to_plot, labels=strategies, patch_artist=True)
        
        # 设置颜色
        colors = ['lightblue', 'lightgreen', 'lightcoral']
        for patch, color in zip(box_plot['boxes'], colors):
            patch.set_facecolor(color)
            
        ax.set_ylabel('Price')
        ax.set_title('Pricing Strategy Comparison')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_dir / 'pricing_strategies.png', dpi=300, bbox_inches='tight')
        plt.close()
