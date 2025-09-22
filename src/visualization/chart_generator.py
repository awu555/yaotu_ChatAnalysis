"""
图表生成模块
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from wordcloud import WordCloud
from typing import Dict, List, Tuple, Optional
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

class ChartGenerator:
    """图表生成器"""
    
    def __init__(self, 
                 figsize: Tuple[int, int] = (12, 8),
                 dpi: int = 300,
                 style: str = 'default'):
        """
        初始化图表生成器
        
        Args:
            figsize: 图形大小
            dpi: 分辨率
            style: 图形样式
        """
        self.figsize = figsize
        self.dpi = dpi
        self.style = style
        
        # 设置matplotlib样式
        try:
            plt.style.use(style)
        except OSError:
            plt.style.use('default')
        sns.set_palette("husl")
        
        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
        
    def create_conversion_analysis_charts(self, 
                                        analysis_results: Dict,
                                        output_dir: str = None) -> Dict[str, str]:
        """
        创建转化分析图表
        
        Args:
            analysis_results: 分析结果
            output_dir: 输出目录
            
        Returns:
            输出文件路径字典
        """
        output_paths = {}
        
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # 1. 转化率趋势图
            if 'time_patterns' in analysis_results:
                self._plot_conversion_trends(analysis_results['time_patterns'], output_dir)
                output_paths['conversion_trends'] = str(output_dir / 'conversion_trends.png')
                
            # 2. 特征重要性图
            if 'conversion_features' in analysis_results:
                self._plot_feature_importance(analysis_results['conversion_features'], output_dir)
                output_paths['feature_importance'] = str(output_dir / 'feature_importance.png')
                
            # 3. 转化分布图
            self._plot_conversion_distribution(analysis_results, output_dir)
            output_paths['conversion_distribution'] = str(output_dir / 'conversion_distribution.png')
            
        return output_paths
        
    def create_topic_analysis_charts(self, 
                                    topic_results: Dict,
                                    output_dir: str = None) -> Dict[str, str]:
        """
        创建主题分析图表
        
        Args:
            topic_results: 主题分析结果
            output_dir: 输出目录
            
        Returns:
            输出文件路径字典
        """
        output_paths = {}
        
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # 1. 主题分布饼图
            if 'topic_distribution' in topic_results:
                self._plot_topic_distribution_pie(topic_results['topic_distribution'], output_dir)
                output_paths['topic_distribution_pie'] = str(output_dir / 'topic_distribution_pie.png')
                
            # 2. 主题关键词云
            if 'topics' in topic_results:
                self._create_topic_wordclouds(topic_results['topics'], output_dir)
                output_paths['topic_wordclouds'] = str(output_dir / 'topic_wordclouds')
                
            # 3. 主题演化图
            if 'topic_evolution' in topic_results:
                self._plot_topic_evolution(topic_results['topic_evolution'], output_dir)
                output_paths['topic_evolution'] = str(output_dir / 'topic_evolution.png')
                
        return output_paths
        
    def create_interactive_dashboard(self, 
                                   data: Dict,
                                   output_path: str = None) -> str:
        """
        创建交互式仪表板
        
        Args:
            data: 数据字典
            output_path: 输出路径
            
        Returns:
            输出文件路径
        """
        # 创建子图
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('转化率分析', '主题分布', '特征重要性', '时间趋势'),
            specs=[[{"type": "bar"}, {"type": "pie"}],
                   [{"type": "bar"}, {"type": "scatter"}]]
        )
        
        # 添加转化率柱状图
        if 'conversion_analysis' in data:
            conv_data = data['conversion_analysis']
            fig.add_trace(
                go.Bar(x=['转化', '未转化'], 
                      y=[conv_data.get('conversion_rate', 0), 1 - conv_data.get('conversion_rate', 0)],
                      name='转化率'),
                row=1, col=1
            )
            
        # 添加主题分布饼图
        if 'topic_distribution' in data:
            topic_data = data['topic_distribution']
            labels = list(topic_data.keys())
            values = [topic_data[label]['percentage'] for label in labels]
            
            fig.add_trace(
                go.Pie(labels=labels, values=values, name='主题分布'),
                row=1, col=2
            )
            
        # 添加特征重要性柱状图
        if 'feature_importance' in data:
            feature_data = data['feature_importance']
            features = list(feature_data.keys())[:10]  # 前10个特征
            importance = [feature_data[f]['difference'] for f in features]
            
            fig.add_trace(
                go.Bar(x=features, y=importance, name='特征重要性'),
                row=2, col=1
            )
            
        # 添加时间趋势散点图
        if 'time_trends' in data:
            time_data = data['time_trends']
            fig.add_trace(
                go.Scatter(x=time_data['hours'], y=time_data['conversion_rates'],
                          mode='lines+markers', name='时间趋势'),
                row=2, col=2
            )
            
        # 更新布局
        fig.update_layout(
            title_text="聊天数据分析仪表板",
            showlegend=True,
            height=800
        )
        
        # 保存为HTML文件
        if output_path:
            fig.write_html(output_path)
            logger.info(f"交互式仪表板已保存到: {output_path}")
            
        return output_path
        
    def _plot_conversion_trends(self, time_patterns: Dict, output_dir: Path):
        """绘制转化趋势图"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 小时转化率
        if 'hourly_conversion' in time_patterns:
            hourly_data = time_patterns['hourly_conversion']
            hours = list(range(24))
            conversion_rates = [hourly_data['mean'].get(hour, 0) for hour in hours]
            
            axes[0, 0].plot(hours, conversion_rates, marker='o')
            axes[0, 0].set_title('按小时转化率')
            axes[0, 0].set_xlabel('小时')
            axes[0, 0].set_ylabel('转化率')
            axes[0, 0].grid(True, alpha=0.3)
            
        # 星期转化率
        if 'daily_conversion' in time_patterns:
            daily_data = time_patterns['daily_conversion']
            days = ['周一', '周二', '周三', '周四', '周五', '周六', '周日']
            conversion_rates = [daily_data['mean'].get(day, 0) for day in range(7)]
            
            axes[0, 1].bar(days, conversion_rates, color='skyblue', alpha=0.7)
            axes[0, 1].set_title('按星期转化率')
            axes[0, 1].set_ylabel('转化率')
            axes[0, 1].tick_params(axis='x', rotation=45)
            
        # 周末vs工作日
        if 'weekend_conversion' in time_patterns:
            weekend_data = time_patterns['weekend_conversion']
            categories = ['工作日', '周末']
            rates = [weekend_data['mean'].get(False, 0), weekend_data['mean'].get(True, 0)]
            
            axes[1, 0].bar(categories, rates, color=['lightcoral', 'lightgreen'], alpha=0.7)
            axes[1, 0].set_title('工作日vs周末转化率')
            axes[1, 0].set_ylabel('转化率')
            
        plt.tight_layout()
        plt.savefig(output_dir / 'conversion_trends.png', dpi=self.dpi, bbox_inches='tight')
        plt.close()
        
    def _plot_feature_importance(self, feature_analysis: Dict, output_dir: Path):
        """绘制特征重要性图"""
        # 选择差异最大的特征
        significant_features = []
        for feature, analysis in feature_analysis.items():
            if abs(analysis.get('difference', 0)) > 0.1:
                significant_features.append((feature, analysis))
                
        if not significant_features:
            return
            
        # 按差异排序
        significant_features.sort(key=lambda x: abs(x[1]['difference']), reverse=True)
        top_features = significant_features[:15]  # 前15个特征
        
        features, analyses = zip(*top_features)
        differences = [analysis['difference'] for analysis in analyses]
        
        # 创建颜色映射
        colors = ['green' if diff > 0 else 'red' for diff in differences]
        
        plt.figure(figsize=(12, 8))
        bars = plt.barh(features, differences, color=colors, alpha=0.7)
        
        plt.xlabel('差异 (转化组 - 非转化组)')
        plt.ylabel('特征')
        plt.title('特征重要性分析')
        plt.axvline(x=0, color='black', linestyle='-', alpha=0.3)
        plt.grid(True, alpha=0.3)
        
        # 添加数值标签
        for bar, diff in zip(bars, differences):
            plt.text(bar.get_width() + (0.01 if diff > 0 else -0.01), 
                    bar.get_y() + bar.get_height()/2, 
                    f'{diff:.3f}', 
                    ha='left' if diff > 0 else 'right', 
                    va='center')
        
        plt.tight_layout()
        plt.savefig(output_dir / 'feature_importance.png', dpi=self.dpi, bbox_inches='tight')
        plt.close()
        
    def _plot_conversion_distribution(self, analysis_results: Dict, output_dir: Path):
        """绘制转化分布图"""
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # 基本转化统计
        basic_stats = analysis_results.get('basic_stats', {})
        conversion_rate = basic_stats.get('conversion_rate', 0)
        
        # 转化率饼图
        labels = ['转化', '未转化']
        sizes = [conversion_rate, 1 - conversion_rate]
        colors = ['lightgreen', 'lightcoral']
        
        axes[0].pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
        axes[0].set_title('转化率分布')
        
        # 对话特征分布
        if 'conversation_data' in analysis_results:
            conv_df = analysis_results['conversation_data']
            
            # 消息数量分布
            message_counts = conv_df['message_count']
            converted_counts = conv_df[conv_df['is_converted'] == True]['message_count']
            non_converted_counts = conv_df[conv_df['is_converted'] == False]['message_count']
            
            axes[1].hist([converted_counts, non_converted_counts], 
                        bins=20, alpha=0.7, label=['转化', '未转化'], 
                        color=['green', 'red'])
            axes[1].set_xlabel('消息数量')
            axes[1].set_ylabel('频次')
            axes[1].set_title('消息数量分布')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
            
        plt.tight_layout()
        plt.savefig(output_dir / 'conversion_distribution.png', dpi=self.dpi, bbox_inches='tight')
        plt.close()
        
    def _plot_topic_distribution_pie(self, topic_distribution: Dict, output_dir: Path):
        """绘制主题分布饼图"""
        labels = list(topic_distribution.keys())
        sizes = [topic_distribution[label]['percentage'] for label in labels]
        
        plt.figure(figsize=(10, 8))
        wedges, texts, autotexts = plt.pie(sizes, labels=labels, autopct='%1.1f%%', 
                                          startangle=90, colors=plt.cm.Set3.colors)
        
        plt.title('主题分布')
        
        # 美化文本
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')
            
        plt.axis('equal')
        plt.tight_layout()
        plt.savefig(output_dir / 'topic_distribution.png', dpi=self.dpi, bbox_inches='tight')
        plt.close()
        
    def _create_topic_wordclouds(self, topics: List, output_dir: Path):
        """创建主题词云"""
        wordcloud_dir = output_dir / 'wordclouds'
        wordcloud_dir.mkdir(exist_ok=True)
        
        for i, topic in enumerate(topics):
            # 创建词频字典
            word_freq = {word: weight for word, weight in topic}
            
            # 创建词云
            wordcloud = WordCloud(
                width=800,
                height=400,
                background_color='white',
                max_words=50,
                colormap='viridis',
                font_path=None  # 可以指定中文字体路径
            ).generate_from_frequencies(word_freq)
            
            # 保存词云
            plt.figure(figsize=(10, 5))
            plt.imshow(wordcloud, interpolation='bilinear')
            plt.axis('off')
            plt.title(f'主题 {i} 关键词云')
            
            plt.tight_layout()
            plt.savefig(wordcloud_dir / f'topic_{i}_wordcloud.png', 
                       dpi=self.dpi, bbox_inches='tight')
            plt.close()
            
    def _plot_topic_evolution(self, evolution_data: Dict, output_dir: Path):
        """绘制主题演化图"""
        if 'daily_topics' not in evolution_data:
            return
            
        daily_topics = evolution_data['daily_topics']
        
        # 转换为DataFrame
        dates = list(daily_topics.keys())
        topic_data = np.array(list(daily_topics.values()))
        
        plt.figure(figsize=(15, 8))
        
        # 绘制堆叠面积图
        plt.stackplot(dates, topic_data.T, 
                     labels=[f'主题 {i}' for i in range(topic_data.shape[1])],
                     alpha=0.7)
        
        plt.xlabel('日期')
        plt.ylabel('主题概率')
        plt.title('主题演化趋势')
        plt.legend(loc='upper right')
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_dir / 'topic_evolution.png', dpi=self.dpi, bbox_inches='tight')
        plt.close()
        
    def create_correlation_heatmap(self, 
                                 data: pd.DataFrame,
                                 output_path: str = None) -> str:
        """
        创建相关性热力图
        
        Args:
            data: 数据DataFrame
            output_path: 输出路径
            
        Returns:
            输出文件路径
        """
        # 选择数值型列
        numeric_data = data.select_dtypes(include=[np.number])
        
        # 计算相关性矩阵
        correlation_matrix = numeric_data.corr()
        
        # 创建热力图
        plt.figure(figsize=(12, 10))
        sns.heatmap(correlation_matrix, 
                   annot=True, 
                   cmap='coolwarm', 
                   center=0,
                   square=True,
                   fmt='.2f')
        
        plt.title('特征相关性热力图')
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=self.dpi, bbox_inches='tight')
            logger.info(f"相关性热力图已保存到: {output_path}")
            
        return output_path
        
    def create_summary_report(self, 
                            analysis_results: Dict,
                            output_path: str = None) -> str:
        """
        创建摘要报告
        
        Args:
            analysis_results: 分析结果
            output_path: 输出路径
            
        Returns:
            输出文件路径
        """
        # 创建多子图报告
        fig = plt.figure(figsize=(20, 15))
        
        # 1. 转化率概览
        ax1 = plt.subplot(2, 3, 1)
        basic_stats = analysis_results.get('basic_stats', {})
        conversion_rate = basic_stats.get('conversion_rate', 0)
        
        labels = ['转化', '未转化']
        sizes = [conversion_rate, 1 - conversion_rate]
        colors = ['lightgreen', 'lightcoral']
        
        ax1.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
        ax1.set_title('转化率概览')
        
        # 2. 主题分布
        ax2 = plt.subplot(2, 3, 2)
        if 'topic_distribution' in analysis_results:
            topic_data = analysis_results['topic_distribution']
            topics = list(topic_data.keys())
            percentages = [topic_data[topic]['percentage'] for topic in topics]
            
            ax2.bar(topics, percentages, color='skyblue', alpha=0.7)
            ax2.set_title('主题分布')
            ax2.set_ylabel('百分比')
            ax2.tick_params(axis='x', rotation=45)
            
        # 3. 特征重要性
        ax3 = plt.subplot(2, 3, 3)
        if 'conversion_features' in analysis_results:
            feature_data = analysis_results['conversion_features']
            # 选择前10个重要特征
            top_features = sorted(feature_data.items(), 
                                key=lambda x: abs(x[1].get('difference', 0)), 
                                reverse=True)[:10]
            
            if top_features:
                features, analyses = zip(*top_features)
                differences = [analysis['difference'] for analysis in analyses]
                
                colors = ['green' if diff > 0 else 'red' for diff in differences]
                ax3.barh(features, differences, color=colors, alpha=0.7)
                ax3.set_title('特征重要性 (前10)')
                ax3.set_xlabel('差异')
                
        # 4. 时间趋势
        ax4 = plt.subplot(2, 3, 4)
        if 'time_patterns' in analysis_results and 'hourly_conversion' in analysis_results['time_patterns']:
            hourly_data = analysis_results['time_patterns']['hourly_conversion']
            hours = list(range(24))
            conversion_rates = [hourly_data['mean'].get(hour, 0) for hour in hours]
            
            ax4.plot(hours, conversion_rates, marker='o', color='blue', alpha=0.7)
            ax4.set_title('按小时转化率')
            ax4.set_xlabel('小时')
            ax4.set_ylabel('转化率')
            ax4.grid(True, alpha=0.3)
            
        # 5. 消息数量分布
        ax5 = plt.subplot(2, 3, 5)
        if 'conversation_data' in analysis_results:
            conv_df = analysis_results['conversation_data']
            message_counts = conv_df['message_count']
            
            ax5.hist(message_counts, bins=20, alpha=0.7, color='orange', edgecolor='black')
            ax5.set_title('消息数量分布')
            ax5.set_xlabel('消息数量')
            ax5.set_ylabel('频次')
            ax5.grid(True, alpha=0.3)
            
        # 6. 对话时长分布
        ax6 = plt.subplot(2, 3, 6)
        if 'conversation_data' in analysis_results:
            conv_df = analysis_results['conversation_data']
            if 'conversation_duration_minutes' in conv_df.columns:
                durations = conv_df['conversation_duration_minutes'].dropna()
                
                ax6.hist(durations, bins=20, alpha=0.7, color='purple', edgecolor='black')
                ax6.set_title('对话时长分布')
                ax6.set_xlabel('时长 (分钟)')
                ax6.set_ylabel('频次')
                ax6.grid(True, alpha=0.3)
        
        plt.suptitle('聊天数据分析摘要报告', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=self.dpi, bbox_inches='tight')
            logger.info(f"摘要报告已保存到: {output_path}")
            
        return output_path
