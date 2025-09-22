"""
主题可视化模块
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pyLDAvis
import pyLDAvis.gensim_models as gensimvis
from wordcloud import WordCloud
from typing import Dict, List, Tuple, Optional
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

class TopicVisualizer:
    """主题可视化器"""
    
    def __init__(self, 
                 figsize: Tuple[int, int] = (12, 8),
                 dpi: int = 300,
                 style: str = 'default'):
        """
        初始化可视化器
        
        Args:
            figsize: 图形大小
            dpi: 分辨率
            style: 图形样式
        """
        self.figsize = figsize
        self.dpi = dpi
        self.style = style
        
        # 设置图形样式
        plt.style.use(style)
        sns.set_palette("husl")
        
    def create_pyldavis(self, 
                       lda_model,
                       corpus,
                       dictionary,
                       output_path: str = None) -> pyLDAvis.PreparedData:
        """
        创建pyLDAvis交互式可视化
        
        Args:
            lda_model: LDA模型
            corpus: 语料库
            dictionary: 词典
            output_path: 输出路径
            
        Returns:
            pyLDAvis可视化对象
        """
        try:
            # 创建pyLDAvis可视化
            vis_data = gensimvis.prepare(lda_model, corpus, dictionary, sort_topics=False)
            
            if output_path:
                # 保存为HTML文件
                pyLDAvis.save_html(vis_data, output_path)
                logger.info(f"pyLDAvis可视化已保存到: {output_path}")
                
            return vis_data
            
        except Exception as e:
            logger.error(f"创建pyLDAvis可视化失败: {e}")
            raise
            
    def plot_topic_distribution(self, 
                               topic_distributions: np.ndarray,
                               topic_labels: Dict[int, str] = None,
                               output_path: str = None) -> plt.Figure:
        """
        绘制主题分布图
        
        Args:
            topic_distributions: 主题分布矩阵
            topic_labels: 主题标签
            output_path: 输出路径
            
        Returns:
            matplotlib图形对象
        """
        # 计算每个主题的平均分布
        topic_means = np.mean(topic_distributions, axis=0)
        
        # 创建标签
        if topic_labels:
            labels = [topic_labels.get(i, f"Topic {i}") for i in range(len(topic_means))]
        else:
            labels = [f"Topic {i}" for i in range(len(topic_means))]
            
        # 创建图形
        fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)
        
        # 绘制柱状图
        bars = ax.bar(labels, topic_means, color=sns.color_palette("husl", len(topic_means)))
        
        # 设置标签和标题
        ax.set_xlabel('Topics')
        ax.set_ylabel('Average Probability')
        ax.set_title('Topic Distribution')
        ax.tick_params(axis='x', rotation=45)
        
        # 添加数值标签
        for bar, value in zip(bars, topic_means):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                   f'{value:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=self.dpi, bbox_inches='tight')
            logger.info(f"主题分布图已保存到: {output_path}")
            
        return fig
        
    def plot_topic_evolution(self, 
                           evolution_data: Dict,
                           output_path: str = None) -> plt.Figure:
        """
        绘制主题演化图
        
        Args:
            evolution_data: 演化数据
            output_path: 输出路径
            
        Returns:
            matplotlib图形对象
        """
        if 'daily_topics' not in evolution_data:
            raise ValueError("演化数据中缺少daily_topics")
            
        daily_topics = evolution_data['daily_topics']
        
        # 转换为DataFrame
        dates = list(daily_topics.keys())
        topic_data = np.array(list(daily_topics.values()))
        
        # 创建图形
        fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)
        
        # 绘制堆叠面积图
        ax.stackplot(dates, topic_data.T, labels=[f"Topic {i}" for i in range(topic_data.shape[1])])
        
        ax.set_xlabel('Date')
        ax.set_ylabel('Topic Probability')
        ax.set_title('Topic Evolution Over Time')
        ax.legend(loc='upper right')
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=self.dpi, bbox_inches='tight')
            logger.info(f"主题演化图已保存到: {output_path}")
            
        return fig
        
    def create_topic_wordcloud(self, 
                              topics: List[List[Tuple[str, float]]],
                              topic_labels: Dict[int, str] = None,
                              output_dir: str = None) -> List[WordCloud]:
        """
        创建主题词云
        
        Args:
            topics: 主题关键词列表
            topic_labels: 主题标签
            output_dir: 输出目录
            
        Returns:
            词云对象列表
        """
        wordclouds = []
        
        for topic_id, topic_words in enumerate(topics):
            # 创建词频字典
            word_freq = {word: weight for word, weight in topic_words}
            
            # 创建词云
            wordcloud = WordCloud(
                width=800,
                height=400,
                background_color='white',
                max_words=50,
                colormap='viridis'
            ).generate_from_frequencies(word_freq)
            
            wordclouds.append(wordcloud)
            
            # 保存词云
            if output_dir:
                output_path = Path(output_dir) / f"topic_{topic_id}_wordcloud.png"
                wordcloud.to_file(output_path)
                logger.info(f"主题 {topic_id} 词云已保存到: {output_path}")
                
        return wordclouds
        
    def plot_topic_conversion_analysis(self, 
                                     conversion_analysis: Dict,
                                     topic_labels: Dict[int, str] = None,
                                     output_path: str = None) -> plt.Figure:
        """
        绘制主题转化分析图
        
        Args:
            conversion_analysis: 转化分析结果
            topic_labels: 主题标签
            output_path: 输出路径
            
        Returns:
            matplotlib图形对象
        """
        topic_analysis = conversion_analysis['topic_conversion_analysis']
        
        # 提取数据
        topics = list(topic_analysis.keys())
        converted_means = [topic_analysis[topic]['converted_mean'] for topic in topics]
        non_converted_means = [topic_analysis[topic]['non_converted_mean'] for topic in topics]
        differences = [topic_analysis[topic]['difference'] for topic in topics]
        
        # 创建标签
        if topic_labels:
            labels = [topic_labels.get(topic, f"Topic {topic}") for topic in topics]
        else:
            labels = [f"Topic {topic}" for topic in topics]
            
        # 创建图形
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), dpi=self.dpi)
        
        # 子图1：转化vs非转化对比
        x = np.arange(len(topics))
        width = 0.35
        
        ax1.bar(x - width/2, converted_means, width, label='Converted', alpha=0.8)
        ax1.bar(x + width/2, non_converted_means, width, label='Non-converted', alpha=0.8)
        
        ax1.set_xlabel('Topics')
        ax1.set_ylabel('Average Topic Probability')
        ax1.set_title('Topic Distribution: Converted vs Non-converted')
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, rotation=45)
        ax1.legend()
        
        # 子图2：差异分析
        colors = ['green' if diff > 0 else 'red' for diff in differences]
        ax2.bar(labels, differences, color=colors, alpha=0.7)
        ax2.set_xlabel('Topics')
        ax2.set_ylabel('Difference (Converted - Non-converted)')
        ax2.set_title('Topic Conversion Impact')
        ax2.tick_params(axis='x', rotation=45)
        ax2.axhline(y=0, color='black', linestyle='-', alpha=0.3)
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=self.dpi, bbox_inches='tight')
            logger.info(f"主题转化分析图已保存到: {output_path}")
            
        return fig
        
    def plot_topic_transitions(self, 
                             transition_data: Dict,
                             topic_labels: Dict[int, str] = None,
                             output_path: str = None) -> plt.Figure:
        """
        绘制主题转换热力图
        
        Args:
            transition_data: 转换数据
            topic_labels: 主题标签
            output_path: 输出路径
            
        Returns:
            matplotlib图形对象
        """
        transition_matrix = np.array(transition_data['transition_probabilities'])
        
        # 创建标签
        if topic_labels:
            labels = [topic_labels.get(i, f"Topic {i}") for i in range(len(transition_matrix))]
        else:
            labels = [f"Topic {i}" for i in range(len(transition_matrix))]
            
        # 创建图形
        fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)
        
        # 绘制热力图
        sns.heatmap(transition_matrix, 
                   annot=True, 
                   fmt='.3f',
                   cmap='Blues',
                   xticklabels=labels,
                   yticklabels=labels,
                   ax=ax)
        
        ax.set_xlabel('Next Topic')
        ax.set_ylabel('Current Topic')
        ax.set_title('Topic Transition Probabilities')
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=self.dpi, bbox_inches='tight')
            logger.info(f"主题转换图已保存到: {output_path}")
            
        return fig
        
    def create_comprehensive_dashboard(self, 
                                     lda_model,
                                     corpus,
                                     dictionary,
                                     topic_distributions: np.ndarray,
                                     df: pd.DataFrame,
                                     output_dir: str) -> Dict[str, str]:
        """
        创建综合仪表板
        
        Args:
            lda_model: LDA模型
            corpus: 语料库
            dictionary: 词典
            topic_distributions: 主题分布矩阵
            df: 聊天数据
            output_dir: 输出目录
            
        Returns:
            输出文件路径字典
        """
        output_paths = {}
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            # 1. 创建pyLDAvis可视化
            pyldavis_path = output_dir / "pyldavis_visualization.html"
            vis_data = self.create_pyldavis(lda_model, corpus, dictionary, str(pyldavis_path))
            output_paths['pyldavis'] = str(pyldavis_path)
            
            # 2. 绘制主题分布图
            topic_dist_path = output_dir / "topic_distribution.png"
            self.plot_topic_distribution(topic_distributions, output_path=str(topic_dist_path))
            output_paths['topic_distribution'] = str(topic_dist_path)
            
            # 3. 创建词云
            wordcloud_dir = output_dir / "wordclouds"
            wordcloud_dir.mkdir(exist_ok=True)
            
            topics = lda_model.show_topics(num_topics=-1, num_words=20)
            topic_words = [[(word, weight) for word, weight in topic[1]] for topic in topics]
            
            wordclouds = self.create_topic_wordcloud(topic_words, output_dir=str(wordcloud_dir))
            output_paths['wordclouds'] = str(wordcloud_dir)
            
            logger.info(f"综合仪表板创建完成，输出目录: {output_dir}")
            
        except Exception as e:
            logger.error(f"创建综合仪表板失败: {e}")
            raise
            
        return output_paths
