"""
仪表板创建模块
"""
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st
from typing import Dict, List, Optional
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

class DashboardCreator:
    """仪表板创建器"""
    
    def __init__(self):
        self.dashboard_config = {
            'theme': 'plotly_white',
            'color_scheme': 'viridis',
            'default_height': 400,
            'margin': {'l': 50, 'r': 50, 't': 50, 'b': 50}
        }
        
    def create_conversion_dashboard(self, 
                                  analysis_results: Dict,
                                  output_path: str = None) -> str:
        """
        创建转化分析仪表板
        
        Args:
            analysis_results: 分析结果
            output_path: 输出路径
            
        Returns:
            输出文件路径
        """
        # 创建子图
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=[
                '转化率概览', '按小时转化率', 
                '特征重要性', '消息数量分布',
                '主题分布', '对话时长分布'
            ],
            specs=[
                [{"type": "pie"}, {"type": "scatter"}],
                [{"type": "bar"}, {"type": "histogram"}],
                [{"type": "pie"}, {"type": "histogram"}]
            ]
        )
        
        # 1. 转化率概览
        basic_stats = analysis_results.get('basic_stats', {})
        conversion_rate = basic_stats.get('conversion_rate', 0)
        
        fig.add_trace(
            go.Pie(
                labels=['转化', '未转化'],
                values=[conversion_rate, 1 - conversion_rate],
                name="转化率",
                marker_colors=['lightgreen', 'lightcoral']
            ),
            row=1, col=1
        )
        
        # 2. 按小时转化率
        if 'time_patterns' in analysis_results and 'hourly_conversion' in analysis_results['time_patterns']:
            hourly_data = analysis_results['time_patterns']['hourly_conversion']
            hours = list(range(24))
            conversion_rates = [hourly_data['mean'].get(hour, 0) for hour in hours]
            
            fig.add_trace(
                go.Scatter(
                    x=hours,
                    y=conversion_rates,
                    mode='lines+markers',
                    name='按小时转化率',
                    line=dict(color='blue', width=2)
                ),
                row=1, col=2
            )
            
        # 3. 特征重要性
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
                
                fig.add_trace(
                    go.Bar(
                        x=differences,
                        y=features,
                        orientation='h',
                        name='特征重要性',
                        marker_color=colors
                    ),
                    row=2, col=1
                )
                
        # 4. 消息数量分布
        if 'conversation_data' in analysis_results:
            conv_df = analysis_results['conversation_data']
            message_counts = conv_df['message_count']
            
            fig.add_trace(
                go.Histogram(
                    x=message_counts,
                    name='消息数量分布',
                    marker_color='orange',
                    opacity=0.7
                ),
                row=2, col=2
            )
            
        # 5. 主题分布
        if 'topic_distribution' in analysis_results:
            topic_data = analysis_results['topic_distribution']
            topics = list(topic_data.keys())
            percentages = [topic_data[topic]['percentage'] for topic in topics]
            
            fig.add_trace(
                go.Pie(
                    labels=topics,
                    values=percentages,
                    name="主题分布"
                ),
                row=3, col=1
            )
            
        # 6. 对话时长分布
        if 'conversation_data' in analysis_results:
            conv_df = analysis_results['conversation_data']
            if 'conversation_duration_minutes' in conv_df.columns:
                durations = conv_df['conversation_duration_minutes'].dropna()
                
                fig.add_trace(
                    go.Histogram(
                        x=durations,
                        name='对话时长分布',
                        marker_color='purple',
                        opacity=0.7
                    ),
                    row=3, col=2
                )
        
        # 更新布局
        fig.update_layout(
            title_text="转化分析仪表板",
            showlegend=True,
            height=1200,
            template=self.dashboard_config['theme']
        )
        
        # 保存为HTML文件
        if output_path:
            fig.write_html(output_path)
            logger.info(f"转化分析仪表板已保存到: {output_path}")
            
        return output_path
        
    def create_topic_dashboard(self, 
                              topic_results: Dict,
                              output_path: str = None) -> str:
        """
        创建主题分析仪表板
        
        Args:
            topic_results: 主题分析结果
            output_path: 输出路径
            
        Returns:
            输出文件路径
        """
        # 创建子图
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=[
                '主题分布', '主题关键词',
                '主题演化趋势', '主题转化关系'
            ],
            specs=[
                [{"type": "pie"}, {"type": "bar"}],
                [{"type": "scatter"}, {"type": "bar"}]
            ]
        )
        
        # 1. 主题分布饼图
        if 'topic_distribution' in topic_results:
            topic_data = topic_results['topic_distribution']
            topics = list(topic_data.keys())
            percentages = [topic_data[topic]['percentage'] for topic in topics]
            
            fig.add_trace(
                go.Pie(
                    labels=topics,
                    values=percentages,
                    name="主题分布"
                ),
                row=1, col=1
            )
            
        # 2. 主题关键词
        if 'topics' in topic_results:
            topics = topic_results['topics']
            for i, topic in enumerate(topics[:5]):  # 前5个主题
                words, weights = zip(*topic[:10])  # 前10个关键词
                
                fig.add_trace(
                    go.Bar(
                        x=weights,
                        y=words,
                        orientation='h',
                        name=f'主题 {i}',
                        opacity=0.7
                    ),
                    row=1, col=2
                )
                
        # 3. 主题演化趋势
        if 'topic_evolution' in topic_results and 'daily_topics' in topic_results['topic_evolution']:
            daily_topics = topic_results['topic_evolution']['daily_topics']
            dates = list(daily_topics.keys())
            topic_data = np.array(list(daily_topics.values()))
            
            for i in range(min(5, topic_data.shape[1])):  # 前5个主题
                fig.add_trace(
                    go.Scatter(
                        x=dates,
                        y=topic_data[:, i],
                        mode='lines+markers',
                        name=f'主题 {i}',
                        opacity=0.7
                    ),
                    row=2, col=1
                )
                
        # 4. 主题转化关系
        if 'topic_conversion_analysis' in topic_results:
            conv_analysis = topic_results['topic_conversion_analysis']
            topics = list(conv_analysis.keys())
            differences = [conv_analysis[topic]['difference'] for topic in topics]
            
            colors = ['green' if diff > 0 else 'red' for diff in differences]
            
            fig.add_trace(
                go.Bar(
                    x=topics,
                    y=differences,
                    name='主题转化差异',
                    marker_color=colors
                ),
                row=2, col=2
            )
        
        # 更新布局
        fig.update_layout(
            title_text="主题分析仪表板",
            showlegend=True,
            height=800,
            template=self.dashboard_config['theme']
        )
        
        # 保存为HTML文件
        if output_path:
            fig.write_html(output_path)
            logger.info(f"主题分析仪表板已保存到: {output_path}")
            
        return output_path
        
    def create_pricing_dashboard(self, 
                                pricing_results: Dict,
                                output_path: str = None) -> str:
        """
        创建定价分析仪表板
        
        Args:
            pricing_results: 定价分析结果
            output_path: 输出路径
            
        Returns:
            输出文件路径
        """
        # 创建子图
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=[
                '定价策略对比', '价值分布',
                '收入预测', '定价建议分布'
            ],
            specs=[
                [{"type": "box"}, {"type": "histogram"}],
                [{"type": "bar"}, {"type": "histogram"}]
            ]
        )
        
        # 1. 定价策略对比
        if 'pricing_recommendations' in pricing_results:
            pricing_data = pricing_results['pricing_recommendations']
            
            strategies = ['value_based', 'usage_based', 'conversion_based']
            strategy_prices = {strategy: [] for strategy in strategies}
            
            for conv_data in pricing_data.values():
                for strategy in strategies:
                    if strategy in conv_data['pricing']:
                        strategy_prices[strategy].append(conv_data['pricing'][strategy])
            
            for strategy, prices in strategy_prices.items():
                if prices:
                    fig.add_trace(
                        go.Box(
                            y=prices,
                            name=strategy,
                            boxpoints='outliers'
                        ),
                        row=1, col=1
                    )
                    
        # 2. 价值分布
        if 'value_metrics' in pricing_results:
            value_data = pricing_results['value_metrics']
            if 'conversion_values' in value_data:
                values = value_data['conversion_values']
                
                fig.add_trace(
                    go.Histogram(
                        x=values,
                        name='价值分布',
                        marker_color='lightblue',
                        opacity=0.7
                    ),
                    row=1, col=2
                )
                
        # 3. 收入预测
        if 'revenue_analysis' in pricing_results:
            revenue_data = pricing_results['revenue_analysis']
            strategies = list(revenue_data.keys())
            total_revenues = [revenue_data[strategy]['total_revenue'] for strategy in strategies]
            
            fig.add_trace(
                go.Bar(
                    x=strategies,
                    y=total_revenues,
                    name='总收入预测',
                    marker_color='lightgreen'
                ),
                row=2, col=1
            )
            
        # 4. 定价建议分布
        if 'pricing_recommendations' in pricing_results:
            pricing_data = pricing_results['pricing_recommendations']
            recommended_prices = [data['recommended_price'] for data in pricing_data.values()]
            
            fig.add_trace(
                go.Histogram(
                    x=recommended_prices,
                    name='推荐价格分布',
                    marker_color='lightcoral',
                    opacity=0.7
                ),
                row=2, col=2
            )
        
        # 更新布局
        fig.update_layout(
            title_text="定价分析仪表板",
            showlegend=True,
            height=800,
            template=self.dashboard_config['theme']
        )
        
        # 保存为HTML文件
        if output_path:
            fig.write_html(output_path)
            logger.info(f"定价分析仪表板已保存到: {output_path}")
            
        return output_path
        
    def create_comprehensive_dashboard(self, 
                                     all_results: Dict,
                                     output_path: str = None) -> str:
        """
        创建综合分析仪表板
        
        Args:
            all_results: 所有分析结果
            output_path: 输出路径
            
        Returns:
            输出文件路径
        """
        # 创建标签页
        from plotly.subplots import make_subplots
        
        # 创建多个子图
        fig = make_subplots(
            rows=4, cols=3,
            subplot_titles=[
                '转化率概览', '主题分布', '特征重要性',
                '按小时转化率', '消息数量分布', '对话时长分布',
                '主题关键词', '定价策略对比', '价值分布',
                '时间趋势', '转化模式', '收入预测'
            ],
            specs=[
                [{"type": "pie"}, {"type": "pie"}, {"type": "bar"}],
                [{"type": "scatter"}, {"type": "histogram"}, {"type": "histogram"}],
                [{"type": "bar"}, {"type": "box"}, {"type": "histogram"}],
                [{"type": "scatter"}, {"type": "bar"}, {"type": "bar"}]
            ]
        )
        
        # 添加各种图表
        self._add_conversion_charts(fig, all_results)
        self._add_topic_charts(fig, all_results)
        self._add_pricing_charts(fig, all_results)
        self._add_trend_charts(fig, all_results)
        
        # 更新布局
        fig.update_layout(
            title_text="聊天数据分析综合仪表板",
            showlegend=True,
            height=1600,
            template=self.dashboard_config['theme']
        )
        
        # 保存为HTML文件
        if output_path:
            fig.write_html(output_path)
            logger.info(f"综合分析仪表板已保存到: {output_path}")
            
        return output_path
        
    def _add_conversion_charts(self, fig, results: Dict):
        """添加转化相关图表"""
        # 转化率概览
        if 'conversion_analysis' in results:
            conv_data = results['conversion_analysis']
            basic_stats = conv_data.get('basic_stats', {})
            conversion_rate = basic_stats.get('conversion_rate', 0)
            
            fig.add_trace(
                go.Pie(
                    labels=['转化', '未转化'],
                    values=[conversion_rate, 1 - conversion_rate],
                    name="转化率"
                ),
                row=1, col=1
            )
            
        # 按小时转化率
        if 'conversion_analysis' in results and 'time_patterns' in results['conversion_analysis']:
            time_data = results['conversion_analysis']['time_patterns']
            if 'hourly_conversion' in time_data:
                hourly_data = time_data['hourly_conversion']
                hours = list(range(24))
                conversion_rates = [hourly_data['mean'].get(hour, 0) for hour in hours]
                
                fig.add_trace(
                    go.Scatter(
                        x=hours,
                        y=conversion_rates,
                        mode='lines+markers',
                        name='按小时转化率'
                    ),
                    row=2, col=1
                )
                
    def _add_topic_charts(self, fig, results: Dict):
        """添加主题相关图表"""
        # 主题分布
        if 'topic_analysis' in results and 'topic_distribution' in results['topic_analysis']:
            topic_data = results['topic_analysis']['topic_distribution']
            topics = list(topic_data.keys())
            percentages = [topic_data[topic]['percentage'] for topic in topics]
            
            fig.add_trace(
                go.Pie(
                    labels=topics,
                    values=percentages,
                    name="主题分布"
                ),
                row=1, col=2
            )
            
    def _add_pricing_charts(self, fig, results: Dict):
        """添加定价相关图表"""
        # 定价策略对比
        if 'pricing_analysis' in results and 'pricing_recommendations' in results['pricing_analysis']:
            pricing_data = results['pricing_analysis']['pricing_recommendations']
            
            strategies = ['value_based', 'usage_based', 'conversion_based']
            strategy_prices = {strategy: [] for strategy in strategies}
            
            for conv_data in pricing_data.values():
                for strategy in strategies:
                    if strategy in conv_data['pricing']:
                        strategy_prices[strategy].append(conv_data['pricing'][strategy])
            
            for strategy, prices in strategy_prices.items():
                if prices:
                    fig.add_trace(
                        go.Box(
                            y=prices,
                            name=strategy
                        ),
                        row=3, col=2
                    )
                    
    def _add_trend_charts(self, fig, results: Dict):
        """添加趋势相关图表"""
        # 时间趋势
        if 'conversion_analysis' in results and 'time_patterns' in results['conversion_analysis']:
            time_data = results['conversion_analysis']['time_patterns']
            if 'daily_conversion' in time_data:
                daily_data = time_data['daily_conversion']
                days = ['周一', '周二', '周三', '周四', '周五', '周六', '周日']
                conversion_rates = [daily_data['mean'].get(day, 0) for day in range(7)]
                
                fig.add_trace(
                    go.Bar(
                        x=days,
                        y=conversion_rates,
                        name='按星期转化率'
                    ),
                    row=4, col=1
                )
                
    def create_streamlit_app(self, 
                           analysis_results: Dict,
                           app_path: str = None) -> str:
        """
        创建Streamlit应用
        
        Args:
            analysis_results: 分析结果
            app_path: 应用文件路径
            
        Returns:
            应用文件路径
        """
        app_code = f"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# 设置页面配置
st.set_page_config(
    page_title="聊天数据分析仪表板",
    page_icon="📊",
    layout="wide"
)

# 标题
st.title("📊 聊天数据分析仪表板")

# 侧边栏
st.sidebar.title("分析选项")
analysis_type = st.sidebar.selectbox(
    "选择分析类型",
    ["转化分析", "主题分析", "定价分析", "综合分析"]
)

# 根据选择显示不同内容
if analysis_type == "转化分析":
    st.header("转化分析")
    
    # 转化率概览
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("转化率概览")
        # 这里添加转化率图表
        
    with col2:
        st.subheader("按小时转化率")
        # 这里添加按小时转化率图表
        
elif analysis_type == "主题分析":
    st.header("主题分析")
    
    # 主题分布
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("主题分布")
        # 这里添加主题分布图表
        
    with col2:
        st.subheader("主题关键词")
        # 这里添加主题关键词图表
        
elif analysis_type == "定价分析":
    st.header("定价分析")
    
    # 定价策略对比
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("定价策略对比")
        # 这里添加定价策略对比图表
        
    with col2:
        st.subheader("价值分布")
        # 这里添加价值分布图表
        
else:  # 综合分析
    st.header("综合分析")
    
    # 显示所有分析结果
    st.subheader("分析概览")
    # 这里添加综合分析图表

# 底部信息
st.markdown("---")
st.markdown("**聊天数据分析系统** | 数据驱动决策支持")
"""
        
        if app_path:
            with open(app_path, 'w', encoding='utf-8') as f:
                f.write(app_code)
            logger.info(f"Streamlit应用已保存到: {app_path}")
            
        return app_path
