"""
报告生成模块
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional
import logging
from pathlib import Path
from datetime import datetime
import json

logger = logging.getLogger(__name__)

class ReportGenerator:
    """报告生成器"""
    
    def __init__(self):
        self.report_template = {
            'title': '聊天数据分析报告',
            'sections': [
                'executive_summary',
                'data_overview',
                'conversion_analysis',
                'topic_analysis',
                'pricing_analysis',
                'recommendations'
            ]
        }
        
    def generate_comprehensive_report(self, 
                                    analysis_results: Dict,
                                    output_path: str = None) -> str:
        """
        生成综合分析报告
        
        Args:
            analysis_results: 分析结果
            output_path: 输出路径
            
        Returns:
            报告文件路径
        """
        report_content = self._create_report_content(analysis_results)
        
        if output_path:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            # 保存为Markdown文件
            md_path = output_path.with_suffix('.md')
            with open(md_path, 'w', encoding='utf-8') as f:
                f.write(report_content)
                
            # 保存为JSON文件
            json_path = output_path.with_suffix('.json')
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(analysis_results, f, ensure_ascii=False, indent=2)
                
            logger.info(f"分析报告已保存到: {md_path}")
            logger.info(f"分析数据已保存到: {json_path}")
            
        return str(output_path)
        
    def _create_report_content(self, analysis_results: Dict) -> str:
        """创建报告内容"""
        current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        report = f"""# 聊天数据分析报告

**生成时间**: {current_time}

---

## 执行摘要

本报告基于日本旅游地陪服务平台的聊天数据，通过文本挖掘、主题建模和转化分析，为平台的付费聊天定价提供数据支撑。

### 主要发现

"""
        
        # 添加执行摘要
        report += self._add_executive_summary(analysis_results)
        
        # 添加数据概览
        report += self._add_data_overview(analysis_results)
        
        # 添加转化分析
        report += self._add_conversion_analysis(analysis_results)
        
        # 添加主题分析
        report += self._add_topic_analysis(analysis_results)
        
        # 添加定价分析
        report += self._add_pricing_analysis(analysis_results)
        
        # 添加建议
        report += self._add_recommendations(analysis_results)
        
        return report
        
    def _add_executive_summary(self, results: Dict) -> str:
        """添加执行摘要"""
        summary = """
### 关键指标

"""
        
        # 转化率
        if 'conversion_analysis' in results and 'basic_stats' in results['conversion_analysis']:
            basic_stats = results['conversion_analysis']['basic_stats']
            conversion_rate = basic_stats.get('conversion_rate', 0)
            total_conversations = basic_stats.get('total_conversations', 0)
            
            summary += f"""
- **总对话数**: {total_conversations:,}
- **转化率**: {conversion_rate:.1%}
- **转化对话数**: {int(total_conversations * conversion_rate):,}

"""
            
        # 主题分布
        if 'topic_analysis' in results and 'topic_distribution' in results['topic_analysis']:
            topic_data = results['topic_analysis']['topic_distribution']
            top_topics = sorted(topic_data.items(), key=lambda x: x[1]['percentage'], reverse=True)[:3]
            
            summary += "### 主要主题分布\n\n"
            for topic, data in top_topics:
                summary += f"- **{topic}**: {data['percentage']:.1f}%\n"
            summary += "\n"
            
        # 定价建议
        if 'pricing_analysis' in results and 'pricing_recommendations' in results['pricing_analysis']:
            pricing_data = results['pricing_analysis']['pricing_recommendations']
            if pricing_data:
                avg_price = np.mean([data['recommended_price'] for data in pricing_data.values()])
                summary += f"### 定价建议\n\n- **平均推荐价格**: {avg_price:.2f}元\n\n"
                
        return summary
        
    def _add_data_overview(self, results: Dict) -> str:
        """添加数据概览"""
        overview = """
## 数据概览

### 数据质量

"""
        
        # 数据质量指标
        if 'data_quality' in results:
            quality_data = results['data_quality']
            overview += f"""
- **数据质量分数**: {quality_data.get('quality_score', 0):.1f}/100
- **缺失值比例**: {quality_data.get('missing_ratio', 0):.1%}
- **重复记录数**: {quality_data.get('duplicates', 0):,}

"""
            
        # 数据统计
        if 'conversion_analysis' in results and 'conversation_data' in results['conversion_analysis']:
            conv_df = results['conversion_analysis']['conversation_data']
            
            overview += f"""
### 对话统计

- **平均消息数**: {conv_df['message_count'].mean():.1f}
- **平均对话时长**: {conv_df.get('conversation_duration_minutes', pd.Series([0])).mean():.1f} 分钟
- **用户消息占比**: {(conv_df['user_message_count'] / conv_df['message_count']).mean():.1%}

"""
            
        return overview
        
    def _add_conversion_analysis(self, results: Dict) -> str:
        """添加转化分析"""
        analysis = """
## 转化分析

### 转化模式

"""
        
        if 'conversion_analysis' in results:
            conv_analysis = results['conversion_analysis']
            
            # 基本统计
            if 'basic_stats' in conv_analysis:
                basic_stats = conv_analysis['basic_stats']
                analysis += f"""
- **总对话数**: {basic_stats.get('total_conversations', 0):,}
- **转化对话数**: {basic_stats.get('converted_conversations', 0):,}
- **转化率**: {basic_stats.get('conversion_rate', 0):.1%}

"""
                
            # 特征分析
            if 'conversion_features' in conv_analysis:
                feature_data = conv_analysis['conversion_features']
                significant_features = [
                    (feature, data) for feature, data in feature_data.items()
                    if abs(data.get('difference', 0)) > 0.1
                ]
                
                if significant_features:
                    analysis += "### 关键转化特征\n\n"
                    for feature, data in significant_features[:5]:
                        difference = data.get('difference', 0)
                        effect_size = data.get('effect_size', 0)
                        analysis += f"- **{feature}**: 差异 {difference:.3f} (效应大小: {effect_size:.3f})\n"
                    analysis += "\n"
                    
        return analysis
        
    def _add_topic_analysis(self, results: Dict) -> str:
        """添加主题分析"""
        analysis = """
## 主题分析

### 主题分布

"""
        
        if 'topic_analysis' in results and 'topic_distribution' in results['topic_analysis']:
            topic_data = results['topic_analysis']['topic_distribution']
            
            # 按百分比排序
            sorted_topics = sorted(topic_data.items(), key=lambda x: x[1]['percentage'], reverse=True)
            
            analysis += "| 主题 | 占比 | 文档数 | 平均概率 |\n"
            analysis += "|------|------|--------|----------|\n"
            
            for topic, data in sorted_topics:
                analysis += f"| {topic} | {data['percentage']:.1f}% | {data['count']:,} | {data['avg_probability']:.3f} |\n"
                
            analysis += "\n"
            
        # 主题关键词
        if 'topic_analysis' in results and 'topics' in results['topic_analysis']:
            topics = results['topic_analysis']['topics']
            
            analysis += "### 主题关键词\n\n"
            for i, topic in enumerate(topics[:5]):  # 前5个主题
                analysis += f"**主题 {i}**:\n"
                for word, weight in topic[:10]:  # 前10个关键词
                    analysis += f"- {word} ({weight:.3f})\n"
                analysis += "\n"
                
        return analysis
        
    def _add_pricing_analysis(self, results: Dict) -> str:
        """添加定价分析"""
        analysis = """
## 定价分析

### 定价策略对比

"""
        
        if 'pricing_analysis' in results:
            pricing_data = results['pricing_analysis']
            
            # 定价建议
            if 'pricing_recommendations' in pricing_data:
                recommendations = pricing_data['pricing_recommendations']
                
                # 计算各策略的平均价格
                strategies = ['value_based', 'usage_based', 'conversion_based']
                strategy_prices = {}
                
                for strategy in strategies:
                    prices = [data['pricing'][strategy] for data in recommendations.values() 
                            if strategy in data['pricing']]
                    if prices:
                        strategy_prices[strategy] = {
                            'mean': np.mean(prices),
                            'std': np.std(prices),
                            'min': np.min(prices),
                            'max': np.max(prices)
                        }
                        
                if strategy_prices:
                    analysis += "| 策略 | 平均价格 | 标准差 | 最低价 | 最高价 |\n"
                    analysis += "|------|----------|--------|--------|--------|\n"
                    
                    for strategy, stats in strategy_prices.items():
                        analysis += f"| {strategy} | {stats['mean']:.2f} | {stats['std']:.2f} | {stats['min']:.2f} | {stats['max']:.2f} |\n"
                        
                    analysis += "\n"
                    
            # 收入预测
            if 'revenue_analysis' in pricing_data:
                revenue_data = pricing_data['revenue_analysis']
                
                analysis += "### 收入预测\n\n"
                analysis += "| 策略 | 总收入 | 转化收入 | 平均收入/对话 |\n"
                analysis += "|------|--------|----------|---------------|\n"
                
                for strategy, data in revenue_data.items():
                    analysis += f"| {strategy} | {data['total_revenue']:.2f} | {data['conversion_revenue']:.2f} | {data['revenue_per_conversation']:.2f} |\n"
                    
                analysis += "\n"
                
        return analysis
        
    def _add_recommendations(self, results: Dict) -> str:
        """添加建议"""
        recommendations = """
## 建议与行动计划

### 定价策略建议

基于分析结果，建议采用以下定价策略：

1. **分层定价模式**
   - 基础服务：按消息数量计费
   - 增值服务：按对话价值计费
   - 高端服务：按转化概率计费

2. **动态定价机制**
   - 根据对话主题调整价格
   - 考虑时间因素（高峰时段溢价）
   - 基于用户行为模式个性化定价

### 产品优化建议

1. **提升转化率**
   - 重点关注高转化主题的对话质量
   - 优化对话流程，减少无效交流
   - 提供个性化推荐服务

2. **用户体验优化**
   - 根据主题分布优化界面设计
   - 提供智能对话建议
   - 建立用户画像系统

### 数据驱动决策

1. **持续监控指标**
   - 转化率趋势
   - 主题分布变化
   - 定价策略效果

2. **A/B测试建议**
   - 测试不同定价策略
   - 验证主题分类准确性
   - 优化对话引导流程

### 技术实现建议

1. **实时分析系统**
   - 建立实时主题识别
   - 动态定价计算引擎
   - 用户行为预测模型

2. **数据质量提升**
   - 完善数据收集机制
   - 建立数据质量监控
   - 定期数据清洗和更新

---

**报告生成时间**: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

**分析工具**: 聊天数据分析系统 v1.0
"""
        
        return recommendations
        
    def generate_summary_statistics(self, results: Dict) -> Dict:
        """生成摘要统计"""
        summary = {
            'generated_at': datetime.now().isoformat(),
            'total_metrics': 0,
            'key_findings': []
        }
        
        # 转化率
        if 'conversion_analysis' in results:
            conv_data = results['conversion_analysis']
            if 'basic_stats' in conv_data:
                basic_stats = conv_data['basic_stats']
                summary['key_findings'].append({
                    'metric': 'conversion_rate',
                    'value': basic_stats.get('conversion_rate', 0),
                    'description': '整体转化率'
                })
                
        # 主题数量
        if 'topic_analysis' in results:
            topic_data = results['topic_analysis']
            if 'topic_distribution' in topic_data:
                topic_count = len(topic_data['topic_distribution'])
                summary['key_findings'].append({
                    'metric': 'topic_count',
                    'value': topic_count,
                    'description': '识别主题数量'
                })
                
        # 定价建议
        if 'pricing_analysis' in results:
            pricing_data = results['pricing_analysis']
            if 'pricing_recommendations' in pricing_data:
                recommendations = pricing_data['pricing_recommendations']
                avg_price = np.mean([data['recommended_price'] for data in recommendations.values()])
                summary['key_findings'].append({
                    'metric': 'average_price',
                    'value': avg_price,
                    'description': '平均推荐价格'
                })
                
        summary['total_metrics'] = len(summary['key_findings'])
        
        return summary
