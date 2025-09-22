#!/usr/bin/env python3
"""
聊天数据分析系统启动脚本
"""
import sys
import os
from pathlib import Path

# 添加src目录到Python路径
sys.path.append(str(Path(__file__).parent / 'src'))

def main():
    """主函数"""
    print("=" * 60)
    print("🚀 聊天数据分析系统")
    print("=" * 60)
    
    try:
        # 导入主程序
        from main import ChatAnalysisPipeline
        
        # 创建分析流水线
        pipeline = ChatAnalysisPipeline()
        
        print("\n📊 开始分析流程...")
        
        # 运行完整分析
        results = pipeline.run_complete_analysis(output_dir='results')
        
        print("\n✅ 分析完成！")
        print("\n📁 输出文件:")
        print("  • 分析报告: results/reports/analysis_report.md")
        print("  • 交互式仪表板: results/dashboards/")
        print("  • 分析图表: results/charts/")
        print("  • 分析结果: results/analysis_results.json")
        
        print("\n🎯 主要发现:")
        if 'conversion_analysis' in results:
            conv_data = results['conversion_analysis']
            if 'basic_stats' in conv_data:
                basic_stats = conv_data['basic_stats']
                print(f"  • 总对话数: {basic_stats.get('total_conversations', 0):,}")
                print(f"  • 转化率: {basic_stats.get('conversion_rate', 0):.1%}")
        
        if 'topic_analysis' in results:
            topic_data = results['topic_analysis']
            if 'topics' in topic_data:
                print(f"  • 识别主题数: {len(topic_data['topics'])}")
        
        if 'pricing_analysis' in results:
            pricing_data = results['pricing_analysis']
            if 'pricing_recommendations' in pricing_data:
                recommendations = pricing_data['pricing_recommendations']
                if recommendations:
                    avg_price = sum(data['recommended_price'] for data in recommendations.values()) / len(recommendations)
                    print(f"  • 平均推荐价格: {avg_price:.2f} 元")
        
        print("\n💡 建议:")
        print("  • 查看交互式仪表板了解详细分析结果")
        print("  • 根据转化特征优化对话流程")
        print("  • 实施动态定价策略提高收入")
        
    except ImportError as e:
        print(f"❌ 导入错误: {e}")
        print("请确保已安装所有依赖: pip install -r requirements.txt")
        
    except Exception as e:
        print(f"❌ 分析失败: {e}")
        print("请检查数据格式和配置")
        
    finally:
        print("\n" + "=" * 60)
        print("感谢使用聊天数据分析系统！")
        print("=" * 60)

if __name__ == "__main__":
    main()
