"""
数据加载模块
"""
import pandas as pd
import json
from pathlib import Path
from typing import Dict, List, Optional, Union
import logging

logger = logging.getLogger(__name__)

class DataLoader:
    """数据加载器"""
    
    def __init__(self, data_dir: Union[str, Path]):
        self.data_dir = Path(data_dir)
        
    def load_chat_data(self, file_path: Union[str, Path]) -> pd.DataFrame:
        """
        加载聊天数据
        
        Args:
            file_path: 数据文件路径
            
        Returns:
            聊天数据DataFrame
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"数据文件不存在: {file_path}")
            
        try:
            if file_path.suffix == '.csv':
                df = pd.read_csv(file_path)
            elif file_path.suffix == '.json':
                df = pd.read_json(file_path)
            elif file_path.suffix == '.xlsx':
                df = pd.read_excel(file_path)
            else:
                raise ValueError(f"不支持的文件格式: {file_path.suffix}")
                
            logger.info(f"成功加载数据，共 {len(df)} 条记录")
            return df
            
        except Exception as e:
            logger.error(f"加载数据失败: {e}")
            raise
            
    def load_sample_data(self) -> pd.DataFrame:
        """
        加载示例数据（用于测试）
        
        Returns:
            示例聊天数据
        """
        sample_data = {
            'conversation_id': ['conv_001', 'conv_002', 'conv_003'],
            'user_id': ['user_001', 'user_002', 'user_003'],
            'guide_id': ['guide_001', 'guide_002', 'guide_003'],
            'message_content': [
                '你好，我想咨询一下东京的旅游路线',
                '请问富士山一日游的价格是多少？',
                '谢谢你的建议，我考虑一下'
            ],
            'message_type': ['user', 'guide', 'user'],
            'timestamp': ['2024-01-01 10:00:00', '2024-01-01 10:05:00', '2024-01-01 10:10:00'],
            'is_converted': [True, False, True]
        }
        
        return pd.DataFrame(sample_data)
        
    def validate_data_structure(self, df: pd.DataFrame) -> bool:
        """
        验证数据结构
        
        Args:
            df: 数据DataFrame
            
        Returns:
            是否通过验证
        """
        required_columns = [
            'conversation_id', 'user_id', 'guide_id', 
            'message_content', 'message_type', 'timestamp'
        ]
        
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            logger.error(f"缺少必要列: {missing_columns}")
            return False
            
        return True
