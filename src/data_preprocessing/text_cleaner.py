"""
文本清洗模块
"""
import re
import jieba
import pandas as pd
from typing import List, Dict, Optional
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

class TextCleaner:
    """文本清洗器"""
    
    def __init__(self, stopwords_file: Optional[str] = None):
        self.stopwords = set()
        if stopwords_file and Path(stopwords_file).exists():
            self.load_stopwords(stopwords_file)
        else:
            self.load_default_stopwords()
            
    def load_stopwords(self, file_path: str):
        """加载停用词"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                self.stopwords = set(line.strip() for line in f)
            logger.info(f"加载停用词: {len(self.stopwords)} 个")
        except Exception as e:
            logger.warning(f"加载停用词失败: {e}")
            self.load_default_stopwords()
            
    def load_default_stopwords(self):
        """加载默认停用词"""
        default_stopwords = {
            '的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都', '一', '一个',
            '上', '也', '很', '到', '说', '要', '去', '你', '会', '着', '没有', '看', '好',
            '自己', '这', '那', '他', '她', '它', '们', '我们', '你们', '他们', '什么',
            '怎么', '为什么', '哪里', '什么时候', '多少', '几个', '一些', '很多',
            '非常', '特别', '比较', '还是', '或者', '但是', '然后', '所以', '因为',
            '如果', '虽然', '不过', '而且', '并且', '另外', '此外', '总之', '最后'
        }
        self.stopwords = default_stopwords
        
    def clean_text(self, text: str) -> str:
        """
        清洗单个文本
        
        Args:
            text: 原始文本
            
        Returns:
            清洗后的文本
        """
        if not isinstance(text, str):
            return ""
            
        # 移除特殊字符和数字
        text = re.sub(r'[^\u4e00-\u9fff\w\s]', '', text)
        
        # 移除多余空格
        text = re.sub(r'\s+', ' ', text)
        
        # 移除首尾空格
        text = text.strip()
        
        return text
        
    def segment_text(self, text: str) -> List[str]:
        """
        中文分词
        
        Args:
            text: 输入文本
            
        Returns:
            分词结果列表
        """
        if not text:
            return []
            
        # 使用jieba分词
        words = jieba.lcut(text)
        
        # 过滤停用词和单字符
        words = [word for word in words 
                if word not in self.stopwords 
                and len(word) > 1 
                and word.strip()]
                
        return words
        
    def process_dataframe(self, df: pd.DataFrame, 
                         text_column: str = 'message_content',
                         min_length: int = 5,
                         max_length: int = 500) -> pd.DataFrame:
        """
        处理整个DataFrame
        
        Args:
            df: 原始数据
            text_column: 文本列名
            min_length: 最小文本长度
            max_length: 最大文本长度
            
        Returns:
            处理后的数据
        """
        df_processed = df.copy()
        
        # 清洗文本
        df_processed[f'{text_column}_cleaned'] = df_processed[text_column].apply(
            self.clean_text
        )
        
        # 分词
        df_processed['words'] = df_processed[f'{text_column}_cleaned'].apply(
            self.segment_text
        )
        
        # 过滤长度
        df_processed['text_length'] = df_processed['words'].apply(len)
        df_processed = df_processed[
            (df_processed['text_length'] >= min_length) & 
            (df_processed['text_length'] <= max_length)
        ]
        
        logger.info(f"文本处理完成，保留 {len(df_processed)} 条记录")
        
        return df_processed
        
    def anonymize_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        数据脱敏
        
        Args:
            df: 原始数据
            
        Returns:
            脱敏后的数据
        """
        df_anonymized = df.copy()
        
        # 脱敏用户ID和导游ID
        if 'user_id' in df_anonymized.columns:
            df_anonymized['user_id'] = df_anonymized['user_id'].apply(
                lambda x: f"user_{hash(str(x)) % 10000:04d}"
            )
            
        if 'guide_id' in df_anonymized.columns:
            df_anonymized['guide_id'] = df_anonymized['guide_id'].apply(
                lambda x: f"guide_{hash(str(x)) % 10000:04d}"
            )
            
        # 脱敏对话ID
        if 'conversation_id' in df_anonymized.columns:
            df_anonymized['conversation_id'] = df_anonymized['conversation_id'].apply(
                lambda x: f"conv_{hash(str(x)) % 10000:04d}"
            )
            
        logger.info("数据脱敏完成")
        
        return df_anonymized
