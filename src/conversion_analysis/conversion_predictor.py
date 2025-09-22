"""
转化预测模块
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns

logger = logging.getLogger(__name__)

class ConversionPredictor:
    """转化预测器"""
    
    def __init__(self, 
                 test_size: float = 0.2,
                 random_state: int = 42,
                 cv_folds: int = 5):
        """
        初始化转化预测器
        
        Args:
            test_size: 测试集比例
            random_state: 随机种子
            cv_folds: 交叉验证折数
        """
        self.test_size = test_size
        self.random_state = random_state
        self.cv_folds = cv_folds
        
        self.models = {
            'random_forest': RandomForestClassifier(random_state=random_state),
            'gradient_boosting': GradientBoostingClassifier(random_state=random_state),
            'logistic_regression': LogisticRegression(random_state=random_state),
            'svm': SVC(random_state=random_state, probability=True)
        }
        
        self.scaler = StandardScaler()
        self.best_model = None
        self.feature_importance = None
        self.prediction_results = {}
        
    def prepare_features(self, 
                        df: pd.DataFrame,
                        feature_columns: List[str] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        准备特征数据
        
        Args:
            df: 聊天数据
            feature_columns: 特征列名列表
            
        Returns:
            (特征矩阵, 目标变量)
        """
        if feature_columns is None:
            # 自动选择数值型特征
            numeric_columns = df.select_dtypes(include=[np.number]).columns
            feature_columns = [col for col in numeric_columns 
                             if col not in ['conversation_id', 'is_converted']]
        
        # 提取特征
        X = df[feature_columns].fillna(0)
        y = df['is_converted'] if 'is_converted' in df.columns else None
        
        # 标准化特征
        X_scaled = self.scaler.fit_transform(X)
        
        logger.info(f"特征准备完成，特征维度: {X_scaled.shape}")
        
        return X_scaled, y
        
    def train_models(self, 
                    X: np.ndarray, 
                    y: np.ndarray,
                    feature_names: List[str] = None) -> Dict:
        """
        训练多个模型
        
        Args:
            X: 特征矩阵
            y: 目标变量
            feature_names: 特征名称列表
            
        Returns:
            训练结果字典
        """
        # 分割数据
        if len(X) < 4:  # 数据量太小，跳过训练
            logger.warning("数据量太小，跳过模型训练")
            return {
                'models': {},
                'feature_importance': {},
                'model_comparison': {}
            }
            
        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=self.test_size, random_state=self.random_state, stratify=y
            )
        except ValueError:
            # 如果stratify失败（数据量太小），不使用stratify
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=self.test_size, random_state=self.random_state
            )
        
        # 训练和评估模型
        model_results = {}
        
        for model_name, model in self.models.items():
            logger.info(f"训练模型: {model_name}")
            
            # 训练模型
            model.fit(X_train, y_train)
            
            # 预测
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
            
            # 交叉验证
            cv_scores = cross_val_score(model, X_train, y_train, cv=self.cv_folds, scoring='roc_auc')
            
            # 计算指标
            auc_score = roc_auc_score(y_test, y_pred_proba) if y_pred_proba is not None else 0
            
            model_results[model_name] = {
                'model': model,
                'accuracy': model.score(X_test, y_test),
                'auc_score': auc_score,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'classification_report': classification_report(y_test, y_pred),
                'confusion_matrix': confusion_matrix(y_test, y_pred),
                'y_test': y_test,
                'y_pred': y_pred,
                'y_pred_proba': y_pred_proba
            }
            
        # 选择最佳模型
        best_model_name = max(model_results.keys(), 
                            key=lambda x: model_results[x]['auc_score'])
        self.best_model = model_results[best_model_name]['model']
        
        # 计算特征重要性
        if hasattr(self.best_model, 'feature_importances_'):
            self.feature_importance = dict(zip(feature_names, self.best_model.feature_importances_))
        elif hasattr(self.best_model, 'coef_'):
            self.feature_importance = dict(zip(feature_names, abs(self.best_model.coef_[0])))
            
        self.prediction_results = model_results
        
        logger.info(f"模型训练完成，最佳模型: {best_model_name}")
        
        return model_results
        
    def optimize_hyperparameters(self, 
                               X: np.ndarray, 
                               y: np.ndarray,
                               model_name: str = 'random_forest') -> Dict:
        """
        优化超参数
        
        Args:
            X: 特征矩阵
            y: 目标变量
            model_name: 模型名称
            
        Returns:
            优化结果
        """
        if model_name not in self.models:
            raise ValueError(f"未知模型: {model_name}")
            
        # 定义参数网格
        param_grids = {
            'random_forest': {
                'n_estimators': [100, 200, 300],
                'max_depth': [10, 20, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            },
            'gradient_boosting': {
                'n_estimators': [100, 200, 300],
                'learning_rate': [0.01, 0.1, 0.2],
                'max_depth': [3, 5, 7],
                'subsample': [0.8, 0.9, 1.0]
            },
            'logistic_regression': {
                'C': [0.1, 1, 10, 100],
                'penalty': ['l1', 'l2'],
                'solver': ['liblinear', 'saga']
            },
            'svm': {
                'C': [0.1, 1, 10, 100],
                'gamma': ['scale', 'auto', 0.001, 0.01, 0.1],
                'kernel': ['rbf', 'linear']
            }
        }
        
        if model_name not in param_grids:
            logger.warning(f"未找到模型 {model_name} 的参数网格")
            return {}
            
        # 网格搜索
        grid_search = GridSearchCV(
            self.models[model_name],
            param_grids[model_name],
            cv=self.cv_folds,
            scoring='roc_auc',
            n_jobs=-1
        )
        
        grid_search.fit(X, y)
        
        # 更新最佳模型
        self.models[model_name] = grid_search.best_estimator_
        
        logger.info(f"超参数优化完成，最佳参数: {grid_search.best_params_}")
        
        return {
            'best_params': grid_search.best_params_,
            'best_score': grid_search.best_score_,
            'cv_results': grid_search.cv_results_
        }
        
    def predict_conversion_probability(self, 
                                      X: np.ndarray) -> np.ndarray:
        """
        预测转化概率
        
        Args:
            X: 特征矩阵
            
        Returns:
            转化概率数组
        """
        if self.best_model is None:
            raise ValueError("模型尚未训练")
            
        if hasattr(self.best_model, 'predict_proba'):
            probabilities = self.best_model.predict_proba(X)[:, 1]
        else:
            # 对于没有predict_proba的模型，使用决策函数
            if hasattr(self.best_model, 'decision_function'):
                decision_scores = self.best_model.decision_function(X)
                # 将决策分数转换为概率（简单方法）
                probabilities = 1 / (1 + np.exp(-decision_scores))
            else:
                probabilities = self.best_model.predict(X)
                
        return probabilities
        
    def analyze_feature_importance(self, 
                                  top_k: int = 20) -> Dict:
        """
        分析特征重要性
        
        Args:
            top_k: 返回前k个重要特征
            
        Returns:
            特征重要性分析结果
        """
        if self.feature_importance is None:
            logger.warning("特征重要性不可用")
            return {}
            
        # 按重要性排序
        sorted_features = sorted(self.feature_importance.items(), 
                               key=lambda x: x[1], reverse=True)
        
        top_features = sorted_features[:top_k]
        
        return {
            'top_features': top_features,
            'feature_importance': self.feature_importance
        }
        
    def plot_model_performance(self, 
                             model_results: Dict,
                             output_dir: str = None) -> Dict[str, str]:
        """
        绘制模型性能图表
        
        Args:
            model_results: 模型结果
            output_dir: 输出目录
            
        Returns:
            输出文件路径字典
        """
        output_paths = {}
        
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # 1. 模型性能对比
            self._plot_model_comparison(model_results, output_dir)
            output_paths['model_comparison'] = str(output_dir / 'model_comparison.png')
            
            # 2. ROC曲线
            self._plot_roc_curves(model_results, output_dir)
            output_paths['roc_curves'] = str(output_dir / 'roc_curves.png')
            
            # 3. 特征重要性
            if self.feature_importance:
                self._plot_feature_importance(output_dir)
                output_paths['feature_importance'] = str(output_dir / 'feature_importance.png')
                
        return output_paths
        
    def _plot_model_comparison(self, model_results: Dict, output_dir: Path):
        """绘制模型性能对比图"""
        model_names = list(model_results.keys())
        auc_scores = [model_results[name]['auc_score'] for name in model_names]
        cv_means = [model_results[name]['cv_mean'] for name in model_names]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # AUC分数对比
        ax1.bar(model_names, auc_scores, color='skyblue', alpha=0.7)
        ax1.set_title('Model AUC Scores')
        ax1.set_ylabel('AUC Score')
        ax1.tick_params(axis='x', rotation=45)
        
        # 交叉验证分数对比
        ax2.bar(model_names, cv_means, color='lightcoral', alpha=0.7)
        ax2.set_title('Cross-Validation Scores')
        ax2.set_ylabel('CV Score')
        ax2.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig(output_dir / 'model_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        
    def _plot_roc_curves(self, model_results: Dict, output_dir: Path):
        """绘制ROC曲线"""
        plt.figure(figsize=(10, 8))
        
        for model_name, results in model_results.items():
            if results['y_pred_proba'] is not None:
                fpr, tpr, _ = roc_curve(results['y_test'], results['y_pred_proba'])
                auc_score = results['auc_score']
                
                plt.plot(fpr, tpr, label=f'{model_name} (AUC = {auc_score:.3f})')
                
        plt.plot([0, 1], [0, 1], 'k--', label='Random')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves Comparison')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_dir / 'roc_curves.png', dpi=300, bbox_inches='tight')
        plt.close()
        
    def _plot_feature_importance(self, output_dir: Path):
        """绘制特征重要性图"""
        if not self.feature_importance:
            return
            
        # 获取前20个重要特征
        top_features = sorted(self.feature_importance.items(), 
                            key=lambda x: x[1], reverse=True)[:20]
        
        features, importance = zip(*top_features)
        
        plt.figure(figsize=(12, 8))
        plt.barh(range(len(features)), importance, color='lightblue', alpha=0.7)
        plt.yticks(range(len(features)), features)
        plt.xlabel('Feature Importance')
        plt.title('Top 20 Feature Importance')
        plt.gca().invert_yaxis()
        
        plt.tight_layout()
        plt.savefig(output_dir / 'feature_importance.png', dpi=300, bbox_inches='tight')
        plt.close()
        
    def get_prediction_insights(self, 
                              X: np.ndarray,
                              feature_names: List[str] = None) -> Dict:
        """
        获取预测洞察
        
        Args:
            X: 特征矩阵
            feature_names: 特征名称列表
            
        Returns:
            预测洞察结果
        """
        if self.best_model is None:
            raise ValueError("模型尚未训练")
            
        # 预测概率
        probabilities = self.predict_conversion_probability(X)
        
        # 分析高转化概率的样本
        high_prob_indices = np.where(probabilities > 0.7)[0]
        low_prob_indices = np.where(probabilities < 0.3)[0]
        
        insights = {
            'total_samples': len(probabilities),
            'high_probability_samples': len(high_prob_indices),
            'low_probability_samples': len(low_prob_indices),
            'average_probability': np.mean(probabilities),
            'probability_std': np.std(probabilities)
        }
        
        # 分析高概率样本的特征
        if len(high_prob_indices) > 0 and feature_names:
            high_prob_features = X[high_prob_indices]
            feature_means = np.mean(high_prob_features, axis=0)
            
            insights['high_probability_features'] = dict(zip(feature_names, feature_means))
            
        return insights
