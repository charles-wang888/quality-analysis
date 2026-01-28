"""
缺陷模式识别与分类器
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans, DBSCAN
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import jieba
from collections import Counter
import pickle
import os
from models.text_analyzer import text_analyzer
from config import QUALITY_ANALYSIS_CONFIG


class PatternClassifier:
    """缺陷模式识别与分类器"""
    
    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            max_features=2000,
            ngram_range=(1, 3),
            stop_words=None
        )
        self.classifier = RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            max_depth=10
        )
        self.clusterer = None
        self.patterns = {}
        self.is_trained = False
        self.model_path = "data/models/pattern_classifier.pkl"
        
        # 预定义的缺陷模式
        self.defect_patterns = self._load_defect_patterns()
    
    def _load_defect_patterns(self) -> Dict[str, Dict[str, Any]]:
        """加载预定义的缺陷模式"""
        return {
            "空指针异常": {
                "keywords": ["空指针", "null", "None", "空值", "未初始化"],
                "patterns": [r"null\s+pointer", r"空指针", r"未初始化"],
                "severity": "高",
                "category": "功能缺陷"
            },
            "内存泄漏": {
                "keywords": ["内存泄漏", "memory leak", "内存溢出", "OOM"],
                "patterns": [r"内存泄漏", r"memory\s+leak", r"OutOfMemory"],
                "severity": "高",
                "category": "性能问题"
            },
            "死锁": {
                "keywords": ["死锁", "deadlock", "锁等待", "阻塞"],
                "patterns": [r"死锁", r"deadlock", r"锁等待"],
                "severity": "严重",
                "category": "性能问题"
            },
            "SQL注入": {
                "keywords": ["SQL注入", "sql injection", "注入攻击"],
                "patterns": [r"SQL注入", r"sql\s+injection"],
                "severity": "严重",
                "category": "安全漏洞"
            },
            "XSS攻击": {
                "keywords": ["XSS", "跨站脚本", "脚本注入"],
                "patterns": [r"XSS", r"跨站脚本", r"script\s+injection"],
                "severity": "高",
                "category": "安全漏洞"
            },
            "并发问题": {
                "keywords": ["并发", "线程", "竞态条件", "race condition"],
                "patterns": [r"并发", r"线程", r"race\s+condition"],
                "severity": "中",
                "category": "功能缺陷"
            },
            "性能瓶颈": {
                "keywords": ["性能", "瓶颈", "慢查询", "优化"],
                "patterns": [r"性能", r"瓶颈", r"慢查询"],
                "severity": "中",
                "category": "性能问题"
            },
            "数据不一致": {
                "keywords": ["数据不一致", "数据同步", "事务", "一致性"],
                "patterns": [r"数据不一致", r"数据同步", r"事务"],
                "severity": "高",
                "category": "数据质量问题"
            },
            "响应超时": {
                "keywords": ["响应超时", "超时", "timeout", "等待时间", "响应慢"],
                "patterns": [r"响应超时", r"timeout", r"等待时间", r"响应慢"],
                "severity": "中",
                "category": "性能问题"
            },
            "数据库连接失败": {
                "keywords": ["数据库连接", "连接失败", "数据库", "连接", "失败"],
                "patterns": [r"数据库连接", r"连接失败", r"数据库.*失败"],
                "severity": "高",
                "category": "环境问题"
            },
            "界面响应缓慢": {
                "keywords": ["界面", "响应缓慢", "UI", "用户界面", "缓慢", "卡顿"],
                "patterns": [r"界面.*缓慢", r"UI.*缓慢", r"用户界面.*缓慢", r"响应缓慢"],
                "severity": "中",
                "category": "用户体验问题"
            },
            "API错误": {
                "keywords": ["API", "接口", "500错误", "错误", "返回错误"],
                "patterns": [r"API.*错误", r"接口.*错误", r"500错误", r"返回.*错误"],
                "severity": "高",
                "category": "功能缺陷"
            }
        }
    
    def extract_features(self, texts: List[str]) -> np.ndarray:
        """
        提取文本特征
        
        Args:
            texts: 文本列表
            
        Returns:
            特征矩阵
        """
        # 预处理文本
        processed_texts = []
        for text in texts:
            processed = text_analyzer.preprocess_text(text)
            if processed:
                processed_texts.append(processed)
            else:
                processed_texts.append("")
        
        # TF-IDF特征
        tfidf_features = self.vectorizer.fit_transform(processed_texts).toarray()
        
        # 添加模式匹配特征
        pattern_features = []
        for text in processed_texts:
            features = []
            for pattern_name, pattern_info in self.defect_patterns.items():
                # 关键词匹配
                keyword_score = sum(1 for keyword in pattern_info["keywords"] 
                                  if keyword.lower() in text.lower()) / len(pattern_info["keywords"])
                features.append(keyword_score)
                
                # 正则匹配
                import re
                regex_score = sum(1 for pattern in pattern_info["patterns"] 
                               if re.search(pattern, text, re.IGNORECASE)) / len(pattern_info["patterns"])
                features.append(regex_score)
            
            pattern_features.append(features)
        
        pattern_features = np.array(pattern_features)
        
        # 合并特征
        combined_features = np.hstack([tfidf_features, pattern_features])
        
        return combined_features
    
    def train_classifier(self, texts: List[str], labels: List[str]) -> Dict[str, Any]:
        """
        训练分类器
        
        Args:
            texts: 训练文本
            labels: 标签
            
        Returns:
            训练结果
        """
        if len(texts) != len(labels):
            raise ValueError("文本和标签数量不匹配")
        
        # 提取特征
        features = self.extract_features(texts)
        
        # 分割训练和测试集
        X_train, X_test, y_train, y_test = train_test_split(
            features, labels, test_size=0.2, random_state=42, stratify=labels
        )
        
        # 训练分类器
        self.classifier.fit(X_train, y_train)
        
        # 预测和评估
        y_pred = self.classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        # 保存模型
        self._save_model()
        
        self.is_trained = True
        
        return {
            "accuracy": accuracy,
            "classification_report": classification_report(y_test, y_pred, output_dict=True),
            "feature_importance": self._get_feature_importance()
        }
    
    def predict(self, texts: List[str]) -> List[Dict[str, Any]]:
        """
        预测文本类别
        
        Args:
            texts: 待预测文本列表
            
        Returns:
            预测结果列表
        """
        if not self.is_trained:
            # 如果没有训练，使用规则匹配
            return self._rule_based_classify(texts)
        
        # 提取特征
        features = self.extract_features(texts)
        
        # 预测
        predictions = self.classifier.predict(features)
        probabilities = self.classifier.predict_proba(features)
        
        results = []
        for i, (text, pred, prob) in enumerate(zip(texts, predictions, probabilities)):
            # 获取概率最高的几个类别
            top_indices = np.argsort(prob)[-3:][::-1]
            top_classes = [self.classifier.classes_[idx] for idx in top_indices]
            top_probs = [prob[idx] for idx in top_indices]
            
            results.append({
                "text": text,
                "predicted_class": pred,
                "confidence": max(prob),
                "top_classes": top_classes,
                "top_probabilities": top_probs,
                "all_probabilities": dict(zip(self.classifier.classes_, prob))
            })
        
        return results
    
    def _rule_based_classify(self, texts: List[str]) -> List[Dict[str, Any]]:
        """
        基于规则的分类（当模型未训练时使用）
        
        Args:
            texts: 待分类文本列表
            
        Returns:
            分类结果列表
        """
        results = []
        
        for text in texts:
            scores = {}
            for pattern_name, pattern_info in self.defect_patterns.items():
                score = 0
                text_lower = text.lower()
                
                # 关键词匹配
                for keyword in pattern_info["keywords"]:
                    if keyword.lower() in text_lower:
                        score += 1
                
                # 正则匹配
                import re
                for pattern in pattern_info["patterns"]:
                    if re.search(pattern, text_lower, re.IGNORECASE):
                        score += 2
                
                scores[pattern_name] = score
            
            # 找到最高分的模式
            if scores and max(scores.values()) > 0:
                best_pattern = max(scores, key=scores.get)
                # 调整置信度计算，使其更合理
                max_possible_score = len(self.defect_patterns[best_pattern]["keywords"]) + len(self.defect_patterns[best_pattern]["patterns"]) * 2
                confidence = min(scores[best_pattern] / max_possible_score, 1.0)
            else:
                best_pattern = "未知模式"
                confidence = 0.0
            
            results.append({
                "text": text,
                "predicted_class": best_pattern,
                "confidence": confidence,
                "pattern_info": self.defect_patterns.get(best_pattern, {}),
                "all_scores": scores
            })
        
        return results
    
    def cluster_patterns(self, texts: List[str], n_clusters: int = 5) -> Dict[str, Any]:
        """
        聚类分析模式
        
        Args:
            texts: 文本列表
            n_clusters: 聚类数量
            
        Returns:
            聚类结果
        """
        if len(texts) < n_clusters:
            return {"error": "文本数量不足以进行聚类"}
        
        # 提取特征
        features = self.extract_features(texts)
        
        # 使用KMeans聚类
        self.clusterer = KMeans(n_clusters=n_clusters, random_state=42)
        cluster_labels = self.clusterer.fit_predict(features)
        
        # 分析每个聚类
        cluster_analysis = {}
        for i in range(n_clusters):
            cluster_texts = [texts[j] for j in range(len(texts)) if cluster_labels[j] == i]
            
            # 提取聚类中的关键词
            all_text = " ".join(cluster_texts)
            keywords = text_analyzer.extract_keywords(all_text, top_k=10)
            
            cluster_analysis[f"cluster_{i}"] = {
                "size": len(cluster_texts),
                "texts": cluster_texts,
                "keywords": [{"word": word, "score": score} for word, score in keywords],
                "representative_texts": cluster_texts[:3]  # 前3个作为代表
            }
        
        return {
            "n_clusters": n_clusters,
            "cluster_labels": cluster_labels.tolist(),
            "cluster_analysis": cluster_analysis,
            "silhouette_score": self._calculate_silhouette_score(features, cluster_labels)
        }
    
    def _calculate_silhouette_score(self, features: np.ndarray, labels: np.ndarray) -> float:
        """计算轮廓系数"""
        try:
            from sklearn.metrics import silhouette_score
            return silhouette_score(features, labels)
        except:
            return 0.0
    
    def _get_feature_importance(self) -> List[Tuple[str, float]]:
        """获取特征重要性"""
        if not self.is_trained:
            return []
        
        # 获取特征名称
        feature_names = list(self.vectorizer.get_feature_names_out())
        pattern_names = []
        for pattern_name in self.defect_patterns.keys():
            pattern_names.extend([f"{pattern_name}_keyword", f"{pattern_name}_regex"])
        
        all_feature_names = feature_names + pattern_names
        
        # 获取重要性分数
        importances = self.classifier.feature_importances_
        
        # 组合并排序
        feature_importance = list(zip(all_feature_names, importances))
        feature_importance.sort(key=lambda x: x[1], reverse=True)
        
        return feature_importance[:20]  # 返回前20个最重要的特征
    
    def _save_model(self):
        """保存模型"""
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        
        model_data = {
            "vectorizer": self.vectorizer,
            "classifier": self.classifier,
            "clusterer": self.clusterer,
            "is_trained": self.is_trained,
            "defect_patterns": self.defect_patterns
        }
        
        with open(self.model_path, 'wb') as f:
            pickle.dump(model_data, f)
    
    def load_model(self):
        """加载模型"""
        if os.path.exists(self.model_path):
            with open(self.model_path, 'rb') as f:
                model_data = pickle.load(f)
            
            self.vectorizer = model_data["vectorizer"]
            self.classifier = model_data["classifier"]
            self.clusterer = model_data["clusterer"]
            self.is_trained = model_data["is_trained"]
            self.defect_patterns = model_data["defect_patterns"]
    
    def get_pattern_statistics(self, texts: List[str]) -> Dict[str, Any]:
        """
        获取模式统计信息
        
        Args:
            texts: 文本列表
            
        Returns:
            统计信息
        """
        # 使用规则匹配统计
        pattern_counts = Counter()
        severity_counts = Counter()
        category_counts = Counter()
        
        for text in texts:
            best_pattern = None
            best_score = 0
            
            for pattern_name, pattern_info in self.defect_patterns.items():
                score = 0
                text_lower = text.lower()
                
                # 关键词匹配
                for keyword in pattern_info["keywords"]:
                    if keyword.lower() in text_lower:
                        score += 1
                
                # 正则匹配
                import re
                for pattern in pattern_info["patterns"]:
                    if re.search(pattern, text_lower, re.IGNORECASE):
                        score += 2
                
                if score > best_score:
                    best_score = score
                    best_pattern = pattern_name
            
            if best_pattern and best_score > 0:
                pattern_counts[best_pattern] += 1
                pattern_info = self.defect_patterns[best_pattern]
                severity_counts[pattern_info["severity"]] += 1
                category_counts[pattern_info["category"]] += 1
        
        return {
            "total_texts": len(texts),
            "pattern_distribution": dict(pattern_counts),
            "severity_distribution": dict(severity_counts),
            "category_distribution": dict(category_counts),
            "most_common_patterns": pattern_counts.most_common(5),
            "most_common_severities": severity_counts.most_common(),
            "most_common_categories": category_counts.most_common()
        }


# 创建全局模式分类器实例
pattern_classifier = PatternClassifier()
