"""
文本分析器 - 质量问题文本挖掘和分析
"""
import jieba
import re
from typing import Dict, List, Any, Tuple
from collections import Counter
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from models.llm_client import llm_client
from config import TEXT_ANALYSIS_CONFIG, QUALITY_ANALYSIS_CONFIG


class TextAnalyzer:
    """文本分析器类，用于质量问题文本挖掘和分析"""
    
    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            max_features=1000,
            stop_words=None,
            ngram_range=(1, 2)
        )
        self.keywords_patterns = self._load_keywords_patterns()
    
    def _load_keywords_patterns(self) -> Dict[str, List[str]]:
        """加载关键词模式"""
        return {
            "功能缺陷": [
                "功能", "错误", "异常", "失败", "不工作", "无法", "不能",
                "bug", "故障", "问题", "缺陷", "错误", "异常"
            ],
            "性能问题": [
                "慢", "卡顿", "延迟", "超时", "性能", "速度", "响应",
                "内存", "CPU", "资源", "优化", "瓶颈"
            ],
            "安全漏洞": [
                "安全", "漏洞", "攻击", "注入", "权限", "认证", "授权",
                "加密", "解密", "敏感", "泄露", "风险"
            ],
            "兼容性问题": [
                "兼容", "版本", "浏览器", "系统", "设备", "平台",
                "支持", "适配", "环境", "配置"
            ],
            "用户体验问题": [
                "界面", "UI", "UX", "交互", "操作", "体验", "易用",
                "友好", "直观", "清晰", "美观"
            ],
            "数据质量问题": [
                "数据", "准确", "完整", "一致", "格式", "验证",
                "清洗", "处理", "存储", "备份"
            ]
        }
    
    def preprocess_text(self, text: str) -> str:
        """
        文本预处理
        
        Args:
            text: 原始文本
            
        Returns:
            预处理后的文本
        """
        if not text or len(text) < TEXT_ANALYSIS_CONFIG["min_text_length"]:
            return ""
        
        # 清理文本
        text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9\s]', ' ', text)  # 保留中文、英文、数字
        text = re.sub(r'\s+', ' ', text)  # 合并多个空格
        text = text.strip()
        
        # 限制长度
        if len(text) > TEXT_ANALYSIS_CONFIG["max_text_length"]:
            text = text[:TEXT_ANALYSIS_CONFIG["max_text_length"]]
        
        return text
    
    def extract_keywords(self, text: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """
        提取关键词
        
        Args:
            text: 输入文本
            top_k: 返回前k个关键词
            
        Returns:
            关键词及其权重列表
        """
        if not text:
            return []
        
        # 使用jieba分词
        words = jieba.lcut(text)
        
        # 过滤停用词和短词
        stop_words = {'的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都', '一', '一个', '上', '也', '很', '到', '说', '要', '去', '你', '会', '着', '没有', '看', '好', '自己', '这'}
        words = [word for word in words if len(word) > 1 and word not in stop_words]
        
        # 计算词频
        word_freq = Counter(words)
        
        # 简化关键词提取，直接使用词频统计
        keyword_scores = []
        for word, freq in word_freq.most_common(top_k):
            # 给每个词一个基础分数
            score = freq * 1.0
            keyword_scores.append((word, score))
        
        return keyword_scores
    
    def classify_problem_type(self, text: str) -> Dict[str, Any]:
        """
        分类问题类型
        
        Args:
            text: 问题描述文本
            
        Returns:
            分类结果
        """
        if not text:
            return {"category": "未知", "confidence": 0.0, "scores": {}}
        
        text_lower = text.lower()
        scores = {}
        
        # 基于关键词模式匹配
        for category, keywords in self.keywords_patterns.items():
            score = 0
            for keyword in keywords:
                if keyword in text_lower:
                    score += 1
            scores[category] = score / len(keywords) if len(keywords) > 0 else 0
        
        # 找到最高分的类别
        if scores and max(scores.values()) > 0:
            best_category = max(scores, key=scores.get)
            confidence = scores[best_category]
        else:
            # 如果没有匹配到，使用简单的关键词匹配
            if any(word in text_lower for word in ['性能', '慢', '超时', '响应']):
                best_category = "性能问题"
                confidence = 0.6
            elif any(word in text_lower for word in ['安全', '漏洞', '攻击', '注入']):
                best_category = "安全漏洞"
                confidence = 0.6
            elif any(word in text_lower for word in ['数据', '不一致', '错误', '同步']):
                best_category = "数据质量问题"
                confidence = 0.6
            elif any(word in text_lower for word in ['界面', 'UI', '用户体验', '卡顿']):
                best_category = "用户体验问题"
                confidence = 0.6
            elif any(word in text_lower for word in ['功能', '异常', '错误', '失败']):
                best_category = "功能缺陷"
                confidence = 0.6
            else:
                best_category = "功能缺陷"  # 默认分类
                confidence = 0.3
        
        return {
            "category": best_category,
            "confidence": confidence,
            "scores": scores
        }
    
    def analyze_sentiment(self, text: str) -> Dict[str, Any]:
        """
        情感分析
        
        Args:
            text: 输入文本
            
        Returns:
            情感分析结果
        """
        if not text:
            return {"sentiment": "中性", "confidence": 0.5, "scores": {}}
        
        # 简单的情感词典方法
        positive_words = ['好', '优秀', '满意', '成功', '正确', '正常', '稳定', '快速', '流畅']
        negative_words = ['坏', '差', '错误', '失败', '问题', '异常', '慢', '卡', '崩溃', '错误']
        
        words = jieba.lcut(text)
        positive_count = sum(1 for word in words if word in positive_words)
        negative_count = sum(1 for word in words if word in negative_words)
        
        total_words = len(words)
        if total_words == 0:
            return {"sentiment": "中性", "confidence": 0.5, "scores": {}}
        
        positive_score = positive_count / total_words
        negative_score = negative_count / total_words
        
        if positive_score > negative_score:
            sentiment = "积极"
            confidence = positive_score
        elif negative_score > positive_score:
            sentiment = "消极"
            confidence = negative_score
        else:
            sentiment = "中性"
            confidence = 0.5
        
        return {
            "sentiment": sentiment,
            "confidence": confidence,
            "scores": {
                "positive": positive_score,
                "negative": negative_score
            }
        }
    
    def extract_entities(self, text: str) -> Dict[str, List[str]]:
        """
        实体提取
        
        Args:
            text: 输入文本
            
        Returns:
            提取的实体
        """
        if not text:
            return {"technologies": [], "components": [], "metrics": []}
        
        # 技术相关实体
        tech_patterns = [
            r'[A-Z][a-z]+(?:\.js|\.py|\.java|\.cpp|\.c|\.go|\.rs)',
            r'[A-Z][a-z]+(?:JS|Python|Java|C\+\+|C|Go|Rust)',
            r'API|SDK|REST|GraphQL|HTTP|HTTPS|JSON|XML|SQL|NoSQL',
            r'React|Vue|Angular|Node\.js|Django|Flask|Spring|Express'
        ]
        
        # 组件相关实体
        component_patterns = [
            r'[A-Z][a-z]+(?:Service|Controller|Manager|Handler|Processor)',
            r'[a-z]+_[a-z]+(?:_[a-z]+)?',  # 下划线命名
            r'[a-z]+[A-Z][a-z]+',  # 驼峰命名
        ]
        
        # 指标相关实体
        metric_patterns = [
            r'\d+(?:\.\d+)?(?:ms|s|MB|GB|KB|%)',
            r'[A-Z][a-z]+(?:Rate|Count|Time|Size|Memory|CPU)',
            r'QPS|TPS|RPS|并发|吞吐|延迟|响应时间'
        ]
        
        entities = {
            "technologies": [],
            "components": [],
            "metrics": []
        }
        
        for pattern in tech_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            entities["technologies"].extend(matches)
        
        for pattern in component_patterns:
            matches = re.findall(pattern, text)
            entities["components"].extend(matches)
        
        for pattern in metric_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            entities["metrics"].extend(matches)
        
        # 去重
        for key in entities:
            entities[key] = list(set(entities[key]))
        
        return entities
    
    def comprehensive_analysis(self, text: str) -> Dict[str, Any]:
        """
        综合分析
        
        Args:
            text: 输入文本
            
        Returns:
            综合分析结果
        """
        if not text:
            return {}
        
        # 预处理文本
        processed_text = self.preprocess_text(text)
        if not processed_text:
            return {"error": "文本太短或无效"}
        
        # 基础分析
        keywords = self.extract_keywords(processed_text)
        problem_classification = self.classify_problem_type(processed_text)
        sentiment = self.analyze_sentiment(processed_text)
        entities = self.extract_entities(processed_text)
        
        # LLM分析
        llm_analysis = llm_client.analyze_quality_issue(processed_text)
        
        # 合并结果
        result = {
            "original_text": text,
            "processed_text": processed_text,
            "keywords": [{"word": word, "score": score} for word, score in keywords],
            "problem_classification": problem_classification,
            "sentiment_analysis": sentiment,
            "entities": entities,
            "llm_analysis": llm_analysis,
            "analysis_timestamp": None  # 可以添加时间戳
        }
        
        return result
    
    def batch_analyze(self, texts: List[str]) -> List[Dict[str, Any]]:
        """
        批量分析
        
        Args:
            texts: 文本列表
            
        Returns:
            分析结果列表
        """
        results = []
        for text in texts:
            result = self.comprehensive_analysis(text)
            results.append(result)
        return results


# 创建全局文本分析器实例
text_analyzer = TextAnalyzer()
