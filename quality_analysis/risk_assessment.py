"""
预测性质量管理与风险评估模块
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Tuple, Optional
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

from models.text_analyzer import text_analyzer
from models.pattern_classifier import pattern_classifier
from knowledge_graph.graph_analyzer import graph_analyzer


class RiskAssessment:
    """预测性质量管理与风险评估"""
    
    def __init__(self):
        self.risk_model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.anomaly_detector = IsolationForest(contamination=0.1, random_state=42)
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.is_trained = False
        
        # 风险因子权重
        self.risk_weights = {
            "severity": 0.3,
            "frequency": 0.25,
            "complexity": 0.2,
            "dependencies": 0.15,
            "historical_trend": 0.1
        }
    
    def assess_quality_risk(self, quality_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        评估质量风险
        
        Args:
            quality_data: 质量数据列表
            
        Returns:
            风险评估结果
        """
        if not quality_data:
            return {"error": "没有提供质量数据"}
        
        # 数据预处理
        processed_data = self._preprocess_quality_data(quality_data)
        
        # 计算风险指标
        risk_metrics = self._calculate_risk_metrics(processed_data)
        
        # 识别异常模式
        anomalies = self._detect_anomalies(processed_data)
        
        # 预测未来风险
        future_risks = self._predict_future_risks(processed_data)
        
        # 生成风险报告
        risk_report = self._generate_risk_report(risk_metrics, anomalies, future_risks)
        
        return risk_report
    
    def _preprocess_quality_data(self, quality_data: List[Dict[str, Any]]) -> pd.DataFrame:
        """预处理质量数据"""
        processed_records = []
        
        for item in quality_data:
            record = {
                "issue_id": item.get("id", ""),
                "severity": self._encode_severity(item.get("severity", "中")),
                "category": self._encode_category(item.get("category", "未知")),
                "created_time": self._parse_time(item.get("created_time")),
                "resolution_time": self._parse_time(item.get("resolution_time")),
                "text_length": len(item.get("description", "")),
                "has_solution": 1 if item.get("solutions") else 0,
                "root_cause_count": len(item.get("root_causes", [])),
                "component_count": len(item.get("components", [])),
                "priority": self._encode_priority(item.get("priority", "中"))
            }
            
            # 添加时间特征
            if record["created_time"]:
                record["created_hour"] = record["created_time"].hour
                record["created_dayofweek"] = record["created_time"].weekday()
                record["created_month"] = record["created_time"].month
            
            # 添加文本特征
            if item.get("description"):
                text_features = self._extract_text_features(item["description"])
                record.update(text_features)
            
            processed_records.append(record)
        
        df = pd.DataFrame(processed_records)
        
        # 填充缺失值
        df = df.fillna(0)
        
        return df
    
    def _encode_severity(self, severity) -> int:
        """编码严重程度"""
        # 如果已经是数字，直接返回
        if isinstance(severity, (int, float)):
            return int(severity)
        
        # 如果是字符串，进行映射
        if isinstance(severity, str):
            severity_map = {"低": 1, "中": 2, "高": 3, "严重": 4}
            return severity_map.get(severity, 2)
        
        # 默认返回中等严重程度
        return 2
    
    def _encode_category(self, category: str) -> int:
        """编码问题类别"""
        if category not in self.label_encoders:
            self.label_encoders[category] = len(self.label_encoders)
        return self.label_encoders[category]
    
    def _encode_priority(self, priority) -> int:
        """编码优先级"""
        # 如果已经是数字，直接返回
        if isinstance(priority, (int, float)):
            return int(priority)
        
        # 如果是字符串，进行映射
        if isinstance(priority, str):
            priority_map = {"低": 1, "中": 2, "高": 3, "紧急": 4, "严重": 4}
            return priority_map.get(priority, 2)
        
        # 默认返回中等优先级
        return 2
    
    def _parse_time(self, time_str: str) -> Optional[datetime]:
        """解析时间字符串"""
        if not time_str:
            return None
        
        try:
            if 'T' in time_str:
                # 处理ISO格式时间
                if time_str.endswith('Z'):
                    time_str = time_str.replace('Z', '+00:00')
                return datetime.fromisoformat(time_str)
            else:
                # 处理其他格式时间
                return pd.to_datetime(time_str, errors='coerce').to_pydatetime()
        except:
            return None
    
    def _extract_text_features(self, text: str) -> Dict[str, float]:
        """提取文本特征"""
        if not text:
            return {}
        
        # 使用文本分析器提取特征
        analysis = text_analyzer.comprehensive_analysis(text)
        
        return {
            "keyword_count": len(analysis.get("keywords", [])),
            "sentiment_score": analysis.get("sentiment_analysis", {}).get("confidence", 0.5),
            "problem_type_score": analysis.get("problem_classification", {}).get("confidence", 0.5),
            "entity_count": sum(len(entities) for entities in analysis.get("entities", {}).values())
        }
    
    def _calculate_risk_metrics(self, data: pd.DataFrame) -> Dict[str, Any]:
        """计算风险指标"""
        metrics = {}
        
        # 基础统计
        metrics["total_issues"] = len(data)
        metrics["high_severity_ratio"] = (data["severity"] >= 3).sum() / len(data)
        metrics["unresolved_ratio"] = (data["resolution_time"].isna()).sum() / len(data)
        metrics["avg_severity"] = data["severity"].mean()
        
        # 时间相关指标
        if "created_time" in data.columns and not data["created_time"].isna().all():
            # 确保时间列是datetime类型
            data["created_time"] = pd.to_datetime(data["created_time"], errors='coerce')
            
            # 处理时区问题：统一转换为naive datetime
            if data["created_time"].dt.tz is not None:
                data["created_time"] = data["created_time"].dt.tz_localize(None)
            
            # 计算30天前的时间点
            thirty_days_ago = datetime.now() - timedelta(days=30)
            recent_issues = data[data["created_time"] >= thirty_days_ago]
            metrics["recent_issue_rate"] = len(recent_issues) / 30  # 每天平均问题数
            
            # 问题趋势
            daily_counts = data.groupby(data["created_time"].dt.date).size()
            if len(daily_counts) > 1:
                trend = np.polyfit(range(len(daily_counts)), daily_counts, 1)[0]
                metrics["trend_slope"] = trend
            else:
                metrics["trend_slope"] = 0
        
        # 复杂度指标
        metrics["avg_complexity"] = data["root_cause_count"].mean()
        metrics["high_complexity_ratio"] = (data["root_cause_count"] > 2).sum() / len(data)
        
        # 依赖关系指标
        metrics["avg_dependencies"] = data["component_count"].mean()
        metrics["high_dependency_ratio"] = (data["component_count"] > 3).sum() / len(data)
        
        return metrics
    
    def _detect_anomalies(self, data: pd.DataFrame) -> Dict[str, Any]:
        """检测异常模式"""
        # 选择数值特征进行异常检测
        numeric_features = data.select_dtypes(include=[np.number]).columns
        feature_data = data[numeric_features].fillna(0)
        
        if len(feature_data) < 3:
            return {"anomalies": [], "anomaly_rate": 0.0}
        
        # 降低异常检测的阈值，使其更容易检测到异常
        contamination = min(0.3, max(0.1, 2.0 / len(data)))  # 动态调整污染率
        
        # 使用更宽松的异常检测器
        anomaly_detector = IsolationForest(contamination=contamination, random_state=42)
        
        # 标准化数据
        scaled_data = self.scaler.fit_transform(feature_data)
        
        # 异常检测
        anomaly_labels = anomaly_detector.fit_predict(scaled_data)
        anomaly_indices = np.where(anomaly_labels == -1)[0]
        
        anomalies = []
        for idx in anomaly_indices:
            try:
                anomaly_score = anomaly_detector.decision_function(scaled_data[idx:idx+1])[0]
            except:
                anomaly_score = -1.0  # 默认异常分数
            
            anomalies.append({
                "issue_id": data.iloc[idx]["issue_id"],
                "anomaly_score": anomaly_score,
                "features": feature_data.iloc[idx].to_dict()
            })
        
        return {
            "anomalies": anomalies,
            "anomaly_rate": len(anomalies) / len(data),
            "anomaly_indices": anomaly_indices.tolist()
        }
    
    def _predict_future_risks(self, data: pd.DataFrame) -> Dict[str, Any]:
        """预测未来风险"""
        if len(data) < 20:
            return {"prediction": "数据不足，无法进行预测"}
        
        # 准备时间序列数据
        if "created_time" in data.columns and not data["created_time"].isna().all():
            time_series = self._prepare_time_series(data)
            predictions = self._forecast_issues(time_series)
        else:
            predictions = {"error": "缺少时间数据，无法进行时间序列预测"}
        
        return predictions
    
    def _prepare_time_series(self, data: pd.DataFrame) -> pd.DataFrame:
        """准备时间序列数据"""
        # 按日期聚合问题数量
        daily_counts = data.groupby(data["created_time"].dt.date).size().reset_index()
        daily_counts.columns = ["date", "issue_count"]
        
        # 添加特征
        daily_counts["dayofweek"] = pd.to_datetime(daily_counts["date"]).dt.dayofweek
        daily_counts["month"] = pd.to_datetime(daily_counts["date"]).dt.month
        daily_counts["is_weekend"] = daily_counts["dayofweek"].isin([5, 6]).astype(int)
        
        return daily_counts
    
    def _forecast_issues(self, time_series: pd.DataFrame) -> Dict[str, Any]:
        """预测问题数量"""
        if len(time_series) < 7:
            return {"error": "时间序列数据不足"}
        
        # 简单的移动平均预测
        window_size = min(7, len(time_series) // 2)
        recent_avg = time_series["issue_count"].tail(window_size).mean()
        
        # 趋势分析
        if len(time_series) > 3:
            trend = np.polyfit(range(len(time_series)), time_series["issue_count"], 1)[0]
        else:
            trend = 0
        
        # 预测未来7天
        future_dates = []
        future_predictions = []
        last_date = time_series["date"].max()
        
        for i in range(1, 8):
            future_date = last_date + timedelta(days=i)
            future_dates.append(future_date)
            
            # 基础预测 + 趋势调整
            prediction = recent_avg + trend * i
            future_predictions.append(max(0, prediction))  # 确保非负
        
        return {
            "future_predictions": list(zip(future_dates, future_predictions)),
            "trend": trend,
            "recent_average": recent_avg,
            "confidence": min(0.8, len(time_series) / 30)  # 基于数据量的置信度
        }
    
    def _generate_risk_report(self, metrics: Dict, anomalies: Dict, future_risks: Dict) -> Dict[str, Any]:
        """生成风险报告"""
        # 计算综合风险分数
        risk_score = self._calculate_risk_score(metrics, anomalies)
        
        # 确定风险等级
        risk_level = self._determine_risk_level(risk_score)
        
        # 生成风险建议
        recommendations = self._generate_risk_recommendations(metrics, anomalies, future_risks)
        
        return {
            "risk_score": risk_score,
            "risk_level": risk_level,
            "metrics": metrics,
            "anomalies": anomalies,
            "future_risks": future_risks,
            "recommendations": recommendations,
            "assessment_time": datetime.now().isoformat()
        }
    
    def _calculate_risk_score(self, metrics: Dict, anomalies: Dict) -> float:
        """计算综合风险分数"""
        score = 0.0
        
        # 严重程度风险 (权重增加)
        high_severity_ratio = metrics.get("high_severity_ratio", 0)
        score += high_severity_ratio * 40  # 增加权重
        
        # 频率风险 (权重增加)
        recent_rate = metrics.get("recent_issue_rate", 0)
        score += min(recent_rate * 20, 30)  # 增加权重
        
        # 复杂度风险 (权重增加)
        complexity_ratio = metrics.get("high_complexity_ratio", 0)
        score += complexity_ratio * 30  # 增加权重
        
        # 未解决比例风险 (新增)
        unresolved_ratio = metrics.get("unresolved_ratio", 0)
        score += unresolved_ratio * 25
        
        # 平均严重程度风险 (新增)
        avg_severity = metrics.get("avg_severity", 0)
        if avg_severity > 0:
            score += (avg_severity - 1) * 15  # 基于1-4的严重程度
        
        # 趋势风险
        trend_slope = metrics.get("trend_slope", 0)
        if trend_slope > 0:
            score += min(trend_slope * 30, 20)
        
        # 异常风险
        anomaly_rate = anomalies.get("anomaly_rate", 0)
        score += anomaly_rate * 40
        
        # 基础风险分数 (确保有基础分数)
        total_issues = metrics.get("total_issues", 0)
        if total_issues > 0:
            score += min(total_issues * 2, 20)  # 基于问题数量的基础分数
        
        return min(score, 100)  # 限制在0-100范围内
    
    def _determine_risk_level(self, risk_score: float) -> str:
        """确定风险等级"""
        if risk_score >= 80:
            return "严重"
        elif risk_score >= 60:
            return "高"
        elif risk_score >= 40:
            return "中"
        elif risk_score >= 20:
            return "低"
        else:
            return "很低"
    
    def _generate_risk_recommendations(self, metrics: Dict, anomalies: Dict, future_risks: Dict) -> List[Dict[str, str]]:
        """生成风险建议"""
        recommendations = []
        
        # 基于严重程度的建议
        high_severity_ratio = metrics.get("high_severity_ratio", 0)
        if high_severity_ratio > 0.3:
            recommendations.append({
                "type": "严重程度管理",
                "priority": "高",
                "title": "降低高严重程度问题比例",
                "description": f"当前高严重程度问题占比为{high_severity_ratio:.1%}，超过30%的警戒线。这表明系统中存在较多严重问题，需要立即采取行动。",
                "action": "1. 实施更严格的代码审查流程\n2. 增加自动化测试覆盖率\n3. 建立问题严重程度分级处理机制\n4. 定期进行代码质量评估",
                "timeline": "1-2周内实施",
                "expected_effect": "预计可将高严重程度问题比例降低至20%以下"
            })
        elif high_severity_ratio > 0.1:
            recommendations.append({
                "type": "严重程度管理",
                "priority": "中",
                "title": "维持低严重程度问题比例",
                "description": f"当前高严重程度问题占比为{high_severity_ratio:.1%}，处于可接受范围内，但仍有改进空间。",
                "action": "1. 继续执行现有的质量控制流程\n2. 定期监控严重程度分布\n3. 对新增高严重程度问题进行快速响应",
                "timeline": "持续监控",
                "expected_effect": "维持当前水平，防止恶化"
            })
        
        # 基于未解决比例的建议
        unresolved_ratio = metrics.get("unresolved_ratio", 0)
        if unresolved_ratio > 0.5:
            recommendations.append({
                "type": "问题解决管理",
                "priority": "高",
                "title": "提高问题解决效率",
                "description": f"当前未解决问题占比为{unresolved_ratio:.1%}，超过50%的警戒线。大量问题未得到及时解决，可能影响系统稳定性。",
                "action": "1. 建立问题优先级处理机制\n2. 增加问题解决团队资源\n3. 实施问题解决时间跟踪\n4. 定期进行问题解决效率评估",
                "timeline": "2-3周内实施",
                "expected_effect": "预计可将未解决比例降低至30%以下"
            })
        elif unresolved_ratio > 0.2:
            recommendations.append({
                "type": "问题解决管理",
                "priority": "中",
                "title": "优化问题解决流程",
                "description": f"当前未解决问题占比为{unresolved_ratio:.1%}，需要进一步优化解决流程。",
                "action": "1. 分析问题解决时间分布\n2. 识别解决效率瓶颈\n3. 优化问题分配机制",
                "timeline": "1-2周内实施",
                "expected_effect": "提高问题解决效率20%"
            })
        
        # 基于趋势的建议
        trend_slope = metrics.get("trend_slope", 0)
        if trend_slope > 0.5:
            recommendations.append({
                "type": "趋势控制",
                "priority": "高",
                "title": "控制问题增长趋势",
                "description": f"问题数量呈明显上升趋势（斜率：{trend_slope:.2f}），如果不及时干预，问题数量将持续增长。",
                "action": "1. 立即分析问题增长的根本原因\n2. 制定问题预防策略\n3. 加强系统监控和预警\n4. 建立问题趋势分析机制",
                "timeline": "立即执行",
                "expected_effect": "预计可在2周内稳定问题增长趋势"
            })
        elif trend_slope > 0.1:
            recommendations.append({
                "type": "趋势控制",
                "priority": "中",
                "title": "监控问题增长趋势",
                "description": f"问题数量呈轻微上升趋势（斜率：{trend_slope:.2f}），需要密切关注。",
                "action": "1. 加强趋势监控\n2. 分析轻微增长的原因\n3. 准备预防措施",
                "timeline": "1周内实施",
                "expected_effect": "防止趋势进一步恶化"
            })
        
        # 基于异常的建议
        anomaly_count = len(anomalies.get('anomalies', []))
        anomaly_rate = anomalies.get("anomaly_rate", 0)
        if anomaly_rate > 0.1:
            recommendations.append({
                "type": "异常检测",
                "priority": "高",
                "title": "深入分析异常问题模式",
                "description": f"发现{anomaly_count}个异常问题，异常率为{anomaly_rate:.1%}。这些异常问题可能隐藏着系统性问题。",
                "action": "1. 对每个异常问题进行专项调查\n2. 分析异常问题的共同特征\n3. 建立异常问题预警机制\n4. 制定异常问题处理流程",
                "timeline": "1-2周内完成分析",
                "expected_effect": "识别并解决潜在的系统性问题"
            })
        elif anomaly_count > 0:
            recommendations.append({
                "type": "异常检测",
                "priority": "中",
                "title": "关注异常问题",
                "description": f"发现{anomaly_count}个异常问题，需要进一步分析其影响。",
                "action": "1. 分析异常问题的特征\n2. 评估对系统的影响\n3. 制定针对性解决方案",
                "timeline": "1周内完成",
                "expected_effect": "解决异常问题，防止类似问题再次发生"
            })
        
        # 基于未来预测的建议
        if "future_predictions" in future_risks:
            avg_future = np.mean([pred[1] for pred in future_risks["future_predictions"]])
            recent_rate = metrics.get("recent_issue_rate", 0)
            if avg_future > recent_rate * 1.2:
                recommendations.append({
                    "type": "预防性管理",
                    "priority": "高",
                    "title": "预防未来风险增加",
                    "description": f"预测未来7天平均问题数将增加到{avg_future:.1f}个，比当前水平高{((avg_future/recent_rate-1)*100):.1f}%。需要提前准备应对措施。",
                    "action": "1. 提前准备额外的问题处理资源\n2. 加强系统监控和预警\n3. 制定应急响应计划\n4. 分析预测增长的原因",
                    "timeline": "立即开始准备",
                    "expected_effect": "减少未来风险增加的影响"
                })
            elif avg_future > recent_rate * 1.1:
                recommendations.append({
                    "type": "预防性管理",
                    "priority": "中",
                    "title": "准备应对轻微增长",
                    "description": f"预测未来7天平均问题数将轻微增加到{avg_future:.1f}个，需要适当准备。",
                    "action": "1. 监控预测准确性\n2. 准备应对资源\n3. 分析增长原因",
                    "timeline": "3天内准备",
                    "expected_effect": "平稳应对轻微增长"
                })
        
        # 基于复杂度的建议
        high_complexity_ratio = metrics.get("high_complexity_ratio", 0)
        if high_complexity_ratio > 0.3:
            recommendations.append({
                "type": "复杂度管理",
                "priority": "中",
                "title": "降低问题复杂度",
                "description": f"当前高复杂度问题占比为{high_complexity_ratio:.1%}，复杂问题通常更难解决且影响更大。",
                "action": "1. 分析复杂问题的共同特征\n2. 简化系统架构\n3. 提高代码可维护性\n4. 建立复杂度评估标准",
                "timeline": "2-4周内实施",
                "expected_effect": "降低问题复杂度，提高解决效率"
            })
        
        # 如果没有其他建议，提供通用建议
        if not recommendations:
            recommendations.append({
                "type": "通用管理",
                "priority": "低",
                "title": "维持当前质量水平",
                "description": "当前质量指标处于良好水平，建议继续维持现有的质量管理流程。",
                "action": "1. 继续执行现有质量控制流程\n2. 定期监控质量指标\n3. 持续改进质量管理方法",
                "timeline": "持续执行",
                "expected_effect": "维持当前质量水平"
            })
        
        return recommendations
    
    def train_prediction_model(self, historical_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        训练预测模型
        
        Args:
            historical_data: 历史质量数据
            
        Returns:
            训练结果
        """
        if len(historical_data) < 50:
            return {"error": "历史数据不足，至少需要50条记录"}
        
        # 预处理数据
        df = self._preprocess_quality_data(historical_data)
        
        # 准备特征和目标变量
        feature_columns = [col for col in df.columns if col not in ["issue_id", "created_time", "resolution_time"]]
        X = df[feature_columns].fillna(0)
        
        # 创建目标变量（问题严重程度）
        y = df["severity"]
        
        # 分割数据
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # 训练模型
        self.risk_model.fit(X_train, y_train)
        
        # 评估模型
        y_pred = self.risk_model.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        self.is_trained = True
        
        return {
            "model_trained": True,
            "mse": mse,
            "r2_score": r2,
            "feature_importance": dict(zip(feature_columns, self.risk_model.feature_importances_)),
            "training_samples": len(X_train),
            "test_samples": len(X_test)
        }
    
    def predict_issue_risk(self, issue_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        预测单个问题的风险
        
        Args:
            issue_data: 问题数据
            
        Returns:
            风险预测结果
        """
        if not self.is_trained:
            return {"error": "模型未训练"}
        
        # 预处理单个问题数据
        processed_data = self._preprocess_quality_data([issue_data])
        feature_columns = [col for col in processed_data.columns 
                          if col not in ["issue_id", "created_time", "resolution_time"]]
        X = processed_data[feature_columns].fillna(0)
        
        # 预测
        risk_score = self.risk_model.predict(X)[0]
        risk_probabilities = self.risk_model.predict_proba(X)[0] if hasattr(self.risk_model, 'predict_proba') else None
        
        return {
            "predicted_risk": risk_score,
            "risk_level": self._determine_risk_level(risk_score * 25),  # 转换为0-100范围
            "probabilities": risk_probabilities.tolist() if risk_probabilities is not None else None,
            "confidence": 0.8 if self.is_trained else 0.5
        }


# 创建全局风险评估实例
risk_assessor = RiskAssessment()
