"""
根因分析模块
"""
import numpy as np
from typing import Dict, List, Any, Tuple, Optional
from collections import Counter, defaultdict
from datetime import datetime
import networkx as nx

from models.llm_client import llm_client
from models.text_analyzer import text_analyzer
from knowledge_graph.graph_analyzer import graph_analyzer


class RootCauseAnalyzer:
    """根因分析器"""
    
    def __init__(self):
        self.cause_patterns = self._load_cause_patterns()
        self.cause_hierarchy = self._build_cause_hierarchy()
    
    def _load_cause_patterns(self) -> Dict[str, Dict[str, Any]]:
        """加载根因模式"""
        return {
            "设计缺陷": {
                "keywords": ["设计", "架构", "结构", "模式", "框架"],
                "indicators": ["接口设计不合理", "架构不清晰", "模块耦合度高"],
                "severity": "高",
                "impact": "系统性影响"
            },
            "实现错误": {
                "keywords": ["代码", "实现", "逻辑", "算法", "编程"],
                "indicators": ["代码逻辑错误", "算法实现问题", "边界条件处理不当"],
                "severity": "中",
                "impact": "功能影响"
            },
            "测试不足": {
                "keywords": ["测试", "验证", "检查", "覆盖", "用例"],
                "indicators": ["测试用例不充分", "测试覆盖率低", "回归测试缺失"],
                "severity": "中",
                "impact": "质量保证"
            },
            "环境问题": {
                "keywords": ["环境", "配置", "部署", "服务器", "网络"],
                "indicators": ["环境配置错误", "部署流程问题", "基础设施不稳定"],
                "severity": "中",
                "impact": "运行环境"
            },
            "需求不明确": {
                "keywords": ["需求", "规格", "文档", "理解", "沟通"],
                "indicators": ["需求描述不清", "需求变更频繁", "沟通不充分"],
                "severity": "高",
                "impact": "项目方向"
            },
            "技术债务": {
                "keywords": ["债务", "重构", "优化", "遗留", "维护"],
                "indicators": ["代码质量差", "技术栈过时", "维护成本高"],
                "severity": "中",
                "impact": "长期维护"
            },
            "人员因素": {
                "keywords": ["人员", "技能", "经验", "培训", "团队"],
                "indicators": ["技能不足", "经验缺乏", "团队协作问题"],
                "severity": "中",
                "impact": "团队能力"
            },
            "流程问题": {
                "keywords": ["流程", "规范", "标准", "管理", "制度"],
                "indicators": ["流程不规范", "标准不统一", "管理不到位"],
                "severity": "中",
                "impact": "组织效率"
            }
        }
    
    def _build_cause_hierarchy(self) -> Dict[str, List[str]]:
        """构建根因层次结构"""
        return {
            "系统性问题": ["设计缺陷", "需求不明确", "技术债务"],
            "技术问题": ["实现错误", "环境问题", "技术债务"],
            "管理问题": ["测试不足", "流程问题", "人员因素"],
            "外部因素": ["环境问题", "需求不明确"]
        }
    
    def analyze_root_cause(self, issue_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        分析根因
        
        Args:
            issue_data: 问题数据
            
        Returns:
            根因分析结果
        """
        # 文本分析
        text_analysis = self._analyze_text_for_causes(issue_data)
        
        # 模式匹配分析
        pattern_analysis = self._match_cause_patterns(issue_data)
        
        # LLM分析
        llm_analysis = self._llm_root_cause_analysis(issue_data)
        
        # 综合根因分析
        integrated_analysis = self._integrate_cause_analysis(
            text_analysis, pattern_analysis, llm_analysis
        )
        
        # 生成根因建议
        recommendations = self._generate_cause_recommendations(integrated_analysis)
        
        return {
            "root_causes": integrated_analysis["root_causes"],
            "direct_causes": integrated_analysis["direct_causes"],
            "cause_confidence": integrated_analysis["confidence"],
            "cause_evidence": integrated_analysis["evidence"],
            "cause_impact": integrated_analysis["impact"],
            "recommendations": recommendations,
            "analysis_methods": {
                "text_analysis": text_analysis,
                "pattern_analysis": pattern_analysis,
                "llm_analysis": llm_analysis
            }
        }
    
    def _analyze_text_for_causes(self, issue_data: Dict[str, Any]) -> Dict[str, Any]:
        """基于文本分析根因"""
        description = issue_data.get("description", "")
        if not description:
            return {"causes": [], "confidence": 0.0}
        
        # 使用文本分析器
        analysis = text_analyzer.comprehensive_analysis(description)
        
        # 提取可能的原因
        possible_causes = analysis.get("llm_analysis", {}).get("possible_causes", [])
        
        # 分析关键词
        keywords = [kw["word"] for kw in analysis.get("keywords", [])]
        
        # 匹配根因模式
        matched_causes = []
        for cause_type, pattern_info in self.cause_patterns.items():
            score = 0
            matched_keywords = []
            
            for keyword in pattern_info["keywords"]:
                if keyword in description or keyword in keywords:
                    score += 1
                    matched_keywords.append(keyword)
            
            if score > 0:
                confidence = min(score / len(pattern_info["keywords"]), 1.0)
                matched_causes.append({
                    "cause_type": cause_type,
                    "confidence": confidence,
                    "matched_keywords": matched_keywords,
                    "severity": pattern_info["severity"],
                    "impact": pattern_info["impact"]
                })
        
        return {
            "causes": matched_causes,
            "confidence": max([c["confidence"] for c in matched_causes], default=0.0),
            "possible_causes": possible_causes
        }
    
    def _match_cause_patterns(self, issue_data: Dict[str, Any]) -> Dict[str, Any]:
        """模式匹配分析"""
        description = issue_data.get("description", "").lower()
        category = issue_data.get("category", "")
        severity = issue_data.get("severity", "")
        
        matched_patterns = []
        
        for cause_type, pattern_info in self.cause_patterns.items():
            # 关键词匹配
            keyword_matches = sum(1 for keyword in pattern_info["keywords"] 
                                if keyword.lower() in description)
            
            # 指标匹配
            indicator_matches = sum(1 for indicator in pattern_info["indicators"] 
                                  if indicator.lower() in description)
            
            # 计算匹配分数
            total_patterns = len(pattern_info["keywords"]) + len(pattern_info["indicators"])
            match_score = (keyword_matches + indicator_matches) / total_patterns if total_patterns > 0 else 0
            
            if match_score > 0.1:  # 阈值过滤
                matched_patterns.append({
                    "cause_type": cause_type,
                    "match_score": match_score,
                    "keyword_matches": keyword_matches,
                    "indicator_matches": indicator_matches,
                    "severity": pattern_info["severity"],
                    "impact": pattern_info["impact"]
                })
        
        # 按匹配分数排序
        matched_patterns.sort(key=lambda x: x["match_score"], reverse=True)
        
        return {
            "matched_patterns": matched_patterns,
            "confidence": max([p["match_score"] for p in matched_patterns], default=0.0)
        }
    
    def _llm_root_cause_analysis(self, issue_data: Dict[str, Any]) -> Dict[str, Any]:
        """使用LLM进行根因分析"""
        description = issue_data.get("description", "")
        context = issue_data.get("context", "")
        
        if not description:
            return {"error": "缺少问题描述"}
        
        # 使用LLM进行根因分析
        llm_result = llm_client.generate_root_cause_analysis(description, context)
        
        return llm_result
    
    def _integrate_cause_analysis(self, text_analysis: Dict, pattern_analysis: Dict, 
                                llm_analysis: Dict) -> Dict[str, Any]:
        """综合根因分析结果"""
        # 收集所有识别的根因
        all_causes = []
        
        # 文本分析结果
        for cause in text_analysis.get("causes", []):
            all_causes.append({
                "cause": cause["cause_type"],
                "confidence": cause["confidence"],
                "source": "text_analysis",
                "severity": cause["severity"],
                "impact": cause["impact"]
            })
        
        # 模式匹配结果
        for pattern in pattern_analysis.get("matched_patterns", []):
            all_causes.append({
                "cause": pattern["cause_type"],
                "confidence": pattern["match_score"],
                "source": "pattern_matching",
                "severity": pattern["severity"],
                "impact": pattern["impact"]
            })
        
        # LLM分析结果
        llm_causes = llm_analysis.get("root_causes", [])
        for cause in llm_causes:
            all_causes.append({
                "cause": cause,
                "confidence": llm_analysis.get("confidence", 0.5),
                "source": "llm_analysis",
                "severity": "待评估",
                "impact": "待评估"
            })
        
        # 合并相同根因
        cause_groups = defaultdict(list)
        for cause in all_causes:
            cause_groups[cause["cause"]].append(cause)
        
        # 计算综合置信度
        integrated_causes = []
        for cause_name, causes in cause_groups.items():
            # 加权平均置信度
            total_confidence = sum(c["confidence"] for c in causes)
            avg_confidence = total_confidence / len(causes)
            
            # 多源验证加分
            source_bonus = 0.1 * (len(set(c["source"] for c in causes)) - 1)
            final_confidence = min(avg_confidence + source_bonus, 1.0)
            
            # 选择最严重的严重程度
            severities = [c["severity"] for c in causes if c["severity"] != "待评估"]
            severity_priority = {"严重": 4, "高": 3, "中": 2, "低": 1}
            max_severity = max(severities, key=lambda x: severity_priority.get(x, 0)) if severities else "中"
            
            integrated_causes.append({
                "cause": cause_name,
                "confidence": final_confidence,
                "severity": max_severity,
                "sources": list(set(c["source"] for c in causes)),
                "evidence_count": len(causes)
            })
        
        # 按置信度排序
        integrated_causes.sort(key=lambda x: x["confidence"], reverse=True)
        
        # 分离根因和直接原因
        root_causes = [c for c in integrated_causes if c["confidence"] > 0.6]
        direct_causes = [c for c in integrated_causes if 0.3 < c["confidence"] <= 0.6]
        
        return {
            "root_causes": root_causes,
            "direct_causes": direct_causes,
            "confidence": max([c["confidence"] for c in integrated_causes], default=0.0),
            "evidence": self._generate_evidence_summary(integrated_causes),
            "impact": self._assess_cause_impact(integrated_causes)
        }
    
    def _generate_evidence_summary(self, causes: List[Dict[str, Any]]) -> Dict[str, Any]:
        """生成证据摘要"""
        evidence = {
            "total_sources": len(set(source for cause in causes for source in cause["sources"])),
            "high_confidence_causes": len([c for c in causes if c["confidence"] > 0.7]),
            "multi_source_causes": len([c for c in causes if len(c["sources"]) > 1]),
            "severity_distribution": Counter(c["severity"] for c in causes)
        }
        
        return evidence
    
    def _assess_cause_impact(self, causes: List[Dict[str, Any]]) -> Dict[str, Any]:
        """评估根因影响"""
        if not causes:
            return {"impact_level": "未知", "affected_areas": []}
        
        # 基于严重程度和置信度计算影响
        impact_scores = []
        for cause in causes:
            severity_scores = {"严重": 4, "高": 3, "中": 2, "低": 1}
            severity_score = severity_scores.get(cause["severity"], 2)
            impact_score = cause["confidence"] * severity_score
            impact_scores.append(impact_score)
        
        avg_impact = np.mean(impact_scores)
        max_impact = max(impact_scores)
        
        # 确定影响级别
        if max_impact >= 3.0:
            impact_level = "严重"
        elif avg_impact >= 2.0:
            impact_level = "高"
        elif avg_impact >= 1.0:
            impact_level = "中"
        else:
            impact_level = "低"
        
        # 识别受影响区域
        affected_areas = []
        for cause in causes:
            if cause["confidence"] > 0.5:
                cause_type = cause["cause"]
                if cause_type in ["设计缺陷", "需求不明确"]:
                    affected_areas.append("系统架构")
                elif cause_type in ["实现错误", "技术债务"]:
                    affected_areas.append("代码实现")
                elif cause_type in ["测试不足", "流程问题"]:
                    affected_areas.append("质量保证")
                elif cause_type in ["环境问题"]:
                    affected_areas.append("运行环境")
                elif cause_type in ["人员因素"]:
                    affected_areas.append("团队能力")
        
        return {
            "impact_level": impact_level,
            "affected_areas": list(set(affected_areas)),
            "impact_score": avg_impact,
            "max_impact": max_impact
        }
    
    def _generate_cause_recommendations(self, analysis: Dict[str, Any]) -> List[Dict[str, str]]:
        """生成根因建议"""
        recommendations = []
        
        root_causes = analysis.get("root_causes", [])
        direct_causes = analysis.get("direct_causes", [])
        
        # 针对根因的建议
        for cause in root_causes:
            cause_name = cause["cause"]
            confidence = cause["confidence"]
            severity = cause["severity"]
            
            priority = "高" if confidence > 0.8 and severity in ["严重", "高"] else "中"
            
            recommendations.append({
                "type": "根因解决",
                "priority": priority,
                "title": f"解决根因：{cause_name}",
                "description": f"根因'{cause_name}'的置信度为{confidence:.2f}，严重程度为{severity}",
                "action": self._get_cause_specific_action(cause_name),
                "timeline": "短期" if priority == "高" else "中期"
            })
        
        # 针对直接原因的建议
        for cause in direct_causes:
            cause_name = cause["cause"]
            recommendations.append({
                "type": "直接原因处理",
                "priority": "中",
                "title": f"处理直接原因：{cause_name}",
                "description": f"直接原因'{cause_name}'需要关注和处理",
                "action": f"针对{cause_name}制定具体的改进措施",
                "timeline": "短期"
            })
        
        # 基于影响范围的建议
        impact = analysis.get("impact", {})
        affected_areas = impact.get("affected_areas", [])
        
        for area in affected_areas:
            recommendations.append({
                "type": "系统性改进",
                "priority": "中",
                "title": f"改进{area}",
                "description": f"根因分析显示{area}受到较大影响",
                "action": f"制定{area}的专项改进计划",
                "timeline": "长期"
            })
        
        return recommendations
    
    def _get_cause_specific_action(self, cause_name: str) -> str:
        """获取特定根因的解决行动"""
        action_mapping = {
            "设计缺陷": "重新设计系统架构，优化模块划分，降低耦合度",
            "实现错误": "加强代码审查，完善单元测试，修复逻辑错误",
            "测试不足": "增加测试用例，提高测试覆盖率，建立自动化测试",
            "环境问题": "优化环境配置，改进部署流程，加强监控",
            "需求不明确": "澄清需求规格，完善文档，加强沟通",
            "技术债务": "制定重构计划，逐步优化代码质量",
            "人员因素": "提供培训，加强团队建设，提升技能",
            "流程问题": "完善流程规范，建立标准，加强管理"
        }
        
        return action_mapping.get(cause_name, "制定针对性的改进措施")
    
    def batch_analyze_causes(self, issues_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        批量分析根因
        
        Args:
            issues_data: 问题数据列表
            
        Returns:
            根因分析结果列表
        """
        results = []
        for issue_data in issues_data:
            result = self.analyze_root_cause(issue_data)
            results.append(result)
        return results
    
    def get_cause_statistics(self, analysis_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        获取根因统计信息
        
        Args:
            analysis_results: 根因分析结果列表
            
        Returns:
            统计信息
        """
        all_root_causes = []
        all_direct_causes = []
        confidence_scores = []
        severity_distribution = Counter()
        
        for result in analysis_results:
            # 收集根因
            for cause in result.get("root_causes", []):
                all_root_causes.append(cause["cause"])
                confidence_scores.append(cause["confidence"])
                severity_distribution[cause["severity"]] += 1
            
            # 收集直接原因
            for cause in result.get("direct_causes", []):
                all_direct_causes.append(cause["cause"])
        
        # 统计最频繁的根因
        root_cause_frequency = Counter(all_root_causes)
        direct_cause_frequency = Counter(all_direct_causes)
        
        return {
            "total_issues_analyzed": len(analysis_results),
            "total_root_causes": len(all_root_causes),
            "total_direct_causes": len(all_direct_causes),
            "most_frequent_root_causes": root_cause_frequency.most_common(10),
            "most_frequent_direct_causes": direct_cause_frequency.most_common(10),
            "average_confidence": np.mean(confidence_scores) if confidence_scores else 0,
            "severity_distribution": dict(severity_distribution),
            "high_confidence_ratio": len([c for c in confidence_scores if c > 0.7]) / len(confidence_scores) if confidence_scores else 0
        }


# 创建全局根因分析器实例
root_cause_analyzer = RootCauseAnalyzer()
