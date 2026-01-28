"""
质量改进建议生成系统
"""
import numpy as np
from typing import Dict, List, Any, Tuple, Optional
from collections import Counter, defaultdict
from datetime import datetime, timedelta
import json

from models.llm_client import llm_client
from quality_analysis.root_cause import root_cause_analyzer
from quality_analysis.risk_assessment import risk_assessor
from knowledge_graph.graph_analyzer import graph_analyzer


class ImprovementSuggestionGenerator:
    """质量改进建议生成器"""
    
    def __init__(self):
        self.improvement_templates = self._load_improvement_templates()
        self.priority_weights = self._load_priority_weights()
        self.implementation_guidelines = self._load_implementation_guidelines()
    
    def _load_improvement_templates(self) -> Dict[str, Dict[str, Any]]:
        """加载改进建议模板"""
        return {
            "根因解决": {
                "设计缺陷": {
                    "title": "系统架构优化",
                    "description": "重新设计系统架构，优化模块划分和接口设计",
                    "actions": [
                        "进行架构评审，识别设计问题",
                        "重新设计模块接口，降低耦合度",
                        "建立架构设计规范和评审流程",
                        "引入架构设计工具和方法"
                    ],
                    "timeline": "2-4周",
                    "difficulty": "高",
                    "expected_effect": "显著提升系统稳定性和可维护性"
                },
                "实现错误": {
                    "title": "代码质量提升",
                    "description": "加强代码实现质量，修复逻辑错误",
                    "actions": [
                        "进行代码审查，修复已知错误",
                        "完善单元测试，提高测试覆盖率",
                        "建立代码规范和最佳实践",
                        "引入静态代码分析工具"
                    ],
                    "timeline": "1-2周",
                    "difficulty": "中",
                    "expected_effect": "减少功能缺陷，提高代码质量"
                },
                "测试不足": {
                    "title": "测试体系完善",
                    "description": "建立完善的测试体系，提高测试覆盖率",
                    "actions": [
                        "补充缺失的测试用例",
                        "建立自动化测试流程",
                        "提高测试覆盖率到80%以上",
                        "建立测试数据管理机制"
                    ],
                    "timeline": "2-3周",
                    "difficulty": "中",
                    "expected_effect": "提高问题发现率，减少生产环境缺陷"
                },
                "环境问题": {
                    "title": "环境配置优化",
                    "description": "优化环境配置，改进部署流程",
                    "actions": [
                        "标准化环境配置",
                        "建立环境配置管理流程",
                        "改进部署和发布流程",
                        "加强环境监控和告警"
                    ],
                    "timeline": "1-2周",
                    "difficulty": "中",
                    "expected_effect": "提高环境稳定性，减少部署问题"
                },
                "需求不明确": {
                    "title": "需求管理改进",
                    "description": "完善需求管理流程，提高需求质量",
                    "actions": [
                        "建立需求评审流程",
                        "完善需求文档模板",
                        "加强需求变更管理",
                        "提高需求沟通效率"
                    ],
                    "timeline": "1-2周",
                    "difficulty": "中",
                    "expected_effect": "减少需求理解偏差，提高开发效率"
                },
                "技术债务": {
                    "title": "技术债务清理",
                    "description": "制定技术债务清理计划，逐步优化代码质量",
                    "actions": [
                        "识别和评估技术债务",
                        "制定债务清理优先级",
                        "建立重构和优化计划",
                        "建立技术债务监控机制"
                    ],
                    "timeline": "4-8周",
                    "difficulty": "高",
                    "expected_effect": "提高代码质量，降低维护成本"
                }
            },
            "预防措施": {
                "代码审查": {
                    "title": "加强代码审查",
                    "description": "建立完善的代码审查流程",
                    "actions": [
                        "制定代码审查规范",
                        "建立审查工具和流程",
                        "培训审查人员",
                        "建立审查质量评估机制"
                    ],
                    "timeline": "1周",
                    "difficulty": "低",
                    "expected_effect": "提前发现代码问题，提高代码质量"
                },
                "自动化测试": {
                    "title": "建立自动化测试",
                    "description": "建立全面的自动化测试体系",
                    "actions": [
                        "设计自动化测试框架",
                        "编写自动化测试用例",
                        "集成到CI/CD流程",
                        "建立测试报告机制"
                    ],
                    "timeline": "2-3周",
                    "difficulty": "中",
                    "expected_effect": "提高测试效率，减少人工测试错误"
                },
                "监控告警": {
                    "title": "完善监控告警",
                    "description": "建立全面的系统监控和告警机制",
                    "actions": [
                        "部署监控工具",
                        "配置关键指标监控",
                        "建立告警规则",
                        "建立响应流程"
                    ],
                    "timeline": "1-2周",
                    "difficulty": "中",
                    "expected_effect": "快速发现和响应问题，减少故障影响"
                }
            },
            "流程优化": {
                "开发流程": {
                    "title": "优化开发流程",
                    "description": "改进软件开发流程，提高效率和质量",
                    "actions": [
                        "梳理现有开发流程",
                        "识别流程瓶颈和问题",
                        "设计优化方案",
                        "实施流程改进"
                    ],
                    "timeline": "2-4周",
                    "difficulty": "中",
                    "expected_effect": "提高开发效率，减少流程问题"
                },
                "质量保证": {
                    "title": "完善质量保证流程",
                    "description": "建立全面的质量保证体系",
                    "actions": [
                        "制定质量标准和规范",
                        "建立质量检查点",
                        "建立质量评估机制",
                        "建立持续改进流程"
                    ],
                    "timeline": "3-4周",
                    "difficulty": "中",
                    "expected_effect": "提高整体质量水平，减少质量问题"
                }
            }
        }
    
    def _load_priority_weights(self) -> Dict[str, float]:
        """加载优先级权重"""
        return {
            "severity": 0.3,
            "frequency": 0.25,
            "impact": 0.2,
            "feasibility": 0.15,
            "urgency": 0.1
        }
    
    def _load_implementation_guidelines(self) -> Dict[str, List[str]]:
        """加载实施指导"""
        return {
            "高优先级": [
                "立即开始实施",
                "分配专门团队",
                "每周跟踪进度",
                "及时调整计划"
            ],
            "中优先级": [
                "制定实施计划",
                "分配必要资源",
                "定期检查进度",
                "适时调整策略"
            ],
            "低优先级": [
                "列入改进计划",
                "根据资源情况安排",
                "定期评估必要性",
                "适时提升优先级"
            ]
        }
    
    def generate_improvement_suggestions(self, analysis_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        生成质量改进建议（基于LLM）
        
        Args:
            analysis_data: 分析数据，包含根因分析、风险评估等结果
            
        Returns:
            改进建议结果
        """
        try:
            # 使用LLM生成综合改进建议
            llm_result = llm_client.generate_comprehensive_improvement_suggestions(analysis_data)
            
            # 提取LLM生成的建议
            suggestions = llm_result.get("suggestions", [])
            implementation_plan = llm_result.get("implementation_plan", {})
            effect_prediction = llm_result.get("effect_prediction", {})
            
            # 如果LLM生成失败，使用传统方法作为备用
            if not suggestions:
                suggestions = self._generate_fallback_suggestions(analysis_data)
                implementation_plan = self._generate_implementation_plan(suggestions)
                effect_prediction = self._predict_improvement_effects(suggestions, analysis_data)
            
            # 使用LLM进行智能优先级排序
            context = {
                "risk_level": analysis_data.get("risk_assessment", {}).get("risk_level", "中"),
                "risk_score": analysis_data.get("risk_assessment", {}).get("risk_score", 50),
                "total_issues": analysis_data.get("pattern_analysis", {}).get("statistics", {}).get("total_texts", 0)
            }
            
            prioritized_suggestions = llm_client.prioritize_suggestions(suggestions, context)
            
            # 为每个建议生成实施指导
            for suggestion in prioritized_suggestions:
                if suggestion.get("id"):
                    guidance = llm_client.generate_implementation_guidance(suggestion, context)
                    suggestion["implementation_guidance"] = guidance
            
            return {
                "suggestions": prioritized_suggestions,
                "implementation_plan": implementation_plan,
                "effect_prediction": effect_prediction,
                "summary": self._generate_suggestion_summary(prioritized_suggestions),
                "llm_enhanced": True
            }
            
        except Exception as e:
            print(f"LLM建议生成失败，使用备用方法: {e}")
            # 使用传统方法作为备用
            return self._generate_traditional_suggestions(analysis_data)
    
    def _generate_fallback_suggestions(self, analysis_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """生成备用建议（当LLM失败时使用）"""
        suggestions = []
        
        # 基于根因分析生成建议
        root_cause_analysis = analysis_data.get("root_cause_analysis", {})
        root_causes = root_cause_analysis.get("root_causes", [])
        
        for cause in root_causes:
            cause_name = cause["cause"]
            if cause_name in self.improvement_templates["根因解决"]:
                template = self.improvement_templates["根因解决"][cause_name]
                suggestion = {
                    "id": f"fallback_{cause_name}",
                    "type": "根因解决",
                    "title": template["title"],
                    "description": template["description"],
                    "priority": "中",
                    "actions": template["actions"],
                    "timeline": template["timeline"],
                    "difficulty": template["difficulty"],
                    "expected_effect": template["expected_effect"]
                }
                suggestions.append(suggestion)
        
        return suggestions
    
    def _generate_traditional_suggestions(self, analysis_data: Dict[str, Any]) -> Dict[str, Any]:
        """生成传统建议（完全基于模板）"""
        # 提取分析结果
        root_cause_analysis = analysis_data.get("root_cause_analysis", {})
        risk_assessment = analysis_data.get("risk_assessment", {})
        pattern_analysis = analysis_data.get("pattern_analysis", {})
        graph_insights = analysis_data.get("graph_insights", {})
        
        # 生成不同类型的建议
        suggestions = {
            "root_cause_suggestions": self._generate_root_cause_suggestions(root_cause_analysis),
            "preventive_suggestions": self._generate_preventive_suggestions(analysis_data),
            "process_improvement_suggestions": self._generate_process_suggestions(analysis_data),
            "technical_suggestions": self._generate_technical_suggestions(analysis_data),
            "priority_suggestions": self._generate_priority_suggestions(analysis_data)
        }
        
        # 综合所有建议
        all_suggestions = []
        for category, suggestion_list in suggestions.items():
            all_suggestions.extend(suggestion_list)
        
        # 去重和排序
        unique_suggestions = self._deduplicate_suggestions(all_suggestions)
        prioritized_suggestions = self._prioritize_suggestions(unique_suggestions, analysis_data)
        
        # 生成实施计划
        implementation_plan = self._generate_implementation_plan(prioritized_suggestions)
        
        # 生成效果预测
        effect_prediction = self._predict_improvement_effects(prioritized_suggestions, analysis_data)
        
        return {
            "suggestions": prioritized_suggestions,
            "implementation_plan": implementation_plan,
            "effect_prediction": effect_prediction,
            "summary": self._generate_suggestion_summary(prioritized_suggestions),
            "llm_enhanced": False
        }
    
    def _generate_root_cause_suggestions(self, root_cause_analysis: Dict[str, Any]) -> List[Dict[str, Any]]:
        """生成根因解决建议"""
        suggestions = []
        
        root_causes = root_cause_analysis.get("root_causes", [])
        for cause in root_causes:
            cause_name = cause["cause"]
            confidence = cause["confidence"]
            severity = cause["severity"]
            
            if cause_name in self.improvement_templates["根因解决"]:
                template = self.improvement_templates["根因解决"][cause_name]
                
                suggestion = {
                    "id": f"root_cause_{cause_name}",
                    "type": "根因解决",
                    "title": template["title"],
                    "description": template["description"],
                    "root_cause": cause_name,
                    "confidence": confidence,
                    "severity": severity,
                    "priority": self._calculate_priority(confidence, severity, "高"),
                    "actions": template["actions"],
                    "timeline": template["timeline"],
                    "difficulty": template["difficulty"],
                    "expected_effect": template["expected_effect"],
                    "implementation_guidelines": self.improvement_templates["根因解决"][cause_name].get("guidelines", [])
                }
                
                suggestions.append(suggestion)
        
        return suggestions
    
    def _generate_preventive_suggestions(self, analysis_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """生成预防性建议"""
        suggestions = []
        
        # 基于风险等级生成预防建议
        risk_level = analysis_data.get("risk_assessment", {}).get("risk_level", "中")
        
        if risk_level in ["高", "严重"]:
            for prevention_type, template in self.improvement_templates["预防措施"].items():
                suggestion = {
                    "id": f"preventive_{prevention_type}",
                    "type": "预防措施",
                    "title": template["title"],
                    "description": template["description"],
                    "priority": "高",
                    "actions": template["actions"],
                    "timeline": template["timeline"],
                    "difficulty": template["difficulty"],
                    "expected_effect": template["expected_effect"],
                    "urgency": "高" if risk_level == "严重" else "中"
                }
                suggestions.append(suggestion)
        
        return suggestions
    
    def _generate_process_suggestions(self, analysis_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """生成流程改进建议"""
        suggestions = []
        
        # 基于问题模式生成流程建议
        pattern_stats = analysis_data.get("pattern_analysis", {}).get("statistics", {})
        frequent_patterns = pattern_stats.get("most_common_patterns", [])
        
        if len(frequent_patterns) > 3:
            for process_type, template in self.improvement_templates["流程优化"].items():
                suggestion = {
                    "id": f"process_{process_type}",
                    "type": "流程优化",
                    "title": template["title"],
                    "description": template["description"],
                    "priority": "中",
                    "actions": template["actions"],
                    "timeline": template["timeline"],
                    "difficulty": template["difficulty"],
                    "expected_effect": template["expected_effect"],
                    "trigger": "频繁问题模式"
                }
                suggestions.append(suggestion)
        
        return suggestions
    
    def _generate_technical_suggestions(self, analysis_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """生成技术改进建议"""
        suggestions = []
        
        # 基于知识图谱洞察生成技术建议
        graph_insights = analysis_data.get("graph_insights", {})
        critical_components = graph_insights.get("critical_components", [])
        
        for component in critical_components[:3]:  # 前3个关键组件
            component_name = component["component"]
            centrality_score = component["centrality_score"]
            
            suggestion = {
                "id": f"technical_{component_name}",
                "type": "技术优化",
                "title": f"优化关键组件：{component_name}",
                "description": f"组件{component_name}是关键节点，需要重点关注和优化",
                "priority": "高" if centrality_score > 0.5 else "中",
                "actions": [
                    f"对{component_name}进行深度分析",
                    "识别潜在的技术风险",
                    "制定优化和重构计划",
                    "加强监控和测试"
                ],
                "timeline": "2-4周",
                "difficulty": "中",
                "expected_effect": f"提高{component_name}的稳定性和性能",
                "centrality_score": centrality_score
            }
            suggestions.append(suggestion)
        
        return suggestions
    
    def _generate_priority_suggestions(self, analysis_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """生成优先级建议"""
        suggestions = []
        
        # 基于综合评估生成优先级建议
        risk_score = analysis_data.get("risk_assessment", {}).get("risk_score", 0)
        total_issues = analysis_data.get("pattern_analysis", {}).get("statistics", {}).get("total_texts", 0)
        
        if risk_score > 70 or total_issues > 20:
            suggestion = {
                "id": "priority_urgent",
                "type": "优先级管理",
                "title": "建立问题优先级管理机制",
                "description": "当前问题较多且风险较高，需要建立有效的优先级管理机制",
                "priority": "高",
                "actions": [
                    "建立问题分类和优先级标准",
                    "实施问题优先级评估流程",
                    "建立资源分配机制",
                    "建立优先级调整机制"
                ],
                "timeline": "1-2周",
                "difficulty": "中",
                "expected_effect": "提高问题处理效率，合理分配资源"
            }
            suggestions.append(suggestion)
        
        return suggestions
    
    def _calculate_priority(self, confidence: float, severity: str, base_priority: str) -> str:
        """计算建议优先级"""
        severity_scores = {"严重": 4, "高": 3, "中": 2, "低": 1}
        base_scores = {"高": 3, "中": 2, "低": 1}
        
        severity_score = severity_scores.get(severity, 2)
        base_score = base_scores.get(base_priority, 2)
        
        # 综合评分
        total_score = confidence * 0.4 + severity_score * 0.3 + base_score * 0.3
        
        if total_score >= 3.0:
            return "高"
        elif total_score >= 2.0:
            return "中"
        else:
            return "低"
    
    def _deduplicate_suggestions(self, suggestions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """去重建议"""
        seen_titles = set()
        unique_suggestions = []
        
        for suggestion in suggestions:
            title = suggestion["title"]
            if title not in seen_titles:
                seen_titles.add(title)
                unique_suggestions.append(suggestion)
            else:
                # 如果标题相同，合并行动项
                for existing in unique_suggestions:
                    if existing["title"] == title:
                        existing["actions"].extend(suggestion["actions"])
                        existing["actions"] = list(set(existing["actions"]))  # 去重
                        break
        
        return unique_suggestions
    
    def _prioritize_suggestions(self, suggestions: List[Dict[str, Any]], 
                              analysis_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """对建议进行优先级排序"""
        for suggestion in suggestions:
            # 计算综合优先级分数
            priority_score = self._calculate_priority_score(suggestion, analysis_data)
            suggestion["priority_score"] = priority_score
        
        # 按优先级分数排序
        suggestions.sort(key=lambda x: x["priority_score"], reverse=True)
        
        return suggestions
    
    def _calculate_priority_score(self, suggestion: Dict[str, Any], 
                                analysis_data: Dict[str, Any]) -> float:
        """计算优先级分数"""
        score = 0.0
        
        # 基础优先级分数
        priority_scores = {"高": 3, "中": 2, "低": 1}
        score += priority_scores.get(suggestion.get("priority", "中"), 2)
        
        # 置信度分数
        confidence = suggestion.get("confidence", 0.5)
        score += confidence * 2
        
        # 严重程度分数
        severity = suggestion.get("severity", "中")
        severity_scores = {"严重": 4, "高": 3, "中": 2, "低": 1}
        score += severity_scores.get(severity, 2)
        
        # 紧急程度分数
        urgency = suggestion.get("urgency", "中")
        urgency_scores = {"高": 3, "中": 2, "低": 1}
        score += urgency_scores.get(urgency, 2)
        
        # 实施难度调整（难度越低，优先级越高）
        difficulty = suggestion.get("difficulty", "中")
        difficulty_scores = {"低": 1, "中": 2, "高": 3}
        score -= difficulty_scores.get(difficulty, 2) * 0.2
        
        return max(score, 0.1)  # 确保分数为正
    
    def _generate_implementation_plan(self, suggestions: List[Dict[str, Any]]) -> Dict[str, Any]:
        """生成实施计划"""
        # 按优先级分组
        high_priority = [s for s in suggestions if s["priority"] == "高"]
        medium_priority = [s for s in suggestions if s["priority"] == "中"]
        low_priority = [s for s in suggestions if s["priority"] == "低"]
        
        # 生成时间线
        timeline = self._create_implementation_timeline(suggestions)
        
        # 生成资源需求
        resource_requirements = self._calculate_resource_requirements(suggestions)
        
        return {
            "high_priority_items": high_priority[:5],  # 前5个高优先级
            "medium_priority_items": medium_priority[:10],  # 前10个中优先级
            "low_priority_items": low_priority[:5],  # 前5个低优先级
            "timeline": timeline,
            "resource_requirements": resource_requirements,
            "total_items": len(suggestions),
            "estimated_duration": self._estimate_total_duration(suggestions)
        }
    
    def _create_implementation_timeline(self, suggestions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """创建实施时间线"""
        timeline = []
        current_date = datetime.now()
        
        for i, suggestion in enumerate(suggestions[:10]):  # 前10个建议
            timeline_item = {
                "suggestion_id": suggestion["id"],
                "title": suggestion["title"],
                "priority": suggestion["priority"],
                "start_date": current_date.strftime("%Y-%m-%d"),
                "duration": suggestion.get("timeline", "1-2周"),
                "status": "待开始"
            }
            
            # 根据优先级调整开始时间
            if suggestion["priority"] == "高":
                timeline.append(timeline_item)
            elif suggestion["priority"] == "中":
                current_date += timedelta(days=7)
                timeline.append(timeline_item)
            else:
                current_date += timedelta(days=14)
                timeline.append(timeline_item)
        
        return timeline
    
    def _calculate_resource_requirements(self, suggestions: List[Dict[str, Any]]) -> Dict[str, Any]:
        """计算资源需求"""
        total_effort = 0
        skill_requirements = Counter()
        difficulty_distribution = Counter()
        
        for suggestion in suggestions:
            # 估算工作量
            difficulty = suggestion.get("difficulty", "中")
            difficulty_effort = {"低": 1, "中": 2, "高": 3}
            effort = difficulty_effort.get(difficulty, 2)
            total_effort += effort
            
            difficulty_distribution[difficulty] += 1
            
            # 技能需求
            suggestion_type = suggestion.get("type", "")
            if suggestion_type in ["根因解决", "技术优化"]:
                skill_requirements["技术专家"] += 1
            elif suggestion_type in ["流程优化", "优先级管理"]:
                skill_requirements["流程专家"] += 1
            elif suggestion_type in ["预防措施"]:
                skill_requirements["质量专家"] += 1
        
        return {
            "total_effort": total_effort,
            "estimated_team_size": max(2, total_effort // 10),
            "skill_requirements": dict(skill_requirements),
            "difficulty_distribution": dict(difficulty_distribution),
            "estimated_cost": total_effort * 1000  # 假设每个工作量单位1000元
        }
    
    def _estimate_total_duration(self, suggestions: List[Dict[str, Any]]) -> str:
        """估算总实施时间"""
        total_weeks = 0
        
        for suggestion in suggestions:
            timeline = suggestion.get("timeline", "1-2周")
            if "周" in timeline:
                try:
                    # 提取数字部分
                    import re
                    numbers = re.findall(r'\d+', timeline)
                    if numbers:
                        weeks = int(numbers[0])
                        total_weeks += weeks
                except (ValueError, IndexError):
                    # 如果解析失败，使用默认值
                    total_weeks += 2
        
        if total_weeks <= 4:
            return "1个月"
        elif total_weeks <= 12:
            return "3个月"
        elif total_weeks <= 24:
            return "6个月"
        else:
            return "1年"
    
    def _predict_improvement_effects(self, suggestions: List[Dict[str, Any]], 
                                   analysis_data: Dict[str, Any]) -> Dict[str, Any]:
        """预测改进效果"""
        current_risk_score = analysis_data.get("risk_assessment", {}).get("risk_score", 50)
        current_issue_count = analysis_data.get("pattern_analysis", {}).get("statistics", {}).get("total_texts", 0)
        
        # 基于建议类型预测效果
        risk_reduction = 0
        issue_reduction = 0
        quality_improvement = 0
        
        for suggestion in suggestions:
            suggestion_type = suggestion.get("type", "")
            priority = suggestion.get("priority", "中")
            
            # 根据建议类型和优先级计算效果
            if suggestion_type == "根因解决":
                if priority == "高":
                    risk_reduction += 15
                    issue_reduction += 20
                    quality_improvement += 25
                elif priority == "中":
                    risk_reduction += 10
                    issue_reduction += 15
                    quality_improvement += 20
                else:
                    risk_reduction += 5
                    issue_reduction += 10
                    quality_improvement += 15
            
            elif suggestion_type == "预防措施":
                risk_reduction += 10
                issue_reduction += 15
                quality_improvement += 20
            
            elif suggestion_type == "流程优化":
                risk_reduction += 8
                issue_reduction += 12
                quality_improvement += 15
            
            elif suggestion_type == "技术优化":
                risk_reduction += 12
                issue_reduction += 18
                quality_improvement += 22
        
        # 计算预测值
        predicted_risk_score = max(0, current_risk_score - risk_reduction)
        predicted_issue_count = max(0, current_issue_count - int(current_issue_count * issue_reduction / 100))
        predicted_quality_score = min(100, 50 + quality_improvement)
        
        return {
            "current_state": {
                "risk_score": current_risk_score,
                "issue_count": current_issue_count,
                "quality_score": 50
            },
            "predicted_state": {
                "risk_score": predicted_risk_score,
                "issue_count": predicted_issue_count,
                "quality_score": predicted_quality_score
            },
            "improvements": {
                "risk_reduction": risk_reduction,
                "issue_reduction": issue_reduction,
                "quality_improvement": quality_improvement
            },
            "confidence": min(0.9, len(suggestions) / 20)  # 基于建议数量的置信度
        }
    
    def _generate_suggestion_summary(self, suggestions: List[Dict[str, Any]]) -> Dict[str, Any]:
        """生成建议摘要"""
        total_suggestions = len(suggestions)
        high_priority_count = len([s for s in suggestions if s["priority"] == "高"])
        medium_priority_count = len([s for s in suggestions if s["priority"] == "中"])
        low_priority_count = len([s for s in suggestions if s["priority"] == "低"])
        
        # 按类型统计
        type_distribution = Counter(s["type"] for s in suggestions)
        
        # 按难度统计
        difficulty_distribution = Counter(s.get("difficulty", "中") for s in suggestions)
        
        return {
            "total_suggestions": total_suggestions,
            "priority_distribution": {
                "高": high_priority_count,
                "中": medium_priority_count,
                "低": low_priority_count
            },
            "type_distribution": dict(type_distribution),
            "difficulty_distribution": dict(difficulty_distribution),
            "key_recommendations": [
                s["title"] for s in suggestions[:5]
            ]
        }
    
    def generate_personalized_suggestions(self, analysis_data: Dict[str, Any], 
                                        user_preferences: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        生成个性化改进建议（基于LLM）
        
        Args:
            analysis_data: 分析数据
            user_preferences: 用户偏好设置
            
        Returns:
            个性化建议结果
        """
        try:
            # 构建个性化上下文
            personalized_context = {
                "analysis_data": analysis_data,
                "user_preferences": user_preferences or {},
                "organization_context": {
                    "team_size": user_preferences.get("team_size", "中等"),
                    "budget_level": user_preferences.get("budget_level", "中等"),
                    "timeline_preference": user_preferences.get("timeline_preference", "中等"),
                    "focus_areas": user_preferences.get("focus_areas", ["质量", "效率", "稳定性"]),
                    "team_capabilities": user_preferences.get("team_capabilities", [])
                }
            }
            
            # 使用LLM生成个性化建议
            llm_result = llm_client.generate_personalized_improvement_suggestions(personalized_context)
            
            suggestions = llm_result.get("suggestions", [])
            
            # 如果LLM没有生成建议，使用传统方法并应用个性化调整
            if not suggestions:
                print("LLM个性化建议生成失败，使用传统方法并应用个性化调整")
                traditional_result = self._generate_traditional_suggestions(analysis_data)
                suggestions = traditional_result['suggestions']
                
                # 应用个性化调整
                suggestions = self._apply_personalization_filters(suggestions, user_preferences)
            
            # 个性化优先级排序
            personalized_context_for_priority = {
                "risk_level": analysis_data.get("risk_assessment", {}).get("risk_level", "中"),
                "user_preferences": user_preferences or {},
                "team_capabilities": user_preferences.get("team_capabilities", [])
            }
            
            # 尝试使用LLM进行优先级排序，如果失败则使用传统方法
            try:
                prioritized_suggestions = llm_client.prioritize_suggestions(suggestions, personalized_context_for_priority)
            except Exception as e:
                print(f"LLM优先级排序失败，使用传统方法: {e}")
                prioritized_suggestions = self._prioritize_suggestions(suggestions, analysis_data)
            
            return {
                "suggestions": prioritized_suggestions,
                "personalization_applied": True,
                "user_preferences": user_preferences,
                "summary": self._generate_suggestion_summary(prioritized_suggestions)
            }
            
        except Exception as e:
            print(f"个性化建议生成失败: {e}")
            # 回退到标准建议生成并应用个性化调整
            traditional_result = self.generate_improvement_suggestions(analysis_data)
            if traditional_result and 'suggestions' in traditional_result:
                suggestions = traditional_result['suggestions']
                personalized_suggestions = self._apply_personalization_filters(suggestions, user_preferences)
                
                return {
                    "suggestions": personalized_suggestions,
                    "personalization_applied": True,
                    "user_preferences": user_preferences,
                    "summary": self._generate_suggestion_summary(personalized_suggestions)
                }
            else:
                # 最后的备用方案
                return self._generate_fallback_personalized_suggestions(analysis_data, user_preferences)
    
    def _apply_personalization_filters(self, suggestions: List[Dict[str, Any]], 
                                     user_preferences: Dict[str, Any]) -> List[Dict[str, Any]]:
        """应用个性化过滤和调整"""
        if not user_preferences:
            return suggestions
        
        filtered_suggestions = []
        
        for suggestion in suggestions:
            # 根据团队规模调整
            team_size = user_preferences.get("team_size", "中等")
            if team_size == "小型" and suggestion.get("difficulty") == "高":
                # 小型团队跳过高难度建议
                continue
            elif team_size == "大型" and suggestion.get("difficulty") == "低":
                # 大型团队可以处理更复杂的建议
                suggestion["priority"] = "中" if suggestion.get("priority") == "低" else suggestion.get("priority")
            
            # 根据预算水平调整
            budget_level = user_preferences.get("budget_level", "中等")
            if budget_level == "有限" and "成本" in suggestion.get("description", ""):
                # 预算有限时降低成本相关建议的优先级
                if suggestion.get("priority") == "高":
                    suggestion["priority"] = "中"
            elif budget_level == "充足":
                # 预算充足时可以提高建议优先级
                if suggestion.get("priority") == "中":
                    suggestion["priority"] = "高"
            
            # 根据关注领域调整
            focus_areas = user_preferences.get("focus_areas", [])
            if focus_areas:
                suggestion_type = suggestion.get("type", "")
                if any(area in suggestion_type for area in focus_areas):
                    # 提高关注领域相关建议的优先级
                    if suggestion.get("priority") == "中":
                        suggestion["priority"] = "高"
                    elif suggestion.get("priority") == "低":
                        suggestion["priority"] = "中"
            
            # 根据时间偏好调整
            timeline_preference = user_preferences.get("timeline_preference", "中等")
            if timeline_preference == "快速":
                # 快速实施偏好，优先短期建议
                if "周" in suggestion.get("timeline", ""):
                    weeks = int(''.join(filter(str.isdigit, suggestion.get("timeline", "0"))))
                    if weeks > 2:
                        suggestion["priority"] = "低"
            elif timeline_preference == "充分":
                # 充分时间偏好，可以接受长期建议
                if suggestion.get("priority") == "中":
                    suggestion["priority"] = "高"
            
            # 添加个性化标记
            suggestion["personalized"] = True
            suggestion["personalization_reason"] = f"根据{team_size}团队规模和{budget_level}预算水平调整"
            
            filtered_suggestions.append(suggestion)
        
        return filtered_suggestions
    
    def _generate_fallback_personalized_suggestions(self, analysis_data: Dict[str, Any], 
                                                  user_preferences: Dict[str, Any]) -> Dict[str, Any]:
        """生成备用个性化建议"""
        # 使用传统方法生成基础建议
        traditional_result = self._generate_traditional_suggestions(analysis_data)
        suggestions = traditional_result.get("suggestions", [])
        
        # 应用个性化调整
        personalized_suggestions = self._apply_personalization_filters(suggestions, user_preferences)
        
        # 添加个性化建议
        personalized_suggestions.extend(self._generate_personalized_additional_suggestions(user_preferences))
        
        return {
            "suggestions": personalized_suggestions,
            "personalization_applied": True,
            "user_preferences": user_preferences,
            "summary": self._generate_suggestion_summary(personalized_suggestions),
            "fallback_mode": True
        }
    
    def _generate_personalized_additional_suggestions(self, user_preferences: Dict[str, Any]) -> List[Dict[str, Any]]:
        """生成额外的个性化建议"""
        additional_suggestions = []
        
        team_size = user_preferences.get("team_size", "中等")
        budget_level = user_preferences.get("budget_level", "中等")
        focus_areas = user_preferences.get("focus_areas", [])
        
        # 根据团队规模添加建议
        if team_size == "小型":
            additional_suggestions.append({
                "id": "personalized_small_team_1",
                "type": "团队管理",
                "title": "建立轻量级开发流程",
                "description": "针对小型团队，建立简化的开发流程和沟通机制",
                "priority": "高",
                "actions": [
                    "建立每日站会制度",
                    "简化代码审查流程",
                    "使用轻量级项目管理工具"
                ],
                "timeline": "1周",
                "difficulty": "低",
                "expected_effect": "提高团队协作效率",
                "personalized": True,
                "personalization_reason": "针对小型团队优化"
            })
        elif team_size == "大型":
            additional_suggestions.append({
                "id": "personalized_large_team_1",
                "type": "团队管理",
                "title": "建立分层管理体系",
                "description": "针对大型团队，建立分层管理和协调机制",
                "priority": "中",
                "actions": [
                    "建立技术委员会",
                    "实施代码所有权制度",
                    "建立跨团队协调机制"
                ],
                "timeline": "2-3周",
                "difficulty": "中",
                "expected_effect": "提高大型团队协作效率",
                "personalized": True,
                "personalization_reason": "针对大型团队优化"
            })
        
        # 根据预算水平添加建议
        if budget_level == "有限":
            additional_suggestions.append({
                "id": "personalized_limited_budget_1",
                "type": "成本控制",
                "title": "优化资源使用",
                "description": "在预算有限的情况下，优化现有资源使用",
                "priority": "高",
                "actions": [
                    "审查现有工具和服务的必要性",
                    "优化云资源使用",
                    "建立成本监控机制"
                ],
                "timeline": "1-2周",
                "difficulty": "低",
                "expected_effect": "降低运营成本",
                "personalized": True,
                "personalization_reason": "针对有限预算优化"
            })
        
        # 根据关注领域添加建议
        if "质量" in focus_areas:
            additional_suggestions.append({
                "id": "personalized_quality_focus_1",
                "type": "质量保证",
                "title": "建立质量文化",
                "description": "建立全员质量意识和文化",
                "priority": "中",
                "actions": [
                    "开展质量培训",
                    "建立质量奖励机制",
                    "定期进行质量回顾"
                ],
                "timeline": "2-4周",
                "difficulty": "中",
                "expected_effect": "提升整体质量水平",
                "personalized": True,
                "personalization_reason": "针对质量关注领域"
            })
        
        return additional_suggestions
    
    def generate_adaptive_suggestions(self, analysis_data: Dict[str, Any], 
                                    historical_feedback: List[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        生成自适应改进建议（基于历史反馈学习）
        
        Args:
            analysis_data: 分析数据
            historical_feedback: 历史反馈数据
            
        Returns:
            自适应建议结果
        """
        try:
            # 构建学习上下文
            learning_context = {
                "analysis_data": analysis_data,
                "historical_feedback": historical_feedback or [],
                "learning_insights": self._extract_learning_insights(historical_feedback)
            }
            
            # 使用LLM生成自适应建议
            llm_result = llm_client.generate_adaptive_improvement_suggestions(learning_context)
            
            suggestions = llm_result.get("suggestions", [])
            
            # 如果LLM没有生成建议，使用传统方法并应用自适应调整
            if not suggestions:
                print("LLM自适应建议生成失败，使用传统方法并应用自适应调整")
                traditional_result = self._generate_traditional_suggestions(analysis_data)
                suggestions = traditional_result['suggestions']
            
            # 基于历史反馈调整建议
            adapted_suggestions = self._adapt_suggestions_based_on_feedback(suggestions, historical_feedback)
            
            # 添加学习洞察建议
            learning_suggestions = self._generate_learning_based_suggestions(historical_feedback)
            adapted_suggestions.extend(learning_suggestions)
            
            return {
                "suggestions": adapted_suggestions,
                "adaptation_applied": True,
                "learning_insights": learning_context["learning_insights"],
                "summary": self._generate_suggestion_summary(adapted_suggestions)
            }
            
        except Exception as e:
            print(f"自适应建议生成失败: {e}")
            # 回退到标准建议生成并应用自适应调整
            traditional_result = self.generate_improvement_suggestions(analysis_data)
            if traditional_result and 'suggestions' in traditional_result:
                suggestions = traditional_result['suggestions']
                adapted_suggestions = self._adapt_suggestions_based_on_feedback(suggestions, historical_feedback)
                
                # 添加学习洞察建议
                learning_suggestions = self._generate_learning_based_suggestions(historical_feedback)
                adapted_suggestions.extend(learning_suggestions)
                
                return {
                    "suggestions": adapted_suggestions,
                    "adaptation_applied": True,
                    "learning_insights": self._extract_learning_insights(historical_feedback),
                    "summary": self._generate_suggestion_summary(adapted_suggestions),
                    "fallback_mode": True
                }
            else:
                # 最后的备用方案
                return self._generate_fallback_adaptive_suggestions(analysis_data, historical_feedback)
    
    def _generate_learning_based_suggestions(self, historical_feedback: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """基于学习洞察生成额外建议"""
        if not historical_feedback:
            return []
        
        learning_suggestions = []
        
        # 分析成功模式
        successful_approaches = [f for f in historical_feedback if f.get("success", False)]
        failed_approaches = [f for f in historical_feedback if not f.get("success", True)]
        
        # 基于成功模式生成建议
        if successful_approaches:
            for approach in successful_approaches[:2]:  # 最多2个
                suggestion = {
                    "id": f"learning_success_{approach.get('type', 'unknown')}",
                    "type": "学习建议",
                    "title": f"继续使用{approach.get('approach', '成功方法')}",
                    "description": f"基于历史成功经验，建议继续使用{approach.get('method', '该方法')}",
                    "priority": "高",
                    "actions": [
                        f"继续实施{approach.get('approach', '成功方法')}",
                        f"优化{approach.get('method', '该方法')}的实施流程",
                        "监控效果并持续改进"
                    ],
                    "timeline": "持续",
                    "difficulty": "低",
                    "expected_effect": f"基于历史{approach.get('effectiveness', 0.8):.1%}的效果",
                    "learning_based": True,
                    "source_approach": approach.get('approach', ''),
                    "success_rate": approach.get('effectiveness', 0.8)
                }
                learning_suggestions.append(suggestion)
        
        # 基于失败模式生成建议
        if failed_approaches:
            for approach in failed_approaches[:2]:  # 最多2个
                suggestion = {
                    "id": f"learning_failure_{approach.get('type', 'unknown')}",
                    "type": "学习建议",
                    "title": f"避免使用{approach.get('approach', '失败方法')}",
                    "description": f"基于历史失败经验，建议避免或改进{approach.get('method', '该方法')}",
                    "priority": "中",
                    "actions": [
                        f"停止使用{approach.get('approach', '失败方法')}",
                        f"寻找{approach.get('method', '该方法')}的替代方案",
                        "分析失败原因并制定改进计划"
                    ],
                    "timeline": "立即",
                    "difficulty": "中",
                    "expected_effect": "避免重复失败，提高成功率",
                    "learning_based": True,
                    "source_approach": approach.get('approach', ''),
                    "failure_rate": 1 - approach.get('effectiveness', 0.3)
                }
                learning_suggestions.append(suggestion)
        
        return learning_suggestions
    
    def _generate_fallback_adaptive_suggestions(self, analysis_data: Dict[str, Any], 
                                              historical_feedback: List[Dict[str, Any]]) -> Dict[str, Any]:
        """生成备用自适应建议"""
        # 使用传统方法生成基础建议
        traditional_result = self._generate_traditional_suggestions(analysis_data)
        suggestions = traditional_result.get("suggestions", [])
        
        # 应用自适应调整
        adapted_suggestions = self._adapt_suggestions_based_on_feedback(suggestions, historical_feedback)
        
        # 添加学习洞察建议
        learning_suggestions = self._generate_learning_based_suggestions(historical_feedback)
        adapted_suggestions.extend(learning_suggestions)
        
        return {
            "suggestions": adapted_suggestions,
            "adaptation_applied": True,
            "learning_insights": self._extract_learning_insights(historical_feedback),
            "summary": self._generate_suggestion_summary(adapted_suggestions),
            "fallback_mode": True
        }
    
    def _extract_learning_insights(self, historical_feedback: List[Dict[str, Any]]) -> Dict[str, Any]:
        """从历史反馈中提取学习洞察"""
        if not historical_feedback:
            return {}
        
        insights = {
            "successful_patterns": [],
            "failed_patterns": [],
            "preferred_approaches": [],
            "avoided_approaches": []
        }
        
        for feedback in historical_feedback:
            if feedback.get("success", False):
                insights["successful_patterns"].append(feedback.get("approach", ""))
                insights["preferred_approaches"].append(feedback.get("method", ""))
            else:
                insights["failed_patterns"].append(feedback.get("approach", ""))
                insights["avoided_approaches"].append(feedback.get("method", ""))
        
        return insights
    
    def _adapt_suggestions_based_on_feedback(self, suggestions: List[Dict[str, Any]], 
                                           historical_feedback: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """基于历史反馈调整建议"""
        if not historical_feedback:
            return suggestions
        
        # 简单的调整逻辑：降低失败方法的优先级，提高成功方法的优先级
        for suggestion in suggestions:
            suggestion_type = suggestion.get("type", "")
            approach = suggestion.get("approach", "")
            
            # 检查是否有相关的失败反馈
            failed_feedback = [f for f in historical_feedback 
                             if not f.get("success", True) and 
                             (suggestion_type in f.get("type", "") or approach in f.get("method", ""))]
            
            if failed_feedback:
                # 降低优先级
                if suggestion.get("priority") == "高":
                    suggestion["priority"] = "中"
                elif suggestion.get("priority") == "中":
                    suggestion["priority"] = "低"
                suggestion["adaptation_note"] = "基于历史反馈调整优先级"
            
            # 检查是否有相关的成功反馈
            success_feedback = [f for f in historical_feedback 
                              if f.get("success", False) and 
                              (suggestion_type in f.get("type", "") or approach in f.get("method", ""))]
            
            if success_feedback:
                suggestion["adaptation_note"] = "基于历史成功经验推荐"
        
        return suggestions


# 创建全局改进建议生成器实例
improvement_generator = ImprovementSuggestionGenerator()
