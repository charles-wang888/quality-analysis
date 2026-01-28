"""
知识图谱分析器 - 基于Graphiti构建的图谱进行质量关联分析
"""
import networkx as nx
import numpy as np
from typing import Dict, List, Any, Tuple, Optional
from collections import Counter, defaultdict
import matplotlib.pyplot as plt
import seaborn as sns
from knowledge_graph.graph_builder import graph_builder


class GraphAnalyzer:
    """知识图谱分析器"""
    
    def __init__(self, graph_builder_instance=None):
        self.graph_builder = graph_builder_instance or graph_builder
        self.graph = self.graph_builder.graph
        self.entities = self.graph_builder.entities
        self.relationships = self.graph_builder.relationships
    
    def find_quality_patterns(self) -> Dict[str, Any]:
        """
        发现质量问题模式
        
        Returns:
            质量模式分析结果
        """
        patterns = {
            "frequent_causes": self._find_frequent_causes(),
            "common_solutions": self._find_common_solutions(),
            "problem_clusters": self._find_problem_clusters(),
            "critical_components": self._find_critical_components(),
            "solution_effectiveness": self._analyze_solution_effectiveness()
        }
        
        return patterns
    
    def _find_frequent_causes(self) -> List[Dict[str, Any]]:
        """找出频繁出现的根本原因"""
        cause_frequency = Counter()
        cause_issues = defaultdict(list)
        
        for rel in self.relationships:
            if rel["type"] == "由原因导致":
                source_id = rel["source"]
                target_id = rel["target"]
                
                if (self.entities[source_id]["type"] == "质量问题" and 
                    self.entities[target_id]["type"] == "根本原因"):
                    cause_name = self.entities[target_id]["properties"]["name"]
                    cause_frequency[cause_name] += 1
                    cause_issues[cause_name].append(source_id)
        
        frequent_causes = []
        for cause, frequency in cause_frequency.most_common(10):
            frequent_causes.append({
                "cause": cause,
                "frequency": frequency,
                "affected_issues": cause_issues[cause],
                "cause_type": self.entities[target_id]["properties"].get("type", "未知")
            })
        
        return frequent_causes
    
    def _find_common_solutions(self) -> List[Dict[str, Any]]:
        """找出常用解决方案"""
        solution_frequency = Counter()
        solution_issues = defaultdict(list)
        
        for rel in self.relationships:
            if rel["type"] == "可通过解决":
                source_id = rel["source"]
                target_id = rel["target"]
                
                if (self.entities[source_id]["type"] == "质量问题" and 
                    self.entities[target_id]["type"] == "解决方案"):
                    solution_name = self.entities[target_id]["properties"]["name"]
                    solution_frequency[solution_name] += 1
                    solution_issues[solution_name].append(source_id)
        
        common_solutions = []
        for solution, frequency in solution_frequency.most_common(10):
            common_solutions.append({
                "solution": solution,
                "frequency": frequency,
                "applied_issues": solution_issues[solution],
                "solution_type": self.entities[target_id]["properties"].get("type", "未知")
            })
        
        return common_solutions
    
    def _find_problem_clusters(self) -> List[Dict[str, Any]]:
        """发现问题聚类"""
        # 使用社区检测算法
        try:
            communities = nx.community.greedy_modularity_communities(self.graph.to_undirected())
        except:
            # 如果社区检测失败，使用连通组件
            communities = list(nx.weakly_connected_components(self.graph))
        
        clusters = []
        for i, community in enumerate(communities):
            if len(community) < 2:
                continue
                
            # 分析聚类中的问题
            issues = [node for node in community 
                     if self.entities[node]["type"] == "质量问题"]
            
            if not issues:
                continue
            
            # 分析聚类的特征
            cluster_causes = set()
            cluster_solutions = set()
            cluster_components = set()
            
            for issue_id in issues:
                # 找出与此问题相关的根因
                for rel in self.relationships:
                    if (rel["source"] == issue_id and 
                        self.entities[rel["target"]]["type"] == "根本原因"):
                        cluster_causes.add(self.entities[rel["target"]]["properties"]["name"])
                
                # 找出与此问题相关的解决方案
                for rel in self.relationships:
                    if (rel["source"] == issue_id and 
                        self.entities[rel["target"]]["type"] == "解决方案"):
                        cluster_solutions.add(self.entities[rel["target"]]["properties"]["name"])
                
                # 找出与此问题相关的组件
                for rel in self.relationships:
                    if (rel["source"] == issue_id and 
                        self.entities[rel["target"]]["type"] == "技术组件"):
                        cluster_components.add(self.entities[rel["target"]]["properties"]["name"])
            
            clusters.append({
                "cluster_id": i,
                "size": len(community),
                "issues": issues,
                "common_causes": list(cluster_causes),
                "common_solutions": list(cluster_solutions),
                "affected_components": list(cluster_components),
                "cohesion_score": self._calculate_cluster_cohesion(community)
            })
        
        return clusters
    
    def _calculate_cluster_cohesion(self, community: set) -> float:
        """计算聚类内聚性"""
        if len(community) < 2:
            return 0.0
        
        subgraph = self.graph.subgraph(community)
        internal_edges = subgraph.number_of_edges()
        possible_edges = len(community) * (len(community) - 1)
        
        return internal_edges / possible_edges if possible_edges > 0 else 0.0
    
    def _find_critical_components(self) -> List[Dict[str, Any]]:
        """找出关键组件"""
        component_centrality = {}
        
        for entity_id, entity in self.entities.items():
            if entity["type"] == "技术组件":
                # 计算中心性指标
                try:
                    betweenness = nx.betweenness_centrality(self.graph)[entity_id]
                    closeness = nx.closeness_centrality(self.graph)[entity_id]
                    pagerank = nx.pagerank(self.graph)[entity_id]
                    
                    # 综合评分
                    centrality_score = (betweenness * 0.4 + 
                                      closeness * 0.3 + 
                                      pagerank * 0.3)
                    
                    component_centrality[entity_id] = {
                        "component": entity["properties"]["name"],
                        "betweenness_centrality": betweenness,
                        "closeness_centrality": closeness,
                        "pagerank": pagerank,
                        "centrality_score": centrality_score,
                        "affected_issues": self._get_affected_issues(entity_id)
                    }
                except:
                    continue
        
        # 按中心性排序
        critical_components = sorted(
            component_centrality.values(),
            key=lambda x: x["centrality_score"],
            reverse=True
        )
        
        return critical_components[:10]
    
    def _get_affected_issues(self, component_id: str) -> List[str]:
        """获取受影响的问題"""
        affected_issues = []
        for rel in self.relationships:
            if (rel["target"] == component_id and 
                self.entities[rel["source"]]["type"] == "质量问题"):
                affected_issues.append(rel["source"])
        return affected_issues
    
    def _analyze_solution_effectiveness(self) -> Dict[str, Any]:
        """分析解决方案有效性"""
        solution_stats = defaultdict(lambda: {
            "total_applications": 0,
            "successful_applications": 0,
            "effectiveness_rate": 0.0,
            "applied_issues": []
        })
        
        for rel in self.relationships:
            if rel["type"] == "可通过解决":
                source_id = rel["source"]
                target_id = rel["target"]
                
                if (self.entities[source_id]["type"] == "质量问题" and 
                    self.entities[target_id]["type"] == "解决方案"):
                    solution_name = self.entities[target_id]["properties"]["name"]
                    solution_stats[solution_name]["total_applications"] += 1
                    solution_stats[solution_name]["applied_issues"].append(source_id)
                    
                    # 假设如果问题状态为"已解决"，则解决方案有效
                    issue_status = self.entities[source_id]["properties"].get("status", "")
                    if issue_status == "已解决":
                        solution_stats[solution_name]["successful_applications"] += 1
        
        # 计算有效性
        for solution, stats in solution_stats.items():
            if stats["total_applications"] > 0:
                stats["effectiveness_rate"] = (stats["successful_applications"] / 
                                             stats["total_applications"])
        
        return dict(solution_stats)
    
    def analyze_quality_trends(self) -> Dict[str, Any]:
        """
        分析质量趋势
        
        Returns:
            质量趋势分析结果
        """
        # 按时间分析问题分布
        time_analysis = self._analyze_temporal_patterns()
        
        # 按严重程度分析
        severity_analysis = self._analyze_severity_patterns()
        
        # 按类别分析
        category_analysis = self._analyze_category_patterns()
        
        return {
            "temporal_patterns": time_analysis,
            "severity_patterns": severity_analysis,
            "category_patterns": category_analysis,
            "overall_trend": self._calculate_overall_trend()
        }
    
    def _analyze_temporal_patterns(self) -> Dict[str, Any]:
        """分析时间模式"""
        issues_by_time = defaultdict(int)
        issues_by_month = defaultdict(int)
        
        for entity in self.entities.values():
            if entity["type"] == "质量问题":
                created_time = entity["properties"].get("created_time", "")
                if created_time:
                    try:
                        from datetime import datetime
                        dt = datetime.fromisoformat(created_time.replace('Z', '+00:00'))
                        issues_by_time[dt.date()] += 1
                        month_key = f"{dt.year}-{dt.month:02d}"
                        issues_by_month[month_key] += 1
                    except:
                        continue
        
        return {
            "daily_distribution": dict(issues_by_time),
            "monthly_distribution": dict(issues_by_month),
            "peak_periods": self._find_peak_periods(issues_by_time)
        }
    
    def _find_peak_periods(self, time_distribution: Dict) -> List[Dict[str, Any]]:
        """找出问题高峰期"""
        if not time_distribution:
            return []
        
        sorted_times = sorted(time_distribution.items(), key=lambda x: x[1], reverse=True)
        peak_periods = []
        
        for date, count in sorted_times[:5]:
            peak_periods.append({
                "date": str(date),
                "issue_count": count,
                "severity": "高" if count > 3 else "中" if count > 1 else "低"
            })
        
        return peak_periods
    
    def _analyze_severity_patterns(self) -> Dict[str, Any]:
        """分析严重程度模式"""
        severity_distribution = Counter()
        severity_causes = defaultdict(list)
        
        for entity in self.entities.values():
            if entity["type"] == "质量问题":
                severity = entity["properties"].get("severity", "未知")
                severity_distribution[severity] += 1
                
                # 找出此严重程度问题的根因
                for rel in self.relationships:
                    if (rel["source"] == entity["id"] and 
                        self.entities[rel["target"]]["type"] == "根本原因"):
                        cause_name = self.entities[rel["target"]]["properties"]["name"]
                        severity_causes[severity].append(cause_name)
        
        return {
            "distribution": dict(severity_distribution),
            "common_causes_by_severity": {
                severity: Counter(causes).most_common(5) 
                for severity, causes in severity_causes.items()
            }
        }
    
    def _analyze_category_patterns(self) -> Dict[str, Any]:
        """分析类别模式"""
        category_distribution = Counter()
        category_solutions = defaultdict(list)
        
        for entity in self.entities.values():
            if entity["type"] == "质量问题":
                category = entity["properties"].get("category", "未知")
                category_distribution[category] += 1
                
                # 找出此类别问题的解决方案
                for rel in self.relationships:
                    if (rel["source"] == entity["id"] and 
                        self.entities[rel["target"]]["type"] == "解决方案"):
                        solution_name = self.entities[rel["target"]]["properties"]["name"]
                        category_solutions[category].append(solution_name)
        
        return {
            "distribution": dict(category_distribution),
            "common_solutions_by_category": {
                category: Counter(solutions).most_common(5) 
                for category, solutions in category_solutions.items()
            }
        }
    
    def _calculate_overall_trend(self) -> str:
        """计算整体趋势"""
        # 这里可以实现更复杂的趋势分析逻辑
        # 目前返回简单的状态
        total_issues = len([e for e in self.entities.values() if e["type"] == "质量问题"])
        
        if total_issues == 0:
            return "无数据"
        elif total_issues < 5:
            return "问题较少"
        elif total_issues < 20:
            return "问题适中"
        else:
            return "问题较多"
    
    def generate_quality_insights(self) -> Dict[str, Any]:
        """
        生成质量洞察
        
        Returns:
            质量洞察报告
        """
        patterns = self.find_quality_patterns()
        trends = self.analyze_quality_trends()
        
        insights = {
            "key_findings": self._extract_key_findings(patterns, trends),
            "recommendations": self._generate_recommendations(patterns, trends),
            "risk_assessment": self._assess_quality_risks(patterns, trends),
            "improvement_priorities": self._prioritize_improvements(patterns, trends)
        }
        
        return insights
    
    def _extract_key_findings(self, patterns: Dict, trends: Dict) -> List[str]:
        """提取关键发现"""
        findings = []
        
        # 频繁根因
        frequent_causes = patterns.get("frequent_causes", [])
        if frequent_causes:
            top_cause = frequent_causes[0]
            findings.append(f"最频繁的根本原因是'{top_cause['cause']}'，出现了{top_cause['frequency']}次")
        
        # 关键组件
        critical_components = patterns.get("critical_components", [])
        if critical_components:
            top_component = critical_components[0]
            findings.append(f"最关键的组件是'{top_component['component']}'，中心性得分为{top_component['centrality_score']:.3f}")
        
        # 问题聚类
        problem_clusters = patterns.get("problem_clusters", [])
        if len(problem_clusters) > 1:
            findings.append(f"发现了{len(problem_clusters)}个问题聚类，表明存在系统性问题")
        
        return findings
    
    def _generate_recommendations(self, patterns: Dict, trends: Dict) -> List[Dict[str, str]]:
        """生成改进建议"""
        recommendations = []
        
        # 基于频繁根因的建议
        frequent_causes = patterns.get("frequent_causes", [])
        for cause in frequent_causes[:3]:
            recommendations.append({
                "type": "根因解决",
                "priority": "高" if cause["frequency"] > 3 else "中",
                "title": f"解决频繁根因：{cause['cause']}",
                "description": f"该根因已出现{cause['frequency']}次，建议优先解决",
                "action": "制定专项改进计划，从源头解决问题"
            })
        
        # 基于关键组件的建议
        critical_components = patterns.get("critical_components", [])
        for component in critical_components[:2]:
            recommendations.append({
                "type": "组件优化",
                "priority": "高",
                "title": f"优化关键组件：{component['component']}",
                "description": f"该组件影响多个问题，中心性较高",
                "action": "加强监控和测试，提高组件稳定性"
            })
        
        return recommendations
    
    def _assess_quality_risks(self, patterns: Dict, trends: Dict) -> Dict[str, Any]:
        """评估质量风险"""
        risks = {
            "high_risk_areas": [],
            "risk_level": "低",
            "risk_factors": []
        }
        
        # 分析高风险区域
        frequent_causes = patterns.get("frequent_causes", [])
        for cause in frequent_causes:
            if cause["frequency"] > 3:
                risks["high_risk_areas"].append({
                    "area": cause["cause"],
                    "risk_level": "高",
                    "frequency": cause["frequency"]
                })
        
        # 确定整体风险级别
        if len(risks["high_risk_areas"]) > 2:
            risks["risk_level"] = "高"
        elif len(risks["high_risk_areas"]) > 0:
            risks["risk_level"] = "中"
        
        return risks
    
    def _prioritize_improvements(self, patterns: Dict, trends: Dict) -> List[Dict[str, Any]]:
        """确定改进优先级"""
        priorities = []
        
        # 基于频率和影响确定优先级
        frequent_causes = patterns.get("frequent_causes", [])
        for i, cause in enumerate(frequent_causes[:5]):
            priority_score = cause["frequency"] * (5 - i)  # 频率 * 排名权重
            priorities.append({
                "item": cause["cause"],
                "type": "根因",
                "priority_score": priority_score,
                "priority_level": "高" if priority_score > 10 else "中" if priority_score > 5 else "低"
            })
        
        # 按优先级排序
        priorities.sort(key=lambda x: x["priority_score"], reverse=True)
        
        return priorities


# 创建全局图谱分析器实例
graph_analyzer = GraphAnalyzer()
