"""
LLM客户端 - 与本地Ollama Qwen2.5:3b-32k模型交互
"""
import requests
import json
from typing import Dict, List, Any, Optional
from config import OLLAMA_BASE_URL, OLLAMA_MODEL


class LLMClient:
    """LLM客户端类，用于与Ollama Qwen2.5:3b-32k模型交互"""
    
    def __init__(self, base_url: str = OLLAMA_BASE_URL, model: str = OLLAMA_MODEL):
        self.base_url = base_url
        self.model = model
        self.chat_url = f"{base_url}/api/chat"
        self.generate_url = f"{base_url}/api/generate"
    
    def generate_text(self, prompt: str, system_prompt: str = "", **kwargs) -> str:
        """
        生成文本
        
        Args:
            prompt: 用户提示
            system_prompt: 系统提示
            **kwargs: 其他参数
            
        Returns:
            生成的文本
        """
        try:
            payload = {
                "model": self.model,
                "prompt": f"{system_prompt}\n\n{prompt}" if system_prompt else prompt,
                "stream": False,
                **kwargs
            }
            
            response = requests.post(self.generate_url, json=payload, timeout=60)
            response.raise_for_status()
            
            result = response.json()
            return result.get("response", "")
            
        except requests.exceptions.RequestException as e:
            print(f"LLM请求失败: {e}")
            return ""
    
    def chat(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """
        聊天对话
        
        Args:
            messages: 消息列表，格式为[{"role": "user", "content": "..."}]
            **kwargs: 其他参数
            
        Returns:
            模型回复
        """
        try:
            payload = {
                "model": self.model,
                "messages": messages,
                "stream": False,
                **kwargs
            }
            
            response = requests.post(self.chat_url, json=payload, timeout=60)
            response.raise_for_status()
            
            result = response.json()
            return result.get("message", {}).get("content", "")
            
        except requests.exceptions.RequestException as e:
            print(f"LLM聊天请求失败: {e}")
            return ""
    
    def analyze_quality_issue(self, issue_text: str) -> Dict[str, Any]:
        """
        分析质量问题文本
        
        Args:
            issue_text: 质量问题描述文本
            
        Returns:
            分析结果字典
        """
        system_prompt = """你是一个专业的质量分析专家。请分析以下质量问题文本，并返回JSON格式的分析结果。

分析维度包括：
1. 问题类型：功能缺陷、性能问题、安全漏洞、兼容性问题、用户体验问题、数据质量问题
2. 严重程度：低、中、高、严重
3. 关键词：提取3-5个关键词
4. 可能原因：分析可能的根本原因
5. 影响范围：评估问题的影响范围

请以JSON格式返回结果，格式如下：
{
    "problem_type": "问题类型",
    "severity": "严重程度",
    "keywords": ["关键词1", "关键词2", "关键词3"],
    "possible_causes": ["原因1", "原因2", "原因3"],
    "impact_scope": "影响范围描述",
    "confidence": 0.85
}"""

        prompt = f"请分析以下质量问题：\n\n{issue_text}"
        
        response = self.generate_text(prompt, system_prompt)
        
        try:
            # 尝试解析JSON响应
            if response.strip().startswith('{'):
                return json.loads(response)
            else:
                # 如果不是JSON格式，返回默认结构
                return {
                    "problem_type": "未知",
                    "severity": "中",
                    "keywords": [],
                    "possible_causes": [],
                    "impact_scope": "待分析",
                    "confidence": 0.5
                }
        except json.JSONDecodeError:
            return {
                "problem_type": "未知",
                "severity": "中", 
                "keywords": [],
                "possible_causes": [],
                "impact_scope": "待分析",
                "confidence": 0.5
            }
    
    def generate_root_cause_analysis(self, issue_text: str, context: str = "") -> Dict[str, Any]:
        """
        生成根因分析
        
        Args:
            issue_text: 问题描述
            context: 上下文信息
            
        Returns:
            根因分析结果
        """
        system_prompt = """你是一个专业的根因分析专家。请对以下质量问题进行深入的根因分析，并返回JSON格式的结果。

分析要求：
1. 识别直接原因和根本原因
2. 分析问题发生的环境因素
3. 评估人员、流程、技术等方面的影响
4. 提供根因分析的可信度评估

请以JSON格式返回结果：
{
    "direct_causes": ["直接原因1", "直接原因2"],
    "root_causes": ["根本原因1", "根本原因2"],
    "environmental_factors": ["环境因素1", "环境因素2"],
    "human_factors": ["人员因素1", "人员因素2"],
    "process_factors": ["流程因素1", "流程因素2"],
    "technical_factors": ["技术因素1", "技术因素2"],
    "confidence": 0.85,
    "analysis_summary": "分析总结"
}"""

        prompt = f"问题描述：{issue_text}\n\n上下文信息：{context}\n\n请进行根因分析："
        
        response = self.generate_text(prompt, system_prompt)
        
        try:
            if response.strip().startswith('{'):
                return json.loads(response)
            else:
                return {
                    "direct_causes": [],
                    "root_causes": [],
                    "environmental_factors": [],
                    "human_factors": [],
                    "process_factors": [],
                    "technical_factors": [],
                    "confidence": 0.5,
                    "analysis_summary": "分析失败"
                }
        except json.JSONDecodeError:
            return {
                "direct_causes": [],
                "root_causes": [],
                "environmental_factors": [],
                "human_factors": [],
                "process_factors": [],
                "technical_factors": [],
                "confidence": 0.5,
                "analysis_summary": "分析失败"
            }
    
    def generate_improvement_suggestions(self, analysis_result: Dict[str, Any]) -> List[Dict[str, str]]:
        """
        生成改进建议
        
        Args:
            analysis_result: 分析结果
            
        Returns:
            改进建议列表
        """
        system_prompt = """你是一个质量管理专家。基于质量问题的分析结果，请生成具体的改进建议。

建议要求：
1. 针对根本原因提出解决方案
2. 提供短期和长期改进措施
3. 考虑实施难度和预期效果
4. 建议要具体可操作

请以JSON格式返回建议列表：
[
    {
        "category": "建议类别",
        "title": "建议标题",
        "description": "详细描述",
        "priority": "高/中/低",
        "timeline": "实施时间",
        "expected_effect": "预期效果"
    }
]"""

        prompt = f"基于以下分析结果，请生成改进建议：\n\n{json.dumps(analysis_result, ensure_ascii=False, indent=2)}"
        
        response = self.generate_text(prompt, system_prompt)
        
        try:
            if response.strip().startswith('['):
                return json.loads(response)
            else:
                return []
        except json.JSONDecodeError:
            return []
    
    def generate_comprehensive_improvement_suggestions(self, analysis_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        生成综合改进建议
        
        Args:
            analysis_data: 包含根因分析、风险评估、模式分析等综合数据
            
        Returns:
            综合改进建议结果
        """
        system_prompt = """你是一个资深的软件质量管理和改进专家。请基于提供的综合分析数据，生成全面的质量改进建议。

分析数据包含：
1. 根因分析结果 - 识别的问题根本原因
2. 风险评估结果 - 当前风险等级和风险指标
3. 模式分析结果 - 问题模式和统计信息
4. 知识图谱洞察 - 关键组件和依赖关系

请生成以下类型的改进建议：
1. 根因解决建议 - 针对识别的根本原因
2. 预防性建议 - 防止类似问题再次发生
3. 流程改进建议 - 优化开发和质量保证流程
4. 技术优化建议 - 基于关键组件的技术改进
5. 优先级管理建议 - 建立有效的问题优先级管理

请以JSON格式返回结果：
{
    "suggestions": [
        {
            "id": "建议ID",
            "type": "建议类型",
            "title": "建议标题",
            "description": "详细描述",
            "root_cause": "关联的根因",
            "priority": "高/中/低",
            "urgency": "高/中/低",
            "confidence": 0.85,
            "severity": "严重/高/中/低",
            "actions": ["具体行动1", "具体行动2", "具体行动3"],
            "timeline": "实施时间",
            "difficulty": "高/中/低",
            "expected_effect": "预期效果描述",
            "resource_requirements": "资源需求",
            "success_metrics": ["成功指标1", "成功指标2"]
        }
    ],
    "implementation_plan": {
        "phases": [
            {
                "phase": "阶段名称",
                "duration": "持续时间",
                "suggestions": ["建议ID列表"],
                "dependencies": ["依赖关系"]
            }
        ],
        "resource_requirements": {
            "team_size": 5,
            "skills_needed": ["技能1", "技能2"],
            "estimated_cost": "成本估算"
        }
    },
    "effect_prediction": {
        "risk_reduction": 25,
        "issue_reduction": 30,
        "quality_improvement": 35,
        "confidence": 0.8
    }
}"""

        prompt = f"请基于以下综合分析数据生成质量改进建议：\n\n{json.dumps(analysis_data, ensure_ascii=False, indent=2)}"
        
        response = self.generate_text(prompt, system_prompt)
        
        try:
            if response.strip().startswith('{'):
                return json.loads(response)
            else:
                return {
                    "suggestions": [],
                    "implementation_plan": {"phases": [], "resource_requirements": {}},
                    "effect_prediction": {"risk_reduction": 0, "issue_reduction": 0, "quality_improvement": 0, "confidence": 0.5}
                }
        except json.JSONDecodeError:
            return {
                "suggestions": [],
                "implementation_plan": {"phases": [], "resource_requirements": {}},
                "effect_prediction": {"risk_reduction": 0, "issue_reduction": 0, "quality_improvement": 0, "confidence": 0.5}
            }
    
    def generate_personalized_improvement_suggestions(self, personalized_context: Dict[str, Any]) -> Dict[str, Any]:
        """
        生成个性化改进建议
        
        Args:
            personalized_context: 包含分析数据和用户偏好的个性化上下文
            
        Returns:
            个性化改进建议结果
        """
        system_prompt = """你是一个资深的软件质量管理和改进专家。请基于提供的分析数据和用户偏好，生成个性化的质量改进建议。

分析数据包含：
1. 根因分析结果 - 识别的问题根本原因
2. 风险评估结果 - 当前风险等级和风险指标
3. 模式分析结果 - 问题模式和统计信息
4. 知识图谱洞察 - 关键组件和依赖关系

用户偏好包含：
1. 团队规模 - 小型/中型/大型
2. 预算水平 - 有限/中等/充足
3. 时间偏好 - 快速/中等/充分
4. 关注领域 - 质量、效率、稳定性、安全性等
5. 团队能力 - 前端开发、后端开发、DevOps等

请根据用户偏好生成个性化的改进建议：
1. 根据团队规模调整建议的复杂度和实施方式
2. 根据预算水平调整成本相关建议的优先级
3. 根据时间偏好调整实施时间线
4. 根据关注领域重点生成相关建议
5. 根据团队能力调整技术建议的可行性

请以JSON格式返回结果：
{
    "suggestions": [
        {
            "id": "建议ID",
            "type": "建议类型",
            "title": "建议标题",
            "description": "详细描述",
            "root_cause": "关联的根因",
            "priority": "高/中/低",
            "urgency": "高/中/低",
            "confidence": 0.85,
            "severity": "严重/高/中/低",
            "actions": ["具体行动1", "具体行动2", "具体行动3"],
            "timeline": "实施时间",
            "difficulty": "高/中/低",
            "expected_effect": "预期效果描述",
            "resource_requirements": "资源需求",
            "success_metrics": ["成功指标1", "成功指标2"],
            "personalized": true,
            "personalization_reason": "个性化调整原因"
        }
    ],
    "implementation_plan": {
        "phases": [
            {
                "phase": "阶段名称",
                "duration": "持续时间",
                "suggestions": ["建议ID列表"],
                "dependencies": ["依赖关系"]
            }
        ],
        "resource_requirements": {
            "team_size": 5,
            "skills_needed": ["技能1", "技能2"],
            "estimated_cost": "成本估算"
        }
    },
    "effect_prediction": {
        "risk_reduction": 25,
        "issue_reduction": 30,
        "quality_improvement": 35,
        "confidence": 0.8
    }
}"""

        prompt = f"请基于以下个性化上下文生成质量改进建议：\n\n{json.dumps(personalized_context, ensure_ascii=False, indent=2)}"
        
        response = self.generate_text(prompt, system_prompt)
        
        try:
            if response.strip().startswith('{'):
                return json.loads(response)
            else:
                return {
                    "suggestions": [],
                    "implementation_plan": {"phases": [], "resource_requirements": {}},
                    "effect_prediction": {"risk_reduction": 0, "issue_reduction": 0, "quality_improvement": 0, "confidence": 0.5}
                }
        except json.JSONDecodeError:
            return {
                "suggestions": [],
                "implementation_plan": {"phases": [], "resource_requirements": {}},
                "effect_prediction": {"risk_reduction": 0, "issue_reduction": 0, "quality_improvement": 0, "confidence": 0.5}
            }
    
    def generate_adaptive_improvement_suggestions(self, learning_context: Dict[str, Any]) -> Dict[str, Any]:
        """
        生成自适应改进建议（基于历史反馈学习）
        
        Args:
            learning_context: 包含分析数据和历史反馈的学习上下文
            
        Returns:
            自适应改进建议结果
        """
        system_prompt = """你是一个资深的软件质量管理和改进专家。请基于提供的分析数据和历史反馈，生成自适应的质量改进建议。

分析数据包含：
1. 根因分析结果 - 识别的问题根本原因
2. 风险评估结果 - 当前风险等级和风险指标
3. 模式分析结果 - 问题模式和统计信息
4. 知识图谱洞察 - 关键组件和依赖关系

历史反馈包含：
1. 成功的方法和效果
2. 失败的方法和原因
3. 学习洞察 - 成功模式和失败模式

请基于历史反馈生成自适应的改进建议：
1. 优先推荐历史上成功的方法
2. 避免历史上失败的方法
3. 根据学习洞察调整建议策略
4. 考虑历史效果数据调整预期效果
5. 基于团队经验调整实施难度

请以JSON格式返回结果：
{
    "suggestions": [
        {
            "id": "建议ID",
            "type": "建议类型",
            "title": "建议标题",
            "description": "详细描述",
            "root_cause": "关联的根因",
            "priority": "高/中/低",
            "urgency": "高/中/低",
            "confidence": 0.85,
            "severity": "严重/高/中/低",
            "actions": ["具体行动1", "具体行动2", "具体行动3"],
            "timeline": "实施时间",
            "difficulty": "高/中/低",
            "expected_effect": "预期效果描述",
            "resource_requirements": "资源需求",
            "success_metrics": ["成功指标1", "成功指标2"],
            "learning_based": true,
            "source_approach": "历史方法来源",
            "success_rate": 0.85
        }
    ],
    "implementation_plan": {
        "phases": [
            {
                "phase": "阶段名称",
                "duration": "持续时间",
                "suggestions": ["建议ID列表"],
                "dependencies": ["依赖关系"]
            }
        ],
        "resource_requirements": {
            "team_size": 5,
            "skills_needed": ["技能1", "技能2"],
            "estimated_cost": "成本估算"
        }
    },
    "effect_prediction": {
        "risk_reduction": 25,
        "issue_reduction": 30,
        "quality_improvement": 35,
        "confidence": 0.8
    }
}"""

        prompt = f"请基于以下学习上下文生成自适应质量改进建议：\n\n{json.dumps(learning_context, ensure_ascii=False, indent=2)}"
        
        response = self.generate_text(prompt, system_prompt)
        
        try:
            if response.strip().startswith('{'):
                return json.loads(response)
            else:
                return {
                    "suggestions": [],
                    "implementation_plan": {"phases": [], "resource_requirements": {}},
                    "effect_prediction": {"risk_reduction": 0, "issue_reduction": 0, "quality_improvement": 0, "confidence": 0.5}
                }
        except json.JSONDecodeError:
            return {
                "suggestions": [],
                "implementation_plan": {"phases": [], "resource_requirements": {}},
                "effect_prediction": {"risk_reduction": 0, "issue_reduction": 0, "quality_improvement": 0, "confidence": 0.5}
            }
    
    def prioritize_suggestions(self, suggestions: List[Dict[str, Any]], context: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        使用LLM对建议进行智能优先级排序
        
        Args:
            suggestions: 建议列表
            context: 上下文信息（风险等级、资源限制等）
            
        Returns:
            排序后的建议列表
        """
        system_prompt = """你是一个项目管理和优先级评估专家。请根据提供的建议和上下文信息，对建议进行智能优先级排序。

排序考虑因素：
1. 问题严重程度和影响范围
2. 实施难度和资源需求
3. 预期效果和投资回报
4. 紧急程度和时间敏感性
5. 依赖关系和实施顺序

请为每个建议计算优先级分数（0-100），并重新排序。

请以JSON格式返回结果：
{
    "prioritized_suggestions": [
        {
            "id": "建议ID",
            "priority_score": 85,
            "priority_level": "高/中/低",
            "reasoning": "优先级评估理由",
            "recommended_phase": "实施阶段"
        }
    ],
    "implementation_strategy": "整体实施策略建议"
}"""

        prompt = f"请对以下建议进行优先级排序：\n\n建议列表：{json.dumps(suggestions, ensure_ascii=False, indent=2)}\n\n上下文信息：{json.dumps(context, ensure_ascii=False, indent=2)}"
        
        response = self.generate_text(prompt, system_prompt)
        
        try:
            if response.strip().startswith('{'):
                result = json.loads(response)
                # 将优先级分数添加到原始建议中
                for suggestion in suggestions:
                    for prioritized in result.get("prioritized_suggestions", []):
                        if suggestion.get("id") == prioritized.get("id"):
                            suggestion.update(prioritized)
                            break
                return suggestions
            else:
                return suggestions
        except json.JSONDecodeError:
            return suggestions
    
    def generate_implementation_guidance(self, suggestion: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
        """
        为具体建议生成实施指导
        
        Args:
            suggestion: 具体建议
            context: 实施上下文
            
        Returns:
            实施指导详情
        """
        system_prompt = """你是一个实施指导专家。请为具体的改进建议生成详细的实施指导。

指导内容包括：
1. 详细的实施步骤
2. 关键里程碑和检查点
3. 潜在风险和应对措施
4. 成功标准和验收条件
5. 团队角色和职责分工

请以JSON格式返回结果：
{
    "implementation_steps": [
        {
            "step": 1,
            "title": "步骤标题",
            "description": "详细描述",
            "duration": "预计时间",
            "dependencies": ["前置步骤"],
            "deliverables": ["交付物"],
            "success_criteria": "成功标准"
        }
    ],
    "risk_mitigation": [
        {
            "risk": "风险描述",
            "probability": "高/中/低",
            "impact": "高/中/低",
            "mitigation": "缓解措施"
        }
    ],
    "success_metrics": ["指标1", "指标2"],
    "team_roles": {
        "负责人": "角色描述",
        "参与者": "角色描述"
    }
}"""

        prompt = f"请为以下建议生成实施指导：\n\n建议：{json.dumps(suggestion, ensure_ascii=False, indent=2)}\n\n上下文：{json.dumps(context, ensure_ascii=False, indent=2)}"
        
        response = self.generate_text(prompt, system_prompt)
        
        try:
            if response.strip().startswith('{'):
                return json.loads(response)
            else:
                return {
                    "implementation_steps": [],
                    "risk_mitigation": [],
                    "success_metrics": [],
                    "team_roles": {}
                }
        except json.JSONDecodeError:
            return {
                "implementation_steps": [],
                "risk_mitigation": [],
                "success_metrics": [],
                "team_roles": {}
            }


# 创建全局LLM客户端实例
llm_client = LLMClient()
