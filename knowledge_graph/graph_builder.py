"""
Graphiti知识图谱构建器
基于Graphiti框架的质量问题知识图谱构建
"""
import json
import logging
import time
import asyncio
from datetime import datetime, timezone
from typing import Dict, List, Any, Optional, Union
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import warnings
import os
from graphiti_core.nodes import EpisodeType
from graphiti_core import Graphiti
from graphiti_core.llm_client.config import LLMConfig
from graphiti_core.llm_client.openai_client import OpenAIClient
from graphiti_core.embedder.openai import OpenAIEmbedder, OpenAIEmbedderConfig
from graphiti_core.cross_encoder.openai_reranker_client import OpenAIRerankerClient
from config import GRAPHITI_CONFIG

# 抑制joblib在Windows上的警告
warnings.filterwarnings("ignore", category=UserWarning, module="joblib")
os.environ["JOBLIB_MULTIPROCESSING"] = "0"


class GraphitiGraphBuilder:
    """基于Graphiti框架的知识图谱构建器"""
    
    def __init__(self, neo4j_uri: str = "bolt://localhost:7687", 
                 neo4j_user: str = "neo4j", 
                 neo4j_password: str = "12345678"):
        self.neo4j_uri = neo4j_uri
        self.neo4j_user = neo4j_user
        self.neo4j_password = neo4j_password
        
        # Graphiti相关组件
        self.graphiti: Optional[Graphiti] = None
        self.llm_client: Optional[OpenAIClient] = None
        self.embedder: Optional[OpenAIEmbedder] = None
        self.cross_encoder: Optional[OpenAIRerankerClient] = None
        
        # 用于可视化的NetworkX图
        self.graph = nx.DiGraph()
        self.entities = {}
        self.relationships = []
        
        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
        plt.rcParams['axes.unicode_minus'] = False
        
        # 日志
        self.logger = logging.getLogger(__name__)
    
    def setup_ollama_config(self):
        """配置Ollama LLM客户端"""
        self.logger.info("配置Ollama LLM客户端...")
        
        # 配置Ollama LLM客户端
        llm_config = LLMConfig(
            api_key="abc",  # Ollama不需要真实的API密钥
            model=GRAPHITI_CONFIG["model"],
            small_model=GRAPHITI_CONFIG["model"],
            base_url=f"{GRAPHITI_CONFIG['base_url']}/v1",  # Ollama提供的端口
        )
        
        self.llm_client = OpenAIClient(config=llm_config)
        self.logger.info("Ollama LLM客户端配置完成")
        
        return llm_config
    
    def setup_embedder(self, llm_config):
        """配置Embedder"""
        self.logger.info("配置Embedder...")
        
        # 使用Ollama的embedding模型
        self.embedder = OpenAIEmbedder(
            config=OpenAIEmbedderConfig(
                api_key="abc",
                embedding_model="quentinz/bge-large-zh-v1.5:latest",
                embedding_dim=1024,  # bge-large-zh-v1.5是1024维
                base_url=f"{GRAPHITI_CONFIG['base_url']}/v1",
            )
        )
        
        self.logger.info("Embedder配置完成")
        return self.embedder
    
    def setup_cross_encoder(self, llm_client, llm_config):
        """配置Cross Encoder"""
        self.logger.info("配置Cross Encoder...")
        
        self.cross_encoder = OpenAIRerankerClient(client=llm_client, config=llm_config)
        
        self.logger.info("Cross Encoder配置完成")
        return self.cross_encoder
    
    async def initialize_graphiti(self):
        """初始化Graphiti实例"""
        self.logger.info("初始化Graphiti...")
        
        # 设置Ollama配置
        llm_config = self.setup_ollama_config()
        embedder = self.setup_embedder(llm_config)
        cross_encoder = self.setup_cross_encoder(self.llm_client, llm_config)
        
        # 初始化Graphiti
        self.graphiti = Graphiti(
            self.neo4j_uri,
            self.neo4j_user,
            self.neo4j_password,
            llm_client=self.llm_client,
            embedder=embedder,
            cross_encoder=cross_encoder,
        )
        
        self.logger.info("Graphiti初始化完成")
        return self.graphiti
    
    async def setup_database(self):
        """设置数据库（清理和构建索引）"""
        if not self.graphiti:
            raise ValueError("Graphiti未初始化")
        
        self.logger.info("设置数据库...")
        
        # 初始化图数据库的Graphiti索引
        await self.graphiti.build_indices_and_constraints()
        
        self.logger.info("数据库设置完成")
    
    async def close_connection(self):
        """关闭连接"""
        if self.graphiti:
            await self.graphiti.close()
            self.logger.info("Graphiti连接已关闭")
    
    def get_graphiti(self) -> Graphiti:
        """获取Graphiti实例"""
        if not self.graphiti:
            raise ValueError("Graphiti未初始化")
        return self.graphiti
    
    async def ensure_graphiti_initialized(self):
        """确保Graphiti已初始化"""
        if not self.graphiti:
            await self.initialize_graphiti()
        return self.graphiti
    
    def create_episode_data(self, content: Union[str, Dict[str, Any]], 
                           episode_type: EpisodeType = EpisodeType.text,
                           description: str = "通用信息",
                           name: str = None) -> Dict[str, Any]:
        """创建通用情节数据"""
        start_time = time.time()
        
        if name is None:
            name = f"情节_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        result = {
            'content': content,
            'type': episode_type,
            'description': description,
            'name': name
        }
        
        end_time = time.time()
        execution_time = end_time - start_time
        print(f"create_episode_data 执行耗时: {execution_time:.4f} 秒")
        
        return result
    
    def create_text_episode(self, text_content: str, description: str = "文本信息", 
                           name: str = None) -> Dict[str, Any]:
        """创建文本情节数据"""
        start_time = time.time()
        
        result = self.create_episode_data(
            content=text_content,
            episode_type=EpisodeType.text,
            description=description,
            name=name
        )
        
        end_time = time.time()
        execution_time = end_time - start_time
        print(f"create_text_episode 执行耗时: {execution_time:.4f} 秒")
        
        return result
    
    def create_json_episode(self, json_data: Dict[str, Any], description: str = "结构化信息",
                           name: str = None) -> Dict[str, Any]:
        """创建JSON情节数据"""
        start_time = time.time()
        
        result = self.create_episode_data(
            content=json_data,
            episode_type=EpisodeType.json,
            description=description,
            name=name
        )
        
        end_time = time.time()
        execution_time = end_time - start_time
        print(f"create_json_episode 执行耗时: {execution_time:.4f} 秒")
        
        return result
    
    def convert_json_to_text(self, json_data: Dict[str, Any]) -> str:
        """将JSON数据转换为自然语言文本"""
        start_time = time.time()
        
        content_parts = []
        
        for key, value in json_data.items():
            if value is not None:
                if isinstance(value, list):
                    value_str = '、'.join(str(item) for item in value)
                else:
                    value_str = str(value)
                content_parts.append(f"{key}是{value_str}")
        
        result = '，'.join(content_parts) + '。'
        
        end_time = time.time()
        execution_time = end_time - start_time
        print(f"convert_json_to_text 执行耗时: {execution_time:.4f} 秒")
        
        return result
    
    async def add_episodes(self, episodes: List[Dict[str, Any]]):
        """添加多个情节到知识图谱"""
        start_time = time.time()
        
        if not episodes:
            self.logger.warning("没有提供情节数据")
            return
        
        self.logger.info(f"开始添加 {len(episodes)} 个情节...")
        
        graphiti = self.get_graphiti()
        
        for i, episode in enumerate(episodes):
            episode_start_time = time.time()
            try:
                content = episode['content']
                episode_type = episode['type']
                description = episode.get('description', '通用信息')
                name = episode.get('name', f'情节_{i}')
                
                # 处理内容格式
                if episode_type == EpisodeType.json and isinstance(content, dict):
                    # JSON数据转换为文本
                    episode_body = self.convert_json_to_text(content)
                elif isinstance(content, str):
                    episode_body = content
                else:
                    # 其他情况转换为JSON字符串
                    episode_body = json.dumps(content, ensure_ascii=False)
                
                await graphiti.add_episode(
                    name=name,
                    episode_body=episode_body,
                    source=episode_type,
                    source_description=description,
                    reference_time=datetime.now(timezone.utc),
                )
                self.logger.info(f'已添加情节: {name} ({episode_type.value})')
                
                episode_end_time = time.time()
                episode_execution_time = episode_end_time - episode_start_time
                print(f"添加情节 {i+1} ({name}) 耗时: {episode_execution_time:.4f} 秒")
                
            except Exception as e:
                self.logger.error(f"添加情节 {i} 时出错: {e}")
                raise
        
        end_time = time.time()
        total_execution_time = end_time - start_time
        print(f"add_episodes 总执行耗时: {total_execution_time:.4f} 秒")
        self.logger.info("所有情节添加完成")
    
    async def add_single_episode(self, content: Union[str, Dict[str, Any]], 
                                episode_type: EpisodeType = EpisodeType.text,
                                description: str = "通用信息", 
                                name: str = None):
        """添加单个情节"""
        start_time = time.time()
        
        if name is None:
            name = f"情节_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        graphiti = self.get_graphiti()
        
        try:
            # 处理内容格式
            if episode_type == EpisodeType.json and isinstance(content, dict):
                episode_body = self.convert_json_to_text(content)
            elif isinstance(content, str):
                episode_body = content
            else:
                episode_body = json.dumps(content, ensure_ascii=False)
            
            await graphiti.add_episode(
                name=name,
                episode_body=episode_body,
                source=episode_type,
                source_description=description,
                reference_time=datetime.now(timezone.utc),
            )
            self.logger.info(f'已添加情节: {name}')
            
            end_time = time.time()
            execution_time = end_time - start_time
            print(f"add_single_episode 执行耗时: {execution_time:.4f} 秒")
            
        except Exception as e:
            self.logger.error(f"添加情节时出错: {e}")
            raise
    
    def create_entity(self, entity_id: str, entity_type: str, properties: Dict[str, Any]) -> Dict[str, Any]:
        """
        创建实体
        
        Args:
            entity_id: 实体ID
            entity_type: 实体类型
            properties: 实体属性
            
        Returns:
            创建的实体信息
        """
        entity = {
            "id": entity_id,
            "type": entity_type,
            "properties": properties,
            "created_at": datetime.now().isoformat(),
            "updated_at": datetime.now().isoformat()
        }
        
        self.entities[entity_id] = entity
        self.graph.add_node(entity_id, **entity)
        
        return entity
    
    def create_relationship(self, source_id: str, target_id: str, 
                          relationship_type: str, properties: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        创建关系
        
        Args:
            source_id: 源实体ID
            target_id: 目标实体ID
            relationship_type: 关系类型
            properties: 关系属性
            
        Returns:
            创建的关系信息
        """
        if source_id not in self.entities or target_id not in self.entities:
            raise ValueError("源实体或目标实体不存在")
        
        relationship = {
            "source": source_id,
            "target": target_id,
            "type": relationship_type,
            "properties": properties or {},
            "created_at": datetime.now().isoformat()
        }
        
        self.relationships.append(relationship)
        self.graph.add_edge(source_id, target_id, **relationship)
        
        return relationship
    
    async def build_quality_knowledge_graph(self, quality_issues: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        使用Graphiti框架构建质量知识图谱
        
        Args:
            quality_issues: 质量问题列表
            
        Returns:
            图谱构建结果
        """
        print("开始使用Graphiti构建质量知识图谱...")
        
        try:
            # 初始化Graphiti
            await self.initialize_graphiti()
            await self.setup_database()
            
            # 创建情节数据
            episodes = []
            
            # 为每个质量问题创建文本情节
            for i, issue in enumerate(quality_issues):
                # 创建问题描述情节
                issue_text = f"""
                质量问题：{issue.get('title', f'问题{i+1}')}
                描述：{issue.get('description', '')}
                严重程度：{issue.get('severity', '中')}
                类别：{issue.get('category', '未知')}
                状态：{issue.get('status', '待处理')}
                创建时间：{issue.get('created_time', datetime.now().isoformat())}
                """
                
                episodes.append(self.create_text_episode(
                    issue_text,
                    f"质量问题描述_{i+1}",
                    f"问题_{i+1}"
                ))
                
                # 创建根因情节
                root_causes = issue.get("root_causes", [])
                if root_causes:
                    causes_text = f"问题'{issue.get('title', f'问题{i+1}')}'的根本原因包括：{', '.join(root_causes)}"
                    episodes.append(self.create_text_episode(
                        causes_text,
                        f"根因分析_{i+1}",
                        f"根因_{i+1}"
                    ))
                
                # 创建解决方案情节
                solutions = issue.get("solutions", [])
                if solutions:
                    solutions_text = f"问题'{issue.get('title', f'问题{i+1}')}'的解决方案包括：{', '.join(solutions)}"
                    episodes.append(self.create_text_episode(
                        solutions_text,
                        f"解决方案_{i+1}",
                        f"解决方案_{i+1}"
                    ))
                
                # 创建技术组件情节
                components = issue.get("components", [])
                if components:
                    components_text = f"问题'{issue.get('title', f'问题{i+1}')}'涉及的技术组件包括：{', '.join(components)}"
                    episodes.append(self.create_text_episode(
                        components_text,
                        f"技术组件_{i+1}",
                        f"组件_{i+1}"
                    ))
            
            # 添加通用质量知识情节
            general_knowledge = [
                "质量问题的根本原因通常包括设计缺陷、实现错误、测试不足、环境问题、需求不明确等",
                "常见的解决方案包括代码审查、自动化测试、环境优化、流程改进、培训提升等",
                "技术组件包括用户服务、数据库、缓存系统、负载均衡器、API网关等",
                "质量问题的严重程度分为低、中、高、严重四个等级",
                "问题状态包括待处理、处理中、已解决、已关闭等"
            ]
            
            for i, knowledge in enumerate(general_knowledge):
                episodes.append(self.create_text_episode(
                    knowledge,
                    f"通用质量知识_{i+1}",
                    f"知识_{i+1}"
                ))
            
            # 添加情节到Graphiti
            await self.add_episodes(episodes)
            
            # 构建NetworkX图用于可视化
            self._build_networkx_graph(quality_issues)
            
            # 计算图谱统计信息
            stats = self._calculate_graph_statistics()
            
            print(f"Graphiti知识图谱构建完成，添加了 {len(episodes)} 个情节")
            
            return {
                "episodes_added": len(episodes),
                "entities": self.entities,
                "relationships": self.relationships,
                "statistics": stats,
                "graph_structure": self._get_graph_structure(),
                "graphiti_initialized": True
            }
            
        except Exception as e:
            print(f"构建Graphiti知识图谱时出错: {e}")
            # 如果Graphiti失败，回退到简单的NetworkX图
            return self._build_fallback_graph(quality_issues)
    
    def _build_networkx_graph(self, quality_issues: List[Dict[str, Any]]):
        """构建NetworkX图用于可视化"""
        # 清空现有图
        self.graph.clear()
        self.entities.clear()
        self.relationships.clear()
        
        # 创建问题实体
        for i, issue in enumerate(quality_issues):
            issue_id = f"issue_{i}"
            self.create_entity(
                issue_id,
                "质量问题",
                {
                    "title": issue.get("title", f"问题{i+1}"),
                    "description": issue.get("description", ""),
                    "severity": issue.get("severity", "中"),
                    "category": issue.get("category", "未知"),
                    "status": issue.get("status", "待处理"),
                    "created_time": issue.get("created_time", datetime.now().isoformat())
                }
            )
        
        # 创建根因实体
        root_causes = set()
        for issue in quality_issues:
            causes = issue.get("root_causes", [])
            for cause in causes:
                if cause not in root_causes:
                    root_causes.add(cause)
                    cause_id = f"cause_{len(root_causes)}"
                    self.create_entity(
                        cause_id,
                        "根本原因",
                        {
                            "name": cause,
                            "type": self._classify_cause_type(cause),
                            "frequency": 1
                        }
                    )
        
        # 创建解决方案实体
        solutions = set()
        for issue in quality_issues:
            solution_list = issue.get("solutions", [])
            for solution in solution_list:
                if solution not in solutions:
                    solutions.add(solution)
                    solution_id = f"solution_{len(solutions)}"
                    self.create_entity(
                        solution_id,
                        "解决方案",
                        {
                            "name": solution,
                            "type": self._classify_solution_type(solution),
                            "effectiveness": "待评估"
                        }
                    )
        
        # 创建技术组件实体
        components = set()
        for issue in quality_issues:
            component_list = issue.get("components", [])
            for component in component_list:
                if component not in components:
                    components.add(component)
                    component_id = f"component_{len(components)}"
                    self.create_entity(
                        component_id,
                        "技术组件",
                        {
                            "name": component,
                            "type": self._classify_component_type(component),
                            "stability": "待评估"
                        }
                    )
        
        # 创建关系
        self._create_relationships(quality_issues)
        
        # 如果实体数量太少，添加一些示例实体
        if len(self.entities) < 5:
            print("实体数量较少，添加示例实体以丰富图谱...")
            self._add_sample_entities()
    
    def _build_fallback_graph(self, quality_issues: List[Dict[str, Any]]) -> Dict[str, Any]:
        """构建回退图（当Graphiti不可用时）"""
        print("使用回退模式构建知识图谱...")
        self._build_networkx_graph(quality_issues)
        stats = self._calculate_graph_statistics()
        
        return {
            "entities": self.entities,
            "relationships": self.relationships,
            "statistics": stats,
            "graph_structure": self._get_graph_structure(),
            "graphiti_initialized": False,
            "fallback_mode": True
        }
    
    def _classify_cause_type(self, cause: str) -> str:
        """分类原因类型"""
        cause_lower = cause.lower()
        if any(keyword in cause_lower for keyword in ["设计", "架构", "结构"]):
            return "设计问题"
        elif any(keyword in cause_lower for keyword in ["实现", "编码", "代码"]):
            return "实现问题"
        elif any(keyword in cause_lower for keyword in ["测试", "验证", "检查"]):
            return "测试问题"
        elif any(keyword in cause_lower for keyword in ["环境", "配置", "部署"]):
            return "环境问题"
        elif any(keyword in cause_lower for keyword in ["需求", "规格", "文档"]):
            return "需求问题"
        else:
            return "其他"
    
    def _classify_solution_type(self, solution: str) -> str:
        """分类解决方案类型"""
        solution_lower = solution.lower()
        if any(keyword in solution_lower for keyword in ["修复", "修复", "解决"]):
            return "修复方案"
        elif any(keyword in solution_lower for keyword in ["优化", "改进", "提升"]):
            return "优化方案"
        elif any(keyword in solution_lower for keyword in ["预防", "避免", "防止"]):
            return "预防方案"
        elif any(keyword in solution_lower for keyword in ["监控", "检测", "告警"]):
            return "监控方案"
        else:
            return "其他"
    
    def _classify_component_type(self, component: str) -> str:
        """分类组件类型"""
        component_lower = component.lower()
        if any(keyword in component_lower for keyword in ["api", "接口", "服务"]):
            return "API服务"
        elif any(keyword in component_lower for keyword in ["数据库", "db", "存储"]):
            return "数据存储"
        elif any(keyword in component_lower for keyword in ["前端", "ui", "界面"]):
            return "用户界面"
        elif any(keyword in component_lower for keyword in ["后端", "server", "服务"]):
            return "后端服务"
        elif any(keyword in component_lower for keyword in ["中间件", "middleware"]):
            return "中间件"
        else:
            return "其他"
    
    def _create_relationships(self, quality_issues: List[Dict[str, Any]]):
        """创建实体间关系"""
        # 问题与根因的关系
        for i, issue in enumerate(quality_issues):
            issue_id = f"issue_{i}"
            causes = issue.get("root_causes", [])
            for cause in causes:
                cause_id = self._find_entity_by_name(cause, "根本原因")
                if cause_id:
                    self.create_relationship(
                        issue_id, cause_id, "由原因导致",
                        {"confidence": 0.8, "evidence": "文本分析"}
                    )
        
        # 问题与解决方案的关系
        for i, issue in enumerate(quality_issues):
            issue_id = f"issue_{i}"
            solutions = issue.get("solutions", [])
            for solution in solutions:
                solution_id = self._find_entity_by_name(solution, "解决方案")
                if solution_id:
                    self.create_relationship(
                        issue_id, solution_id, "可通过解决",
                        {"effectiveness": "待评估", "implementation_difficulty": "中等"}
                    )
        
        # 问题与技术组件的关系
        for i, issue in enumerate(quality_issues):
            issue_id = f"issue_{i}"
            components = issue.get("components", [])
            for component in components:
                component_id = self._find_entity_by_name(component, "技术组件")
                if component_id:
                    self.create_relationship(
                        issue_id, component_id, "影响组件",
                        {"impact_level": "中等", "affected_functions": []}
                    )
        
        # 根因与解决方案的关系
        self._create_cause_solution_relationships()
    
    def _find_entity_by_name(self, name: str, entity_type: str) -> Optional[str]:
        """根据名称查找实体ID"""
        for entity_id, entity in self.entities.items():
            if (entity["type"] == entity_type and 
                (entity["properties"].get("name") == name or 
                 name in entity["properties"].get("title", ""))):
                return entity_id
        return None
    
    def _create_cause_solution_relationships(self):
        """创建根因与解决方案的关系"""
        # 基于经验规则创建关系
        cause_solution_mapping = {
            "设计问题": ["重构架构", "优化设计", "改进接口设计"],
            "实现问题": ["修复代码", "代码审查", "单元测试"],
            "测试问题": ["增加测试用例", "自动化测试", "测试覆盖率提升"],
            "环境问题": ["环境配置优化", "部署流程改进", "监控告警"],
            "需求问题": ["需求澄清", "文档完善", "沟通改进"]
        }
        
        for cause_id, cause_entity in self.entities.items():
            if cause_entity["type"] == "根本原因":
                cause_type = cause_entity["properties"].get("type", "")
                if cause_type in cause_solution_mapping:
                    for solution_name in cause_solution_mapping[cause_type]:
                        solution_id = self._find_entity_by_name(solution_name, "解决方案")
                        if solution_id:
                            self.create_relationship(
                                cause_id, solution_id, "可通过解决",
                                {"relationship_type": "经验规则", "confidence": 0.7}
                            )
    
    def _calculate_graph_statistics(self) -> Dict[str, Any]:
        """计算图谱统计信息"""
        entity_types = {}
        relationship_types = {}
        
        for entity in self.entities.values():
            entity_type = entity["type"]
            entity_types[entity_type] = entity_types.get(entity_type, 0) + 1
        
        for rel in self.relationships:
            rel_type = rel["type"]
            relationship_types[rel_type] = relationship_types.get(rel_type, 0) + 1
        
        return {
            "total_entities": len(self.entities),
            "total_relationships": len(self.relationships),
            "entity_type_distribution": entity_types,
            "relationship_type_distribution": relationship_types,
            "graph_density": nx.density(self.graph),
            "connected_components": nx.number_weakly_connected_components(self.graph),
            "average_clustering": nx.average_clustering(self.graph.to_undirected())
        }
    
    def _get_graph_structure(self) -> Dict[str, Any]:
        """获取图谱结构信息"""
        return {
            "nodes": list(self.graph.nodes()),
            "edges": list(self.graph.edges()),
            "in_degree_centrality": nx.in_degree_centrality(self.graph),
            "out_degree_centrality": nx.out_degree_centrality(self.graph),
            "betweenness_centrality": nx.betweenness_centrality(self.graph),
            "pagerank": nx.pagerank(self.graph)
        }
    
    def visualize_graph(self, save_path: str = "quality_knowledge_graph.png", 
                       layout: str = "spring") -> str:
        """
        可视化知识图谱
        
        Args:
            save_path: 保存路径
            layout: 布局算法
            
        Returns:
            保存的文件路径
        """
        if not self.entities:
            print("警告：没有实体数据，无法生成图谱")
            return ""
        
        if len(self.entities) < 2:
            print("警告：实体数量太少，无法生成有意义的图谱")
            return ""
        
        try:
            # 设置matplotlib后端
            import matplotlib
            matplotlib.use('Agg')  # 使用非交互式后端
            
            plt.figure(figsize=(20, 16))
            
            # 选择布局算法
            if layout == "spring":
                pos = nx.spring_layout(self.graph, k=3, iterations=50)
            elif layout == "hierarchical":
                try:
                    pos = nx.nx_agraph.graphviz_layout(self.graph, prog='dot')
                except:
                    # 如果graphviz不可用，使用spring布局
                    pos = nx.spring_layout(self.graph, k=3, iterations=50)
            else:
                pos = nx.random_layout(self.graph)
        
            # 按实体类型设置颜色
            entity_type_colors = {
                "质量问题": "red",
                "根本原因": "orange", 
                "解决方案": "green",
                "技术组件": "blue"
            }
            
            node_colors = []
            for node in self.graph.nodes():
                entity_type = self.entities[node]["type"]
                node_colors.append(entity_type_colors.get(entity_type, "gray"))
            
            # 绘制节点
            nx.draw_networkx_nodes(
                self.graph, pos, 
                node_color=node_colors,
                node_size=1000,
                alpha=0.8
            )
            
            # 绘制边
            nx.draw_networkx_edges(
                self.graph, pos,
                edge_color='gray',
                arrows=True,
                arrowsize=20,
                alpha=0.6
            )
            
            # 绘制标签
            labels = {}
            for node in self.graph.nodes():
                entity = self.entities[node]
                if entity["type"] == "质量问题":
                    labels[node] = entity["properties"].get("title", node)[:10]
                else:
                    labels[node] = entity["properties"].get("name", node)[:10]
            
            nx.draw_networkx_labels(self.graph, pos, labels, font_size=8)
            
            # 添加图例
            legend_elements = []
            for entity_type, color in entity_type_colors.items():
                legend_elements.append(plt.Line2D([0], [0], marker='o', color='w', 
                                                markerfacecolor=color, markersize=10, 
                                                label=entity_type))
            
            plt.legend(handles=legend_elements, loc='upper right')
            plt.title("质量知识图谱", fontsize=16, fontweight='bold')
            plt.axis('off')
            plt.tight_layout()
            
            # 保存图片
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            return save_path
            
        except Exception as e:
            print(f"图谱可视化失败: {e}")
            plt.close()
            return ""
    
    def export_graph_data(self, format: str = "json") -> str:
        """
        导出图谱数据
        
        Args:
            format: 导出格式 (json, gml, graphml)
            
        Returns:
            导出的数据
        """
        if format == "json":
            return json.dumps({
                "entities": self.entities,
                "relationships": self.relationships,
                "statistics": self._calculate_graph_statistics()
            }, ensure_ascii=False, indent=2)
        elif format == "gml":
            return "\n".join(nx.generate_gml(self.graph))
        elif format == "graphml":
            return "\n".join(nx.generate_graphml(self.graph))
        else:
            raise ValueError(f"不支持的导出格式: {format}")
    
    def query_graph(self, query: str) -> List[Dict[str, Any]]:
        """
        查询图谱
        
        Args:
            query: 查询语句
            
        Returns:
            查询结果
        """
        results = []
        query_lower = query.lower()
        
        # 使用LLM进行智能查询
        if self.llm_client:
            try:
                # 构建图谱上下文
                context = self._build_graph_context()
                
                # 使用LLM进行查询
                llm_prompt = f"""
                基于以下知识图谱信息，回答查询："{query}"
                
                图谱信息：
                {context}
                
                请提供相关的实体和关系信息。
                """
                
                llm_response = self._llm_inference(llm_prompt, "你是一个知识图谱查询专家。")
                
                if llm_response:
                    results.append({
                        "type": "llm_response",
                        "query": query,
                        "response": llm_response
                    })
            except Exception as e:
                print(f"LLM查询失败: {e}")
        
        # 简单的文本匹配查询作为备选
        for entity_id, entity in self.entities.items():
            # 检查实体属性
            for key, value in entity["properties"].items():
                if isinstance(value, str) and query_lower in value.lower():
                    results.append({
                        "type": "entity",
                        "entity_id": entity_id,
                        "entity": entity,
                        "match_field": key,
                        "match_value": value
                    })
        
        # 检查关系
        for rel in self.relationships:
            if query_lower in rel["type"].lower():
                results.append({
                    "type": "relationship",
                    "relationship": rel
                })
        
        return results
    
    def _build_graph_context(self) -> str:
        """构建图谱上下文信息"""
        context = "实体信息：\n"
        for entity_id, entity in list(self.entities.items())[:10]:  # 限制数量
            context += f"- {entity_id}: {entity['type']} - {entity['properties']}\n"
        
        context += "\n关系信息：\n"
        for rel in self.relationships[:10]:  # 限制数量
            context += f"- {rel['source']} -> {rel['target']}: {rel['type']}\n"
        
        return context
    
    def _add_sample_entities(self):
        """添加示例实体以丰富图谱"""
        # 添加示例技术组件
        sample_components = [
            {"name": "用户服务", "type": "API服务"},
            {"name": "数据库", "type": "数据存储"},
            {"name": "缓存系统", "type": "中间件"},
            {"name": "负载均衡器", "type": "中间件"}
        ]
        
        for i, comp in enumerate(sample_components):
            comp_id = f"sample_component_{i}"
            self.create_entity(
                comp_id,
                "技术组件",
                {
                    "name": comp["name"],
                    "type": comp["type"],
                    "stability": "稳定"
                }
            )
        
        # 添加示例解决方案
        sample_solutions = [
            {"name": "代码审查", "type": "修复方案"},
            {"name": "自动化测试", "type": "预防方案"},
            {"name": "性能监控", "type": "监控方案"},
            {"name": "架构优化", "type": "优化方案"}
        ]
        
        for i, sol in enumerate(sample_solutions):
            sol_id = f"sample_solution_{i}"
            self.create_entity(
                sol_id,
                "解决方案",
                {
                    "name": sol["name"],
                    "type": sol["type"],
                    "effectiveness": "高"
                }
            )
        
        # 添加示例关系
        if len(self.entities) > 0:
            # 随机连接一些实体
            entity_ids = list(self.entities.keys())
            for i in range(min(5, len(entity_ids))):
                source = entity_ids[i % len(entity_ids)]
                target = entity_ids[(i + 1) % len(entity_ids)]
                if source != target:
                    self.create_relationship(
                        source, target, "相关",
                        {"confidence": 0.5, "type": "示例关系"}
                    )


    async def check_existing_graph(self):
        """检查Neo4j中是否已存在知识图谱"""
        try:
            # 首先尝试直接连接Neo4j，不依赖Graphiti
            from neo4j import GraphDatabase
            
            driver = GraphDatabase.driver(
                self.neo4j_uri, 
                auth=(self.neo4j_user, self.neo4j_password)
            )
            
            # 检查节点数量
            with driver.session() as session:
                result = session.run("MATCH (n) RETURN count(n) as node_count")
                node_count = result.single()["node_count"]
            
            # 检查边数量
            with driver.session() as session:
                result = session.run("MATCH ()-[r]->() RETURN count(r) as edge_count")
                edge_count = result.single()["edge_count"]
            
            driver.close()
            
            # 检查是否有质量问题相关的节点 - 使用更灵活的查询条件
            driver = GraphDatabase.driver(
                self.neo4j_uri, 
                auth=(self.neo4j_user, self.neo4j_password)
            )
            
            # 检查多种可能的节点属性
            quality_queries = [
                # 检查name属性
                "MATCH (n) WHERE n.name CONTAINS '问题' OR n.name CONTAINS '质量' OR n.name CONTAINS '缺陷' RETURN count(n) as count",
                # 检查summary属性
                "MATCH (n) WHERE n.summary CONTAINS '问题' OR n.summary CONTAINS '质量' OR n.summary CONTAINS '缺陷' RETURN count(n) as count",
                # 检查fact属性
                "MATCH (n) WHERE n.fact CONTAINS '问题' OR n.fact CONTAINS '质量' OR n.fact CONTAINS '缺陷' RETURN count(n) as count",
                # 检查description属性
                "MATCH (n) WHERE n.description CONTAINS '问题' OR n.description CONTAINS '质量' OR n.description CONTAINS '缺陷' RETURN count(n) as count"
            ]
            
            quality_nodes = 0
            quality_details = {}
            
            for i, query in enumerate(quality_queries):
                try:
                    with driver.session() as session:
                        result = session.run(query)
                        count = result.single()["count"]
                        quality_nodes += count
                        quality_details[f'query_{i+1}'] = count
                except Exception as e:
                    self.logger.warning(f"质量查询 {i+1} 失败: {e}")
                    quality_details[f'query_{i+1}'] = 0
            
            # 检查节点标签
            with driver.session() as session:
                result = session.run("""
                    MATCH (n) 
                    RETURN DISTINCT labels(n) as labels, count(n) as count
                    ORDER BY count DESC
                """)
                
                labels_info = []
                for record in result:
                    labels = record['labels']
                    count = record['count']
                    labels_info.append({
                        'labels': labels,
                        'count': count
                    })
            
            driver.close()
            
            # 检查是否有任何节点（不限制类型）
            is_quality_graph = quality_nodes > 0 or node_count > 0  # 如果有任何节点就认为是有效的图谱
            
            return {
                'exists': node_count > 0,
                'node_count': node_count,
                'edge_count': edge_count,
                'quality_nodes': quality_nodes,
                'is_quality_graph': is_quality_graph,
                'quality_details': quality_details,
                'labels_info': labels_info,
                'debug_info': {
                    'total_nodes': node_count,
                    'total_edges': edge_count,
                    'quality_queries_result': quality_details,
                    'node_labels': labels_info
                }
            }
            
        except Exception as e:
            self.logger.error(f"检查现有图谱时出错: {e}")
            
            # 尝试备用检查方法
            try:
                self.logger.info("尝试备用检查方法...")
                return await self._fallback_check_existing_graph()
            except Exception as fallback_error:
                self.logger.error(f"备用检查方法也失败: {fallback_error}")
                return {
                    'exists': False,
                    'node_count': 0,
                    'edge_count': 0,
                    'quality_nodes': 0,
                    'is_quality_graph': False,
                    'error': str(e),
                    'fallback_error': str(fallback_error),
                    'debug_info': {'error': str(e), 'fallback_error': str(fallback_error)}
                }
    
    async def _fallback_check_existing_graph(self):
        """备用检查方法 - 尝试使用Graphiti"""
        try:
            # 确保Graphiti已初始化
            graphiti = await self.ensure_graphiti_initialized()
            
            # 检查节点数量
            session = graphiti.driver.session()
            result = await session.run("MATCH (n) RETURN count(n) as node_count")
            node_count = (await result.single())["node_count"]
            await session.close()
            
            # 检查边数量
            session = graphiti.driver.session()
            result = await session.run("MATCH ()-[r]->() RETURN count(r) as edge_count")
            edge_count = (await result.single())["edge_count"]
            await session.close()
            
            return {
                'exists': node_count > 0,
                'node_count': node_count,
                'edge_count': edge_count,
                'quality_nodes': 0,  # 简化检查
                'is_quality_graph': node_count > 0,
                'debug_info': {
                    'method': 'fallback_graphiti',
                    'total_nodes': node_count,
                    'total_edges': edge_count
                }
            }
            
        except Exception as e:
            self.logger.error(f"备用检查方法失败: {e}")
            raise e
    
    async def load_existing_graph(self):
        """加载现有的知识图谱"""
        try:
            # 检查现有图谱
            graph_info = await self.check_existing_graph()
            
            if not graph_info['exists']:
                return {
                    'success': False,
                    'message': 'Neo4j中没有找到知识图谱',
                    'graph_info': graph_info
                }
            
            if not graph_info['is_quality_graph']:
                return {
                    'success': False,
                    'message': 'Neo4j中的图谱不是质量问题知识图谱',
                    'graph_info': graph_info
                }
            
            # 获取图谱统计信息
            # 确保Graphiti已初始化
            graphiti = await self.ensure_graphiti_initialized()
            
            # 构建统计信息
            statistics = {
                'total_entities': graph_info['node_count'],
                'total_relationships': graph_info['edge_count'],
                'graph_density': 0.0,
                'connected_components': 1,
                'entity_type_distribution': {},
                'relationship_type_distribution': {}
            }
            
            # 计算图谱密度
            if graph_info['node_count'] > 1:
                max_edges = graph_info['node_count'] * (graph_info['node_count'] - 1)
                statistics['graph_density'] = graph_info['edge_count'] / max_edges
            
            # 获取实体类型分布
            try:
                session = graphiti.driver.session()
                result = await session.run("""
                    MATCH (n) 
                    RETURN labels(n) as labels, count(n) as count
                """)
                
                entity_types = {}
                for record in await result.to_list():
                    labels = record['labels']
                    count = record['count']
                    if labels:
                        label = labels[0] if isinstance(labels, list) else str(labels)
                        entity_types[label] = count
                
                statistics['entity_type_distribution'] = entity_types
                await session.close()
                
            except Exception as e:
                self.logger.warning(f"获取实体类型分布时出错: {e}")
                statistics['entity_type_distribution'] = {'Node': graph_info['node_count']}
            
            # 获取关系类型分布
            try:
                session = graphiti.driver.session()
                result = await session.run("""
                    MATCH ()-[r]->() 
                    RETURN type(r) as rel_type, count(r) as count
                """)
                
                rel_types = {}
                for record in await result.to_list():
                    rel_type = record['rel_type']
                    count = record['count']
                    rel_types[rel_type] = count
                
                statistics['relationship_type_distribution'] = rel_types
                await session.close()
                
            except Exception as e:
                self.logger.warning(f"获取关系类型分布时出错: {e}")
                statistics['relationship_type_distribution'] = {'RELATED_TO': graph_info['edge_count']}
            
            return {
                'success': True,
                'message': f'成功加载现有知识图谱 (节点: {graph_info["node_count"]}, 边: {graph_info["edge_count"]})',
                'graph_info': graph_info,
                'statistics': statistics,
                'graphiti_initialized': True
            }
            
        except Exception as e:
            self.logger.error(f"加载现有图谱时出错: {e}")
            return {
                'success': False,
                'message': f'加载现有图谱失败: {str(e)}',
                'graph_info': {'exists': False, 'node_count': 0, 'edge_count': 0},
                'error': str(e)
            }


# 创建全局图谱构建器实例
graph_builder = GraphitiGraphBuilder()
