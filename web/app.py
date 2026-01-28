"""
Streamlit Web应用 - 质量问题智能分析系统
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
import base64
from datetime import datetime, timedelta
import io

# 导入核心模块
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.text_analyzer import text_analyzer
from models.pattern_classifier import pattern_classifier
from models.llm_client import llm_client
from knowledge_graph.graph_builder import graph_builder
from knowledge_graph.graph_analyzer import graph_analyzer
from knowledge_graph.graph_searcher import QualityKnowledgeGraphSearcher
from quality_analysis.root_cause import root_cause_analyzer
from quality_analysis.risk_assessment import risk_assessor
from quality_analysis.improvement import improvement_generator
from config import WEB_CONFIG


def safe_async_execute(async_func, *args, **kwargs):
    """安全执行异步函数，避免事件循环冲突"""
    import asyncio
    
    try:
        # 尝试获取当前事件循环
        loop = asyncio.get_event_loop()
        if loop.is_running():
            # 如果当前循环正在运行，创建新的事件循环
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                return loop.run_until_complete(async_func(*args, **kwargs))
            finally:
                loop.close()
        else:
            # 使用当前循环
            return loop.run_until_complete(async_func(*args, **kwargs))
    except RuntimeError:
        # 没有事件循环，创建新的
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            return loop.run_until_complete(async_func(*args, **kwargs))
        finally:
            loop.close()


def init_page():
    """初始化页面配置"""
    st.set_page_config(
        page_title=WEB_CONFIG["title"],
        page_icon=WEB_CONFIG["page_icon"],
        layout=WEB_CONFIG["layout"],
        initial_sidebar_state="expanded"
    )
    
    # 自定义CSS样式
    st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .suggestion-card {
        background-color: #ffffff;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #e0e0e0;
        margin: 0.5rem 0;
    }
    .high-priority {
        border-left: 4px solid #ff4444;
    }
    .medium-priority {
        border-left: 4px solid #ffaa00;
    }
    .low-priority {
        border-left: 4px solid #00aa44;
    }
    </style>
    """, unsafe_allow_html=True)


def show_header():
    """显示页面头部"""
    st.markdown(f'<h1 class="main-header">{WEB_CONFIG["title"]}</h1>', unsafe_allow_html=True)
    st.markdown("---")


def show_sidebar():
    """显示侧边栏"""
    st.sidebar.title("🔧 功能导航")
    
    page = st.sidebar.selectbox(
        "选择功能模块",
        [
            "📊 系统概览",
            "🔍 文本分析",
            "🎯 模式识别",
            "🕸️ 知识图谱",
            "⚠️ 风险评估",
            "💡 改进建议",
            "📈 数据分析",
            "⚙️ 系统设置"
        ]
    )
    
    st.sidebar.markdown("---")
    
    # 系统状态
    st.sidebar.subheader("📊 系统状态")
    
    # 检查LLM连接
    try:
        test_response = llm_client.generate_text("测试连接")
        llm_status = "🟢 已连接" if test_response else "🔴 连接失败"
    except:
        llm_status = "🔴 连接失败"
    
    st.sidebar.markdown(f"**LLM状态**: {llm_status}")
    st.sidebar.markdown("**知识图谱**: 🟢 就绪")
    st.sidebar.markdown("**分析引擎**: 🟢 就绪")
    
    return page


def show_overview():
    """显示系统概览"""
    st.header("📊 系统概览")
    
    # 创建示例数据
    sample_data = create_sample_data()
    
    # 基础统计
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("总问题数", len(sample_data), "12")
    
    with col2:
        high_severity = len([d for d in sample_data if d.get("severity") == "高"])
        st.metric("高严重程度", high_severity, "3")
    
    with col3:
        resolved = len([d for d in sample_data if d.get("status") == "已解决"])
        st.metric("已解决问题", resolved, "8")
    
    with col4:
        st.metric("解决率", f"{resolved/len(sample_data)*100:.1f}%", "5.2%")
    
    # 问题趋势图
    st.subheader("📈 问题趋势")
    trend_data = create_trend_data()
    fig = px.line(trend_data, x="date", y="count", title="问题数量趋势")
    st.plotly_chart(fig, use_container_width=True)
    
    # 严重程度分布
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🎯 严重程度分布")
        severity_data = pd.DataFrame([{"严重程度": d.get("severity", "中"), "数量": 1} for d in sample_data])
        severity_counts = severity_data["严重程度"].value_counts()
        fig = px.pie(values=severity_counts.values, names=severity_counts.index, title="严重程度分布")
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("📂 问题类别分布")
        category_data = pd.DataFrame([{"类别": d.get("category", "未知"), "数量": 1} for d in sample_data])
        category_counts = category_data["类别"].value_counts()
        fig = px.bar(x=category_counts.index, y=category_counts.values, title="问题类别分布")
        st.plotly_chart(fig, use_container_width=True)


def show_text_analysis():
    """显示文本分析页面"""
    st.header("🔍 文本分析")
    
    # 文本输入
    st.subheader("📝 输入问题描述")
    text_input = st.text_area(
        "请输入质量问题的详细描述：",
        height=150,
        placeholder="例如：系统在高峰期经常出现响应超时，用户反馈页面加载缓慢..."
    )
    
    if st.button("🔍 开始分析", type="primary"):
        if text_input:
            with st.spinner("正在分析文本..."):
                # 执行文本分析
                analysis_result = text_analyzer.comprehensive_analysis(text_input)
                
                # 显示分析结果
                display_text_analysis_results(analysis_result)
        else:
            st.warning("请输入问题描述")


def display_text_analysis_results(analysis_result):
    """显示文本分析结果"""
    st.subheader("📊 分析结果")
    
    # 基础信息
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("关键词数量", len(analysis_result.get("keywords", [])))
    
    with col2:
        sentiment = analysis_result.get("sentiment_analysis", {})
        st.metric("情感倾向", sentiment.get("sentiment", "中性"))
    
    with col3:
        classification = analysis_result.get("problem_classification", {})
        st.metric("问题类型", classification.get("category", "未知"))
    
    # 关键词
    st.subheader("🔑 关键词提取")
    keywords = analysis_result.get("keywords", [])
    if keywords:
        # 将字典格式转换为列表格式
        keyword_data = []
        for kw in keywords:
            if isinstance(kw, dict):
                keyword_data.append([kw.get("word", ""), kw.get("score", 0)])
            else:
                # 如果是元组格式 (word, score)
                keyword_data.append([kw[0] if len(kw) > 0 else "", kw[1] if len(kw) > 1 else 0])
        
        keyword_df = pd.DataFrame(keyword_data, columns=["关键词", "权重"])
        st.dataframe(keyword_df, use_container_width=True)
    else:
        st.info("未提取到关键词")
    
    # 问题分类
    st.subheader("📂 问题分类")
    classification = analysis_result.get("problem_classification", {})
    if classification:
        col1, col2 = st.columns(2)
        
        with col1:
            st.write(f"**分类结果**: {classification.get('category', '未知')}")
            st.write(f"**置信度**: {classification.get('confidence', 0):.2f}")
        
        with col2:
            scores = classification.get('scores', {})
            if scores:
                score_df = pd.DataFrame(list(scores.items()), columns=["类别", "分数"])
                fig = px.bar(score_df, x="类别", y="分数", title="分类分数")
                st.plotly_chart(fig, use_container_width=True)
    
    # 实体提取
    st.subheader("🏷️ 实体提取")
    entities = analysis_result.get("entities", {})
    if entities:
        for entity_type, entity_list in entities.items():
            if entity_list:
                st.write(f"**{entity_type}**: {', '.join(entity_list)}")
    else:
        st.info("未提取到实体")
    
    # LLM分析
    st.subheader("🤖 LLM深度分析")
    llm_analysis = analysis_result.get("llm_analysis", {})
    if llm_analysis:
        col1, col2 = st.columns(2)
        
        with col1:
            st.write(f"**问题类型**: {llm_analysis.get('problem_type', '未知')}")
            st.write(f"**严重程度**: {llm_analysis.get('severity', '未知')}")
            st.write(f"**置信度**: {llm_analysis.get('confidence', 0):.2f}")
        
        with col2:
            possible_causes = llm_analysis.get('possible_causes', [])
            if possible_causes:
                st.write("**可能原因**:")
                for cause in possible_causes:
                    st.write(f"- {cause}")


def show_pattern_recognition():
    """显示模式识别页面"""
    st.header("🎯 模式识别与分类")
    
    # 模式识别选项
    analysis_type = st.radio(
        "选择分析类型",
        ["单个问题分析", "批量问题分析", "模式聚类分析"]
    )
    
    if analysis_type == "单个问题分析":
        show_single_pattern_analysis()
    elif analysis_type == "批量问题分析":
        show_batch_pattern_analysis()
    else:
        show_pattern_clustering()


def show_single_pattern_analysis():
    """显示单个问题模式分析"""
    st.subheader("🔍 单个问题模式分析")
    
    text_input = st.text_area(
        "请输入问题描述：",
        height=150,
        placeholder="例如：系统出现空指针异常，导致用户无法正常登录..."
    )
    
    if st.button("🎯 识别模式", type="primary"):
        if text_input:
            with st.spinner("正在识别模式..."):
                # 使用模式分类器
                result = pattern_classifier.predict([text_input])[0]
                
                # 显示结果
                st.subheader("📊 模式识别结果")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.metric("识别模式", result["predicted_class"])
                    st.metric("置信度", f"{result['confidence']:.2f}")
                
                with col2:
                    if "pattern_info" in result:
                        pattern_info = result["pattern_info"]
                        st.write(f"**严重程度**: {pattern_info.get('severity', '未知')}")
                        st.write(f"**问题类别**: {pattern_info.get('category', '未知')}")
                
                # 显示所有可能的模式
                if "all_scores" in result:
                    st.subheader("🔍 所有模式分数")
                    scores_df = pd.DataFrame(list(result["all_scores"].items()), 
                                           columns=["模式", "分数"])
                    scores_df = scores_df.sort_values("分数", ascending=False)
                    
                    fig = px.bar(scores_df, x="模式", y="分数", title="模式匹配分数")
                    st.plotly_chart(fig, use_container_width=True)


def show_batch_pattern_analysis():
    """显示批量模式分析"""
    st.subheader("📊 批量模式分析")
    
    # 文件上传
    uploaded_file = st.file_uploader("上传问题数据文件", type=["csv", "json", "txt"])
    
    if uploaded_file:
        # 读取文件
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        elif uploaded_file.name.endswith('.json'):
            df = pd.read_json(uploaded_file)
        else:
            content = uploaded_file.read().decode('utf-8')
            df = pd.DataFrame({"description": content.split('\n')})
        
        st.write("📋 数据预览:")
        st.dataframe(df.head())
        
        if st.button("🎯 批量分析", type="primary"):
            with st.spinner("正在批量分析..."):
                # 提取文本
                texts = df['description'].tolist() if 'description' in df.columns else df.iloc[:, 0].tolist()
                
                # 批量预测
                results = pattern_classifier.predict(texts)
                
                # 显示结果
                st.subheader("📊 批量分析结果")
                
                # 创建结果DataFrame
                results_df = pd.DataFrame([
                    {
                        "问题": text[:50] + "..." if len(text) > 50 else text,
                        "识别模式": result["predicted_class"],
                        "置信度": f"{result['confidence']:.2f}"
                    }
                    for text, result in zip(texts, results)
                ])
                
                st.dataframe(results_df, use_container_width=True)
                
                # 模式统计
                pattern_counts = pd.Series([r["predicted_class"] for r in results]).value_counts()
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("📈 模式分布")
                    fig = px.pie(values=pattern_counts.values, names=pattern_counts.index, 
                               title="模式分布")
                    st.plotly_chart(fig, use_container_width=True)
                
                with col2:
                    st.subheader("📊 置信度分布")
                    confidences = [r["confidence"] for r in results]
                    fig = px.histogram(x=confidences, title="置信度分布", nbins=10)
                    st.plotly_chart(fig, use_container_width=True)


def show_pattern_clustering():
    """显示模式聚类分析"""
    st.subheader("🔗 模式聚类分析")
    
    # 生成示例数据
    sample_texts = [
        "系统出现空指针异常，导致用户无法登录",
        "数据库连接超时，查询响应缓慢",
        "内存泄漏导致系统性能下降",
        "SQL注入漏洞被发现",
        "并发访问时出现死锁",
        "用户界面响应缓慢",
        "数据不一致问题",
        "API接口返回错误"
    ]
    
    st.write("📋 示例数据:")
    for i, text in enumerate(sample_texts, 1):
        st.write(f"{i}. {text}")
    
    if st.button("🔗 开始聚类", type="primary"):
        with st.spinner("正在进行聚类分析..."):
            # 执行聚类
            cluster_result = pattern_classifier.cluster_patterns(sample_texts, n_clusters=3)
            
            # 显示聚类结果
            st.subheader("📊 聚类结果")
            
            for cluster_id, cluster_info in cluster_result["cluster_analysis"].items():
                st.write(f"**{cluster_id}** (大小: {cluster_info['size']})")
                
                # 显示聚类中的文本
                for text in cluster_info["texts"]:
                    st.write(f"- {text}")
                
                # 显示关键词
                if cluster_info["keywords"]:
                    keywords = [kw["word"] for kw in cluster_info["keywords"][:5]]
                    st.write(f"关键词: {', '.join(keywords)}")
                
                st.write("---")


def show_knowledge_graph():
    """显示知识图谱页面"""
    st.header("🕸️ 知识图谱分析")
    
    # 初始化session state
    if 'graph_built' not in st.session_state:
        st.session_state.graph_built = False
    if 'graph_result' not in st.session_state:
        st.session_state.graph_result = None
    if 'graph_searcher' not in st.session_state:
        st.session_state.graph_searcher = None
    if 'search_results' not in st.session_state:
        st.session_state.search_results = None
    if 'graph_loaded' not in st.session_state:
        st.session_state.graph_loaded = False
    if 'graph_check_result' not in st.session_state:
        st.session_state.graph_check_result = None
    
    # 生成示例质量问题数据
    sample_issues = create_sample_quality_issues()
    
    # 检查现有图谱
    if st.button("🔍 检查现有图谱", type="secondary"):
        with st.spinner("正在检查Neo4j中的现有图谱..."):
            try:
                import asyncio
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                
                try:
                    check_result = loop.run_until_complete(
                        graph_builder.check_existing_graph()
                    )
                    st.session_state.graph_check_result = check_result
                    
                    if check_result['exists']:
                        if check_result['is_quality_graph']:
                            st.success(f"✅ 发现现有质量问题知识图谱！")
                            st.info(f"节点数量: {check_result['node_count']}, 边数量: {check_result['edge_count']}")
                            
                            # 显示调试信息
                            if 'debug_info' in check_result:
                                with st.expander("🔍 详细调试信息", expanded=False):
                                    debug_info = check_result['debug_info']
                                    st.write(f"**总节点数**: {debug_info.get('total_nodes', 0)}")
                                    st.write(f"**总边数**: {debug_info.get('total_edges', 0)}")
                                    
                                    if 'quality_queries_result' in debug_info:
                                        st.write("**质量查询结果**:")
                                        for query_name, count in debug_info['quality_queries_result'].items():
                                            st.write(f"  - {query_name}: {count}")
                                    
                                    if 'node_labels' in debug_info:
                                        st.write("**节点标签分布**:")
                                        for label_info in debug_info['node_labels'][:5]:  # 只显示前5个
                                            labels = label_info['labels']
                                            count = label_info['count']
                                            label_str = ', '.join(labels) if labels else 'No Label'
                                            st.write(f"  - {label_str}: {count}")
                        else:
                            st.warning(f"⚠️ 发现现有图谱，但不是质量问题知识图谱")
                            st.info(f"节点数量: {check_result['node_count']}, 边数量: {check_result['edge_count']}")
                            
                            # 显示调试信息
                            if 'debug_info' in check_result:
                                with st.expander("🔍 详细调试信息", expanded=False):
                                    debug_info = check_result['debug_info']
                                    st.write(f"**总节点数**: {debug_info.get('total_nodes', 0)}")
                                    st.write(f"**总边数**: {debug_info.get('total_edges', 0)}")
                                    
                                    if 'quality_queries_result' in debug_info:
                                        st.write("**质量查询结果**:")
                                        for query_name, count in debug_info['quality_queries_result'].items():
                                            st.write(f"  - {query_name}: {count}")
                                    
                                    if 'node_labels' in debug_info:
                                        st.write("**节点标签分布**:")
                                        for label_info in debug_info['node_labels'][:5]:
                                            labels = label_info['labels']
                                            count = label_info['count']
                                            label_str = ', '.join(labels) if labels else 'No Label'
                                            st.write(f"  - {label_str}: {count}")
                                    
                                    st.info("💡 建议：如果这是质量问题图谱，可能需要调整检测条件")
                    else:
                        st.info("ℹ️ Neo4j中没有找到现有图谱")
                        
                        # 显示调试信息
                        if 'debug_info' in check_result:
                            with st.expander("🔍 错误详情", expanded=False):
                                debug_info = check_result['debug_info']
                                
                                if 'error' in debug_info:
                                    st.error(f"主要错误: {debug_info['error']}")
                                
                                if 'fallback_error' in check_result:
                                    st.error(f"备用方法错误: {check_result['fallback_error']}")
                                
                                if 'method' in debug_info:
                                    st.info(f"检查方法: {debug_info['method']}")
                                
                                st.info("💡 请检查Neo4j服务是否正在运行")
                                st.info("💡 请检查Neo4j连接配置是否正确")
                                
                                # 提供解决建议
                                st.write("**解决建议:**")
                                st.write("1. 检查Neo4j服务状态: `neo4j status`")
                                st.write("2. 启动Neo4j服务: `neo4j start`")
                                st.write("3. 检查连接配置: URI、用户名、密码")
                                st.write("4. 使用Neo4j Browser验证连接")
                                st.write("5. 如果问题持续，尝试重新构建图谱")
                        
                finally:
                    loop.close()
                    
            except Exception as e:
                st.error(f"检查现有图谱时出错: {str(e)}")
    
    # 显示检查结果
    if st.session_state.graph_check_result:
        check_result = st.session_state.graph_check_result
        
        if check_result['exists'] and check_result['is_quality_graph']:
            col1, col2 = st.columns(2)
            
            with col1:
                if st.button("📥 加载现有图谱", type="primary"):
                    with st.spinner("正在加载现有知识图谱..."):
                        try:
                            import asyncio
                            loop = asyncio.new_event_loop()
                            asyncio.set_event_loop(loop)
                            
                            try:
                                load_result = loop.run_until_complete(
                                    graph_builder.load_existing_graph()
                                )
                                
                                if load_result['success']:
                                    st.session_state.graph_result = load_result
                                    st.session_state.graph_built = True
                                    st.session_state.graph_loaded = True
                                    
                                    # 初始化搜索器
                                    searcher = QualityKnowledgeGraphSearcher(graph_builder)
                                    st.session_state.graph_searcher = searcher
                                    
                                    st.success("✅ 现有知识图谱加载成功！搜索功能已就绪")
                                else:
                                    st.error(f"❌ 加载失败: {load_result['message']}")
                                    
                            finally:
                                loop.close()
                                
                        except Exception as e:
                            st.error(f"加载现有图谱时出错: {str(e)}")
            
            with col2:
                if st.button("🔄 重新构建图谱", type="secondary"):
                    st.info("请使用下方的'构建知识图谱'按钮重新构建")
    
    # 构建知识图谱
    if st.button("🕸️ 构建知识图谱", type="primary"):
        with st.spinner("正在使用Graphiti构建知识图谱..."):
            try:
                # 使用asyncio运行异步构建
                import asyncio
                
                # 创建新的事件循环
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                
                try:
                    # 构建图谱
                    graph_result = loop.run_until_complete(
                        graph_builder.build_quality_knowledge_graph(sample_issues)
                    )
                    st.session_state.graph_result = graph_result
                    st.session_state.graph_built = True
                    st.session_state.graph_loaded = False  # 标记为重新构建
                    
                    # 初始化搜索器
                    searcher = QualityKnowledgeGraphSearcher(graph_builder)
                    st.session_state.graph_searcher = searcher
                    
                    if graph_result.get("graphiti_initialized", False):
                        st.success("Graphiti知识图谱构建完成！搜索功能已就绪")
                    else:
                        st.warning("使用回退模式构建知识图谱完成！搜索功能已就绪")
                        
                finally:
                    loop.close()
                    
            except Exception as e:
                st.error(f"构建知识图谱时出错: {str(e)}")
                st.info("请确保Neo4j数据库正在运行，并且已安装Graphiti相关依赖")
    
    # 如果图谱已构建，显示分析结果
    if st.session_state.graph_built and st.session_state.graph_result:
        graph_result = st.session_state.graph_result
        
        # 显示图谱状态
        if st.session_state.graph_loaded:
            st.success("📥 当前使用现有知识图谱")
        else:
            st.info("🕸️ 当前使用新构建的知识图谱")
        
        st.divider()
        
        # 知识图谱搜索功能
        st.subheader("🔍 知识图谱搜索")
        
        # 搜索选项
        search_tab1, search_tab2, search_tab3, search_tab4 = st.tabs(["基本搜索", "专业搜索", "综合搜索", "图谱统计"])
        
        with search_tab1:
            st.write("**基本搜索 - 使用自然语言查询知识图谱**")
            
            col1, col2 = st.columns([3, 1])
            with col1:
                search_query = st.text_input(
                    "输入搜索查询", 
                    placeholder="例如：系统响应超时、数据库连接失败、内存泄漏等",
                    key="basic_search_query"
                )
            with col2:
                search_limit = st.number_input("结果数量", min_value=1, max_value=20, value=5, key="basic_search_limit")
            
            if st.button("🔍 执行搜索", key="basic_search_btn"):
                if search_query:
                    with st.spinner("正在搜索知识图谱..."):
                        try:
                            # 确保searcher已初始化
                            if st.session_state.graph_searcher is None:
                                st.session_state.graph_searcher = QualityKnowledgeGraphSearcher(graph_builder)
                            
                            searcher = st.session_state.graph_searcher
                            
                            # 使用安全的异步执行函数
                            results = safe_async_execute(
                                searcher.basic_search, 
                                search_query, 
                                limit=search_limit
                            )
                            
                            st.session_state.search_results = {
                                'type': 'basic',
                                'query': search_query,
                                'results': results
                            }
                            st.success(f"找到 {len(results)} 个相关结果")
                                
                        except Exception as e:
                            st.error(f"搜索失败: {str(e)}")
                else:
                    st.warning("请输入搜索查询")
        
        with search_tab2:
            st.write("**专业搜索 - 按特定类型搜索**")
            
            col1, col2 = st.columns(2)
            with col1:
                search_type = st.selectbox(
                    "搜索类型",
                    ["问题类型", "根本原因", "解决方案", "相关问题", "缺陷模式"],
                    key="professional_search_type"
                )
            
            with col2:
                search_value = st.text_input(
                    "搜索值",
                    placeholder="输入搜索内容",
                    key="professional_search_value"
                )
            
            if st.button("🔍 执行专业搜索", key="professional_search_btn"):
                if search_value:
                    with st.spinner("正在执行专业搜索..."):
                        try:
                            import asyncio
                            loop = asyncio.new_event_loop()
                            asyncio.set_event_loop(loop)
                            
                            try:
                                # 确保searcher已初始化
                                if st.session_state.graph_searcher is None:
                                    st.session_state.graph_searcher = QualityKnowledgeGraphSearcher(graph_builder)
                                
                                searcher = st.session_state.graph_searcher
                                
                                if search_type == "问题类型":
                                    results = loop.run_until_complete(
                                        searcher.search_quality_issues(issue_type=search_value, limit=5)
                                    )
                                elif search_type == "根本原因":
                                    results = loop.run_until_complete(
                                        searcher.search_root_causes(search_value, limit=5)
                                    )
                                elif search_type == "解决方案":
                                    results = loop.run_until_complete(
                                        searcher.search_solutions(search_value, limit=5)
                                    )
                                elif search_type == "相关问题":
                                    results = loop.run_until_complete(
                                        searcher.search_related_issues(search_value, limit=5)
                                    )
                                elif search_type == "缺陷模式":
                                    results = loop.run_until_complete(
                                        searcher.search_patterns(search_value, limit=5)
                                    )
                                
                                st.session_state.search_results = {
                                    'type': 'professional',
                                    'search_type': search_type,
                                    'query': search_value,
                                    'results': results
                                }
                                st.success(f"找到 {len(results)} 个相关结果")
                            finally:
                                loop.close()
                                
                        except Exception as e:
                            st.error(f"专业搜索失败: {str(e)}")
                else:
                    st.warning("请输入搜索值")
        
        with search_tab3:
            st.write("**综合搜索 - 执行多种搜索类型**")
            
            comprehensive_query = st.text_input(
                "输入综合搜索查询",
                placeholder="例如：性能问题、安全漏洞等",
                key="comprehensive_search_query"
            )
            
            if st.button("🔍 执行综合搜索", key="comprehensive_search_btn"):
                if comprehensive_query:
                    with st.spinner("正在执行综合搜索..."):
                        try:
                            # 确保searcher已初始化
                            if st.session_state.graph_searcher is None:
                                st.session_state.graph_searcher = QualityKnowledgeGraphSearcher(graph_builder)
                            
                            searcher = st.session_state.graph_searcher
                            
                            # 使用安全的异步执行函数
                            results = safe_async_execute(
                                searcher.comprehensive_search, 
                                comprehensive_query, 
                                limit=3
                            )
                            
                            st.session_state.search_results = {
                                'type': 'comprehensive',
                                'query': comprehensive_query,
                                'results': results
                            }
                            st.success("综合搜索完成")
                                
                        except Exception as e:
                            st.error(f"综合搜索失败: {str(e)}")
                else:
                    st.warning("请输入搜索查询")
        
        with search_tab4:
            st.write("**图谱统计信息**")
            
            if st.button("📊 获取图谱统计", key="graph_stats_btn"):
                with st.spinner("正在获取图谱统计..."):
                    try:
                        import asyncio
                        loop = asyncio.new_event_loop()
                        asyncio.set_event_loop(loop)
                        
                        try:
                            # 确保searcher已初始化
                            if st.session_state.graph_searcher is None:
                                st.session_state.graph_searcher = QualityKnowledgeGraphSearcher(graph_builder)
                            
                            searcher = st.session_state.graph_searcher
                            summary = loop.run_until_complete(searcher.get_graph_summary())
                            
                            st.session_state.search_results = {
                                'type': 'statistics',
                                'summary': summary
                            }
                            st.success("图谱统计获取完成")
                        finally:
                            loop.close()
                            
                    except Exception as e:
                        st.error(f"获取统计信息失败: {str(e)}")
        
        # 显示搜索结果
        if st.session_state.search_results:
            st.subheader("📋 搜索结果")
            display_search_results(st.session_state.search_results)
        
        st.divider()
        
        # 显示图谱统计
        st.subheader("📊 图谱统计信息")
        stats = graph_result["statistics"]
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("实体数量", stats["total_entities"])
        
        with col2:
            st.metric("关系数量", stats["total_relationships"])
        
        with col3:
            st.metric("图谱密度", f"{stats['graph_density']:.3f}")
        
        with col4:
            st.metric("连通组件", stats["connected_components"])
        
        # 实体类型分布
        st.subheader("📈 实体类型分布")
        entity_types = stats["entity_type_distribution"]
        fig = px.pie(values=list(entity_types.values()), names=list(entity_types.keys()),
                    title="实体类型分布")
        st.plotly_chart(fig, use_container_width=True)
        
        # 关系类型分布
        st.subheader("🔗 关系类型分布")
        rel_types = stats["relationship_type_distribution"]
        fig = px.bar(x=list(rel_types.keys()), y=list(rel_types.values()),
                    title="关系类型分布")
        st.plotly_chart(fig, use_container_width=True)
        
        # 可视化图谱
        st.subheader("🎨 知识图谱可视化")
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("生成图谱图片", type="secondary"):
                with st.spinner("正在生成图谱图片..."):
                    try:
                        image_path = graph_builder.visualize_graph("knowledge_graph.png")
                        if image_path and os.path.exists(image_path):
                            st.session_state.graph_image_path = image_path
                            st.success("图谱图片生成成功！")
                        else:
                            st.error("图谱图片生成失败，请检查系统配置")
                    except Exception as e:
                        st.error(f"生成图谱图片时出错: {str(e)}")
                        st.info("提示：请确保系统已安装matplotlib和相关依赖")
        
        with col2:
            if st.button("分析图谱模式", type="secondary"):
                with st.spinner("正在分析图谱模式..."):
                    try:
                        patterns = graph_analyzer.find_quality_patterns()
                        st.session_state.graph_patterns = patterns
                        st.success("图谱模式分析完成！")
                    except Exception as e:
                        st.error(f"图谱分析出错: {str(e)}")
        
        # 显示图谱图片
        if 'graph_image_path' in st.session_state and st.session_state.graph_image_path:
            image_path = st.session_state.graph_image_path
            if os.path.exists(image_path):
                st.image(image_path, caption="质量知识图谱", use_column_width=True)
                
                # 提供下载链接
                with open(image_path, "rb") as file:
                    st.download_button(
                        label="下载图谱图片",
                        data=file.read(),
                        file_name="quality_knowledge_graph.png",
                        mime="image/png"
                    )
        
        # 显示图谱分析结果
        if 'graph_patterns' in st.session_state and st.session_state.graph_patterns:
            patterns = st.session_state.graph_patterns
            
            st.subheader("🔍 图谱分析结果")
            
            # 频繁根因
            if "frequent_causes" in patterns and patterns["frequent_causes"]:
                st.write("**频繁根因:**")
                for cause in patterns["frequent_causes"][:5]:
                    st.write(f"- {cause['cause']} (出现{cause['frequency']}次)")
            
            # 常用解决方案
            if "common_solutions" in patterns and patterns["common_solutions"]:
                st.write("**常用解决方案:**")
                for solution in patterns["common_solutions"][:5]:
                    st.write(f"- {solution['solution']} (应用{solution['frequency']}次)")
            
            # 问题聚类
            if "problem_clusters" in patterns and patterns["problem_clusters"]:
                st.write("**问题聚类:**")
                for cluster in patterns["problem_clusters"][:3]:
                    st.write(f"- 聚类{cluster['cluster_id']}: {cluster['size']}个问题")
    
    else:
        st.info("请先点击'构建知识图谱'按钮来构建知识图谱")


def display_search_results(search_results):
    """显示搜索结果"""
    if not search_results:
        st.info("暂无搜索结果")
        return
    
    result_type = search_results.get('type', 'unknown')
    
    if result_type == 'basic':
        st.write(f"**基本搜索结果** - 查询: '{search_results['query']}'")
        results = search_results['results']
        
        if results:
            for i, result in enumerate(results, 1):
                with st.expander(f"结果 {i}: {result.fact[:60]}...", expanded=False):
                    st.write(f"**UUID**: {result.uuid}")
                    st.write(f"**事实**: {result.fact}")
                    
                    if hasattr(result, 'valid_at') and result.valid_at:
                        st.write(f"**有效期从**: {result.valid_at}")
                    if hasattr(result, 'invalid_at') and result.invalid_at:
                        st.write(f"**有效期至**: {result.invalid_at}")
        else:
            st.info("未找到相关结果")
    
    elif result_type == 'professional':
        st.write(f"**专业搜索结果** - 类型: {search_results['search_type']}, 查询: '{search_results['query']}'")
        results = search_results['results']
        
        if results:
            for i, result in enumerate(results, 1):
                with st.expander(f"结果 {i}: {result.fact[:60]}...", expanded=False):
                    st.write(f"**UUID**: {result.uuid}")
                    st.write(f"**事实**: {result.fact}")
                    
                    if hasattr(result, 'valid_at') and result.valid_at:
                        st.write(f"**有效期从**: {result.valid_at}")
                    if hasattr(result, 'invalid_at') and result.invalid_at:
                        st.write(f"**有效期至**: {result.invalid_at}")
        else:
            st.info("未找到相关结果")
    
    elif result_type == 'comprehensive':
        st.write(f"**综合搜索结果** - 查询: '{search_results['query']}'")
        results = search_results['results']
        
        # 基本搜索结果
        if results.get('basic_search'):
            st.write("**基本搜索结果:**")
            basic_results = results['basic_search']
            for i, result in enumerate(basic_results[:3], 1):
                with st.expander(f"基本结果 {i}: {result.fact[:50]}...", expanded=False):
                    st.write(f"**事实**: {result.fact}")
        
        # 节点搜索结果
        if results.get('node_search') and results['node_search'].nodes:
            st.write("**节点搜索结果:**")
            node_results = results['node_search']
            for i, node in enumerate(node_results.nodes[:3], 1):
                with st.expander(f"节点 {i}: {node.name}", expanded=False):
                    st.write(f"**节点名称**: {node.name}")
                    st.write(f"**内容摘要**: {node.summary[:100]}...")
                    st.write(f"**节点标签**: {', '.join(node.labels)}")
                    st.write(f"**创建时间**: {node.created_at}")
        
        # 中心节点搜索结果
        if results.get('center_node_search'):
            st.write("**中心节点搜索结果:**")
            center_results = results['center_node_search']
            for i, result in enumerate(center_results[:3], 1):
                with st.expander(f"中心节点结果 {i}: {result.fact[:50]}...", expanded=False):
                    st.write(f"**事实**: {result.fact}")
    
    elif result_type == 'statistics':
        st.write("**图谱统计信息:**")
        summary = search_results['summary']
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("节点数量", summary.get('node_count', 0))
        
        with col2:
            st.metric("边数量", summary.get('edge_count', 0))
        
        with col3:
            st.metric("总元素", summary.get('total_elements', 0))
        
        if 'error' in summary:
            st.warning(f"统计信息获取时出现警告: {summary['error']}")
    
    else:
        st.info("未知的搜索结果类型")


def show_risk_assessment():
    """显示风险评估页面"""
    st.header("⚠️ 风险评估与预测")
    
    # 生成示例质量数据
    sample_data = create_sample_quality_data()
    
    if st.button("⚠️ 开始风险评估", type="primary"):
        with st.spinner("正在进行风险评估..."):
            # 执行风险评估
            risk_result = risk_assessor.assess_quality_risk(sample_data)
            
            # 显示风险评分
            st.subheader("📊 风险评分")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("风险分数", f"{risk_result['risk_score']:.1f}")
            
            with col2:
                risk_level = risk_result['risk_level']
                color = "red" if risk_level in ["严重", "高"] else "orange" if risk_level == "中" else "green"
                st.markdown(f"**风险等级**: <span style='color: {color}'>{risk_level}</span>", 
                           unsafe_allow_html=True)
            
            with col3:
                st.metric("异常问题", len(risk_result['anomalies']['anomalies']))
            
            # 风险分数计算公式说明
            with st.expander("📋 风险分数计算公式说明", expanded=False):
                st.markdown("""
                **风险分数计算公式：**
                
                风险分数 = 严重程度风险 + 频率风险 + 复杂度风险 + 未解决风险 + 平均严重程度风险 + 趋势风险 + 异常风险 + 基础风险
                
                **各项风险计算：**
                - **严重程度风险** = 高严重程度比例 × 40分
                - **频率风险** = min(最近问题率 × 20, 30分)
                - **复杂度风险** = 高复杂度比例 × 30分
                - **未解决风险** = 未解决比例 × 25分
                - **平均严重程度风险** = (平均严重程度 - 1) × 15分
                - **趋势风险** = min(趋势斜率 × 30, 20分)
                - **异常风险** = 异常率 × 40分
                - **基础风险** = min(问题数量 × 2, 20分)
                
                **风险等级划分：**
                - 严重：80-100分
                - 高：60-79分
                - 中：40-59分
                - 低：20-39分
                - 很低：0-19分
                """)
            
            # 风险指标
            st.subheader("📈 风险指标")
            metrics = risk_result['metrics']
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.write(f"**高严重程度比例**: {metrics.get('high_severity_ratio', 0):.1%}")
                st.write(f"**未解决比例**: {metrics.get('unresolved_ratio', 0):.1%}")
                st.write(f"**平均复杂度**: {metrics.get('avg_complexity', 0):.1f}")
            
            with col2:
                st.write(f"**最近问题率**: {metrics.get('recent_issue_rate', 0):.1f} 问题/天")
                st.write(f"**高复杂度比例**: {metrics.get('high_complexity_ratio', 0):.1%}")
                st.write(f"**趋势斜率**: {metrics.get('trend_slope', 0):.2f}")
            
            # 异常检测
            st.subheader("🚨 异常检测")
            anomalies = risk_result['anomalies']
            
            if anomalies['anomalies']:
                st.write(f"发现 {len(anomalies['anomalies'])} 个异常问题:")
                
                # 异常分数解释
                with st.expander("📊 异常分数说明", expanded=False):
                    st.markdown("""
                    **异常分数解释：**
                    - **分数范围**：-1.0 到 1.0
                    - **分数含义**：
                      - 接近 -1.0：高度异常，与正常模式差异很大
                      - 接近 0：边界异常，略微偏离正常模式
                      - 接近 1.0：正常，符合预期模式
                    - **判断标准**：分数 < 0 通常被认为是异常
                    - **异常程度**：分数越接近 -1.0，异常程度越高
                    """)
                
                for i, anomaly in enumerate(anomalies['anomalies'][:5], 1):
                    # 根据问题ID获取问题描述
                    issue_id = anomaly['issue_id']
                    issue_description = "未知问题"
                    issue_severity = "未知"
                    
                    # 从示例数据中查找问题描述
                    for issue in sample_data:
                        if str(issue.get('id', '')) == str(issue_id):
                            issue_description = issue.get('description', '未知问题')
                            issue_severity = issue.get('severity', '未知')
                            break
                    
                    # 异常程度判断
                    anomaly_score = anomaly['anomaly_score']
                    if anomaly_score < -0.5:
                        anomaly_level = "高度异常"
                        level_color = "red"
                    elif anomaly_score < -0.2:
                        anomaly_level = "中度异常"
                        level_color = "orange"
                    else:
                        anomaly_level = "轻度异常"
                        level_color = "yellow"
                    
                    st.markdown(f"""
                    **异常问题 {i}：**
                    - **问题ID**: {anomaly['issue_id']}
                    - **问题描述**: {issue_description}
                    - **严重程度**: {issue_severity}
                    - **异常分数**: {anomaly['anomaly_score']:.3f}
                    - **异常程度**: <span style="color: {level_color}">{anomaly_level}</span>
                    - **异常特征**: {anomaly.get('features', {})}
                    """, unsafe_allow_html=True)
                    st.write("---")
            else:
                st.info("未发现异常问题")
            
            # 未来风险预测
            st.subheader("🔮 未来风险预测")
            future_risks = risk_result['future_risks']
            
            if 'future_predictions' in future_risks:
                predictions = future_risks['future_predictions']
                st.write("未来7天问题数量预测:")
                
                pred_df = pd.DataFrame(predictions, columns=["日期", "预测数量"])
                fig = px.line(pred_df, x="日期", y="预测数量", title="未来问题数量预测")
                st.plotly_chart(fig, use_container_width=True)
            
            # 风险建议
            st.subheader("💡 风险建议")
            recommendations = risk_result['recommendations']
            
            for i, rec in enumerate(recommendations, 1):
                priority_color = {"高": "red", "中": "orange", "低": "green"}.get(rec['priority'], "gray")
                
                with st.expander(f"{i}. {rec['title']} ({rec['priority']}优先级)", expanded=True):
                    st.markdown(f"**类型**: {rec['type']}")
                    st.markdown(f"**优先级**: <span style='color: {priority_color}'>{rec['priority']}</span>", unsafe_allow_html=True)
                    st.markdown(f"**描述**: {rec['description']}")
                    
                    # 显示建议行动
                    if 'action' in rec and rec['action']:
                        st.markdown("**建议行动**:")
                        actions = rec['action'].split('\n')
                        for action in actions:
                            if action.strip():
                                st.markdown(f"- {action.strip()}")
                    
                    # 显示时间线
                    if 'timeline' in rec and rec['timeline']:
                        st.markdown(f"**实施时间线**: {rec['timeline']}")
                    
                    # 显示预期效果
                    if 'expected_effect' in rec and rec['expected_effect']:
                        st.markdown(f"**预期效果**: {rec['expected_effect']}")


def show_improvement_suggestions():
    """显示改进建议页面（LLM增强版）"""
    st.header("💡 质量改进建议")
    
    # 初始化session state
    if 'improvement_result' not in st.session_state:
        st.session_state.improvement_result = None
    if 'personalized_result' not in st.session_state:
        st.session_state.personalized_result = None
    if 'adaptive_result' not in st.session_state:
        st.session_state.adaptive_result = None
    
    # 创建选项卡
    tab1, tab2, tab3, tab4 = st.tabs(["🤖 LLM智能建议", "👤 个性化建议", "🔄 自适应建议", "📊 建议分析"])
    
    with tab1:
        st.subheader("🤖 LLM智能改进建议")
        
        # 生成示例分析数据
        analysis_data = create_sample_analysis_data()
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            if st.button("💡 生成LLM智能建议", type="primary"):
                with st.spinner("正在使用LLM生成智能建议..."):
                    try:
                        # 生成LLM改进建议
                        suggestions_result = improvement_generator.generate_improvement_suggestions(analysis_data)
                        st.session_state.improvement_result = suggestions_result
                        st.success("LLM智能建议生成完成！")
                    except Exception as e:
                        st.error(f"LLM建议生成失败: {str(e)}")
                        st.info("将使用传统模板方法作为备用")
                        # 使用传统方法作为备用
                        suggestions_result = improvement_generator._generate_traditional_suggestions(analysis_data)
                        st.session_state.improvement_result = suggestions_result
        
        with col2:
            if st.session_state.improvement_result:
                llm_enhanced = st.session_state.improvement_result.get('llm_enhanced', False)
                if llm_enhanced:
                    st.success("✅ LLM增强模式")
                else:
                    st.warning("⚠️ 传统模板模式")
        
        # 显示LLM建议结果
        if st.session_state.improvement_result:
            display_improvement_results(st.session_state.improvement_result, "LLM智能建议")
    
    with tab2:
        st.subheader("👤 个性化改进建议")
        
        # 用户偏好设置
        st.write("**设置个性化偏好**")
        
        col1, col2 = st.columns(2)
        
        with col1:
            team_size = st.selectbox("团队规模", ["小型", "中型", "大型"], index=1)
            budget_level = st.selectbox("预算水平", ["有限", "中等", "充足"], index=1)
            timeline_preference = st.selectbox("时间偏好", ["快速", "中等", "充分"], index=1)
        
        with col2:
            focus_areas = st.multiselect(
                "关注领域",
                ["质量", "效率", "稳定性", "安全性", "用户体验", "成本控制"],
                default=["质量", "效率", "稳定性"]
            )
            team_capabilities = st.multiselect(
                "团队能力",
                ["前端开发", "后端开发", "数据库管理", "DevOps", "测试", "安全"],
                default=["前端开发", "后端开发"]
            )
        
        if st.button("👤 生成个性化建议", type="primary"):
            with st.spinner("正在生成个性化建议..."):
                try:
                    user_preferences = {
                        "team_size": team_size,
                        "budget_level": budget_level,
                        "timeline_preference": timeline_preference,
                        "focus_areas": focus_areas,
                        "team_capabilities": team_capabilities
                    }
                    
                    analysis_data = create_sample_analysis_data()
                    personalized_result = improvement_generator.generate_personalized_suggestions(
                        analysis_data, user_preferences
                    )
                    st.session_state.personalized_result = personalized_result
                    st.success("个性化建议生成完成！")
                except Exception as e:
                    st.error(f"个性化建议生成失败: {str(e)}")
        
        # 显示个性化建议结果
        if st.session_state.personalized_result:
            display_improvement_results(st.session_state.personalized_result, "个性化建议")
    
    with tab3:
        st.subheader("🔄 自适应改进建议")
        
        # 历史反馈输入
        st.write("**输入历史反馈数据**")
        
        # 模拟历史反馈数据
        if st.button("📊 加载示例历史反馈", type="secondary"):
            historical_feedback = [
                {
                    "type": "根因解决",
                    "approach": "架构重构",
                    "method": "微服务拆分",
                    "success": True,
                    "effectiveness": 0.8,
                    "date": "2024-01-15"
                },
                {
                    "type": "预防措施",
                    "approach": "代码审查",
                    "method": "强制代码审查",
                    "success": False,
                    "effectiveness": 0.3,
                    "date": "2024-01-10"
                },
                {
                    "type": "技术优化",
                    "approach": "性能优化",
                    "method": "缓存优化",
                    "success": True,
                    "effectiveness": 0.9,
                    "date": "2024-01-20"
                }
            ]
            st.session_state.historical_feedback = historical_feedback
            st.success("示例历史反馈数据已加载")
        
        # 显示历史反馈
        if 'historical_feedback' in st.session_state:
            st.write("**历史反馈数据:**")
            feedback_df = pd.DataFrame(st.session_state.historical_feedback)
            st.dataframe(feedback_df, use_container_width=True)
        
        if st.button("🔄 生成自适应建议", type="primary"):
            with st.spinner("正在生成自适应建议..."):
                try:
                    analysis_data = create_sample_analysis_data()
                    historical_feedback = st.session_state.get('historical_feedback', [])
                    
                    adaptive_result = improvement_generator.generate_adaptive_suggestions(
                        analysis_data, historical_feedback
                    )
                    st.session_state.adaptive_result = adaptive_result
                    st.success("自适应建议生成完成！")
                except Exception as e:
                    st.error(f"自适应建议生成失败: {str(e)}")
        
        # 显示自适应建议结果
        if st.session_state.adaptive_result:
            display_improvement_results(st.session_state.adaptive_result, "自适应建议")
    
    with tab4:
        st.subheader("📊 建议分析")
        
        # 比较不同建议类型
        if st.session_state.improvement_result or st.session_state.personalized_result or st.session_state.adaptive_result:
            st.write("**建议类型对比分析**")
            
            comparison_data = []
            
            if st.session_state.improvement_result:
                result = st.session_state.improvement_result
                comparison_data.append({
                    "类型": "LLM智能建议",
                    "建议数量": result['summary']['total_suggestions'],
                    "高优先级": result['summary']['priority_distribution']['高'],
                    "LLM增强": result.get('llm_enhanced', False)
                })
            
            if st.session_state.personalized_result:
                result = st.session_state.personalized_result
                comparison_data.append({
                    "类型": "个性化建议",
                    "建议数量": result['summary']['total_suggestions'],
                    "高优先级": result['summary']['priority_distribution']['高'],
                    "个性化": result.get('personalization_applied', False)
                })
            
            if st.session_state.adaptive_result:
                result = st.session_state.adaptive_result
                comparison_data.append({
                    "类型": "自适应建议",
                    "建议数量": result['summary']['total_suggestions'],
                    "高优先级": result['summary']['priority_distribution']['高'],
                    "自适应": result.get('adaptation_applied', False)
                })
            
            if comparison_data:
                comparison_df = pd.DataFrame(comparison_data)
                st.dataframe(comparison_df, use_container_width=True)
                
                # 可视化对比
                col1, col2 = st.columns(2)
                
                with col1:
                    fig = px.bar(comparison_df, x="类型", y="建议数量", title="建议数量对比")
                    st.plotly_chart(fig, use_container_width=True)
                
                with col2:
                    fig = px.bar(comparison_df, x="类型", y="高优先级", title="高优先级建议对比")
                    st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("请先生成建议后再查看分析")


def display_improvement_results(result, title):
    """显示改进建议结果"""
    st.subheader(f"📊 {title}摘要")
    summary = result['summary']
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("总建议数", summary['total_suggestions'])
    
    with col2:
        st.metric("高优先级", summary['priority_distribution']['高'])
    
    with col3:
        st.metric("中优先级", summary['priority_distribution']['中'])
    
    with col4:
        st.metric("低优先级", summary['priority_distribution']['低'])
    
    # 建议列表
    st.subheader("📋 改进建议")
    suggestions = result['suggestions']
    
    for i, suggestion in enumerate(suggestions[:10], 1):  # 显示前10个建议
        priority = suggestion['priority']
        priority_color = {"高": "red", "中": "orange", "低": "green"}.get(priority, "gray")
        
        with st.expander(f"{i}. {suggestion['title']} ({priority}优先级)", expanded=False):
            st.write(f"**类型**: {suggestion['type']}")
            st.write(f"**描述**: {suggestion['description']}")
            st.write(f"**优先级**: {priority}")
            
            # 显示优先级分数（如果有）
            if 'priority_score' in suggestion:
                st.write(f"**优先级分数**: {suggestion['priority_score']:.1f}")
            
            # 显示置信度（如果有）
            if 'confidence' in suggestion:
                st.write(f"**置信度**: {suggestion['confidence']:.2f}")
            
            # 显示严重程度（如果有）
            if 'severity' in suggestion:
                st.write(f"**严重程度**: {suggestion['severity']}")
            
            # 显示紧急程度（如果有）
            if 'urgency' in suggestion:
                st.write(f"**紧急程度**: {suggestion['urgency']}")
            
            st.write(f"**时间线**: {suggestion.get('timeline', '未指定')}")
            st.write(f"**难度**: {suggestion.get('difficulty', '未指定')}")
            st.write(f"**预期效果**: {suggestion.get('expected_effect', '未指定')}")
            
            # 显示资源需求（如果有）
            if 'resource_requirements' in suggestion:
                st.write(f"**资源需求**: {suggestion['resource_requirements']}")
            
            # 显示成功指标（如果有）
            if 'success_metrics' in suggestion:
                st.write("**成功指标**:")
                for metric in suggestion['success_metrics']:
                    st.write(f"- {metric}")
            
            # 显示实施指导（如果有）
            if 'implementation_guidance' in suggestion:
                guidance = suggestion['implementation_guidance']
                st.write("**实施指导**:")
                
                if 'implementation_steps' in guidance:
                    st.write("**实施步骤**:")
                    for step in guidance['implementation_steps']:
                        st.write(f"{step['step']}. {step['title']} - {step['description']}")
                
                if 'risk_mitigation' in guidance:
                    st.write("**风险缓解**:")
                    for risk in guidance['risk_mitigation']:
                        st.write(f"- {risk['risk']} (概率: {risk['probability']}, 影响: {risk['impact']})")
                        st.write(f"  缓解措施: {risk['mitigation']}")
            
            if 'actions' in suggestion:
                st.write("**具体行动**:")
                for action in suggestion['actions']:
                    st.write(f"- {action}")
    
    # 实施计划
    if 'implementation_plan' in result:
        st.subheader("📅 实施计划")
        implementation_plan = result['implementation_plan']
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**高优先级项目**")
            for item in implementation_plan.get('high_priority_items', [])[:5]:
                st.write(f"- {item['title']}")
        
        with col2:
            st.write("**资源需求**")
            resources = implementation_plan.get('resource_requirements', {})
            if resources:
                st.write(f"- 总工作量: {resources.get('total_effort', 'N/A')}")
                st.write(f"- 建议团队规模: {resources.get('estimated_team_size', 'N/A')}")
                st.write(f"- 预估成本: ¥{resources.get('estimated_cost', 0):,}")
        
        # 显示实施阶段（如果有）
        if 'phases' in implementation_plan:
            st.write("**实施阶段**")
            for phase in implementation_plan['phases']:
                st.write(f"- {phase['phase']}: {phase['duration']}")
    
    # 效果预测
    if 'effect_prediction' in result:
        st.subheader("🔮 效果预测")
        effect_prediction = result['effect_prediction']
        
        current = effect_prediction.get('current_state', {})
        predicted = effect_prediction.get('predicted_state', {})
        improvements = effect_prediction.get('improvements', {})
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if 'risk_score' in current and 'risk_score' in predicted:
                st.metric("当前风险分数", f"{current['risk_score']:.1f}")
                st.metric("预测风险分数", f"{predicted['risk_score']:.1f}")
        
        with col2:
            if 'issue_count' in current and 'issue_count' in predicted:
                st.metric("当前问题数", current['issue_count'])
                st.metric("预测问题数", predicted['issue_count'])
        
        with col3:
            if 'quality_score' in current and 'quality_score' in predicted:
                st.metric("当前质量分数", f"{current['quality_score']:.1f}")
                st.metric("预测质量分数", f"{predicted['quality_score']:.1f}")
        
        # 显示改进幅度
        if improvements:
            st.write("**预期改进幅度**")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                if 'risk_reduction' in improvements:
                    st.metric("风险降低", f"{improvements['risk_reduction']:.1f}%")
            
            with col2:
                if 'issue_reduction' in improvements:
                    st.metric("问题减少", f"{improvements['issue_reduction']:.1f}%")
            
            with col3:
                if 'quality_improvement' in improvements:
                    st.metric("质量提升", f"{improvements['quality_improvement']:.1f}%")
    
    # 学习洞察（仅自适应建议）
    if 'learning_insights' in result:
        st.subheader("🧠 学习洞察")
        insights = result['learning_insights']
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**成功模式**")
            for pattern in insights.get('successful_patterns', []):
                st.write(f"- {pattern}")
        
        with col2:
            st.write("**失败模式**")
            for pattern in insights.get('failed_patterns', []):
                st.write(f"- {pattern}")


def show_data_analysis():
    """显示数据分析页面"""
    st.header("📈 数据分析")
    
    # 生成示例数据
    sample_data = create_sample_analysis_data()
    
    # 数据概览
    st.subheader("📊 数据概览")
    
    # 创建示例图表
    col1, col2 = st.columns(2)
    
    with col1:
        # 问题趋势
        dates = pd.date_range(start='2024-01-01', end='2024-01-31', freq='D')
        issue_counts = np.random.poisson(3, len(dates))
        trend_df = pd.DataFrame({'date': dates, 'count': issue_counts})
        
        fig = px.line(trend_df, x='date', y='count', title='问题数量趋势')
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # 严重程度分布
        severity_data = pd.DataFrame({
            'severity': ['低', '中', '高', '严重'],
            'count': [15, 25, 12, 8]
        })
        
        fig = px.pie(severity_data, values='count', names='severity', title='严重程度分布')
        st.plotly_chart(fig, use_container_width=True)
    
    # 根因分析统计
    st.subheader("🔍 根因分析统计")
    
    root_causes = ['设计缺陷', '实现错误', '测试不足', '环境问题', '需求不明确']
    cause_counts = [8, 12, 6, 4, 5]
    
    cause_df = pd.DataFrame({'root_cause': root_causes, 'count': cause_counts})
    fig = px.bar(cause_df, x='root_cause', y='count', title='根因分布')
    st.plotly_chart(fig, use_container_width=True)
    
    # 解决方案效果
    st.subheader("💡 解决方案效果")
    
    solutions = ['代码审查', '自动化测试', '环境优化', '流程改进', '培训提升']
    effectiveness = [0.85, 0.78, 0.72, 0.68, 0.75]
    
    solution_df = pd.DataFrame({'solution': solutions, 'effectiveness': effectiveness})
    fig = px.bar(solution_df, x='solution', y='effectiveness', title='解决方案有效性')
    st.plotly_chart(fig, use_container_width=True)


def show_system_settings():
    """显示系统设置页面"""
    st.header("⚙️ 系统设置")
    
    # LLM设置
    st.subheader("🤖 LLM设置")
    
    col1, col2 = st.columns(2)
    
    with col1:
        ollama_url = st.text_input("Ollama服务地址", value="http://localhost:11434")
        ollama_model = st.text_input("模型名称", value="qwen2.5:3b-32k")
    
    with col2:
        if st.button("测试LLM连接"):
            try:
                test_response = llm_client.generate_text("测试连接")
                if test_response:
                    st.success("LLM连接成功！")
                else:
                    st.error("LLM连接失败！")
            except Exception as e:
                st.error(f"LLM连接失败: {str(e)}")
    
    # 知识图谱设置
    st.subheader("🕸️ 知识图谱设置")
    
    graphiti_api_key = st.text_input("Graphiti API Key", type="password")
    graphiti_base_url = st.text_input("Graphiti服务地址", value="https://api.graphiti.ai")
    
    # 分析参数设置
    st.subheader("📊 分析参数设置")
    
    col1, col2 = st.columns(2)
    
    with col1:
        confidence_threshold = st.slider("置信度阈值", 0.0, 1.0, 0.7)
        max_text_length = st.number_input("最大文本长度", 100, 5000, 2000)
    
    with col2:
        risk_weight_severity = st.slider("严重程度权重", 0.0, 1.0, 0.3)
        risk_weight_frequency = st.slider("频率权重", 0.0, 1.0, 0.25)
    
    # 保存设置
    if st.button("💾 保存设置", type="primary"):
        st.success("设置已保存！")


def create_sample_data():
    """创建示例数据"""
    return [
        {"id": "1", "title": "登录超时", "severity": "高", "category": "性能问题", "status": "已解决"},
        {"id": "2", "title": "数据不一致", "severity": "中", "category": "数据质量问题", "status": "处理中"},
        {"id": "3", "title": "界面卡顿", "severity": "中", "category": "用户体验问题", "status": "已解决"},
        {"id": "4", "title": "安全漏洞", "severity": "严重", "category": "安全漏洞", "status": "待处理"},
        {"id": "5", "title": "API错误", "severity": "高", "category": "功能缺陷", "status": "已解决"},
        {"id": "6", "title": "兼容性问题", "severity": "低", "category": "兼容性问题", "status": "已解决"},
        {"id": "7", "title": "内存泄漏", "severity": "高", "category": "性能问题", "status": "处理中"},
        {"id": "8", "title": "空指针异常", "severity": "严重", "category": "功能缺陷", "status": "待处理"},
        {"id": "9", "title": "数据库连接失败", "severity": "高", "category": "环境问题", "status": "已解决"},
        {"id": "10", "title": "权限错误", "severity": "中", "category": "功能缺陷", "status": "已解决"}
    ]


def create_trend_data():
    """创建趋势数据"""
    dates = pd.date_range(start='2024-01-01', end='2024-01-31', freq='D')
    counts = np.random.poisson(3, len(dates))
    return pd.DataFrame({'date': dates, 'count': counts})


def create_sample_quality_issues():
    """创建示例质量问题数据"""
    return [
        {
            "title": "用户登录超时",
            "description": "系统在高峰期出现用户登录超时问题，影响用户体验",
            "severity": "高",
            "category": "性能问题",
            "status": "已解决",
            "root_causes": ["系统负载过高", "数据库查询慢"],
            "solutions": ["优化数据库查询", "增加服务器资源"],
            "components": ["用户服务", "数据库", "负载均衡器"],
            "created_time": "2024-01-15T10:00:00Z"
        },
        {
            "title": "数据不一致",
            "description": "用户数据在不同模块间出现不一致的情况",
            "severity": "中",
            "category": "数据质量问题",
            "status": "处理中",
            "root_causes": ["数据同步机制问题", "事务处理不当"],
            "solutions": ["改进数据同步", "优化事务处理"],
            "components": ["数据服务", "缓存系统", "消息队列"],
            "created_time": "2024-01-20T14:30:00Z"
        },
        {
            "title": "安全漏洞",
            "description": "发现SQL注入漏洞，存在安全风险",
            "severity": "严重",
            "category": "安全漏洞",
            "status": "待处理",
            "root_causes": ["输入验证不足", "参数化查询缺失"],
            "solutions": ["加强输入验证", "使用参数化查询"],
            "components": ["API网关", "数据库", "安全模块"],
            "created_time": "2024-01-25T09:15:00Z"
        }
    ]


def create_sample_quality_data():
    """创建示例质量数据"""
    from datetime import datetime, timedelta
    import random
    
    # 生成最近30天内的随机时间
    now = datetime.now()
    base_time = now - timedelta(days=30)
    
    return [
        {
            "id": "1",
            "description": "系统响应超时",
            "severity": 3,  # 使用数字表示严重程度
            "category": "性能问题",
            "created_time": base_time + timedelta(days=random.randint(1, 30), hours=random.randint(0, 23)),
            "resolution_time": base_time + timedelta(days=random.randint(1, 30), hours=random.randint(0, 23)) + timedelta(hours=random.randint(1, 48)),
            "priority": "高",
            "root_causes": ["系统负载过高"],
            "components": ["用户服务", "数据库"],
            "root_cause_count": 1
        },
        {
            "id": "2",
            "description": "数据不一致",
            "severity": 2,
            "category": "数据质量问题",
            "created_time": base_time + timedelta(days=random.randint(1, 30), hours=random.randint(0, 23)),
            "resolution_time": None,
            "priority": "中",
            "root_causes": ["数据同步问题"],
            "components": ["数据服务", "缓存"],
            "root_cause_count": 1
        },
        {
            "id": "3",
            "description": "内存泄漏",
            "severity": 3,
            "category": "性能问题",
            "created_time": base_time + timedelta(days=random.randint(1, 30), hours=random.randint(0, 23)),
            "resolution_time": base_time + timedelta(days=random.randint(1, 30), hours=random.randint(0, 23)) + timedelta(hours=random.randint(1, 72)),
            "priority": "高",
            "root_causes": ["代码缺陷", "资源管理不当"],
            "components": ["应用服务", "内存管理"],
            "root_cause_count": 2
        },
        {
            "id": "4",
            "description": "安全漏洞",
            "severity": 4,
            "category": "安全漏洞",
            "created_time": base_time + timedelta(days=random.randint(1, 30), hours=random.randint(0, 23)),
            "resolution_time": None,
            "priority": "严重",
            "root_causes": ["输入验证不足", "权限控制缺陷"],
            "components": ["API网关", "安全模块"],
            "root_cause_count": 2
        },
        {
            "id": "5",
            "description": "界面卡顿",
            "severity": 2,
            "category": "用户体验问题",
            "created_time": base_time + timedelta(days=random.randint(1, 30), hours=random.randint(0, 23)),
            "resolution_time": base_time + timedelta(days=random.randint(1, 30), hours=random.randint(0, 23)) + timedelta(hours=random.randint(1, 24)),
            "priority": "中",
            "root_causes": ["前端性能问题"],
            "components": ["前端应用", "CDN"],
            "root_cause_count": 1
        }
    ]


def create_sample_analysis_data():
    """创建示例分析数据"""
    return {
        "root_cause_analysis": {
            "root_causes": [
                {"cause": "设计缺陷", "confidence": 0.8, "severity": "高"},
                {"cause": "实现错误", "confidence": 0.7, "severity": "中"}
            ],
            "direct_causes": [
                {"cause": "代码审查不足", "confidence": 0.6, "severity": "中"}
            ]
        },
        "risk_assessment": {
            "risk_score": 75,
            "risk_level": "高"
        },
        "pattern_analysis": {
            "statistics": {
                "total_texts": 25,
                "most_common_patterns": [
                    ("空指针异常", 5),
                    ("性能问题", 4),
                    ("数据不一致", 3)
                ]
            }
        },
        "graph_insights": {
            "critical_components": [
                {"component": "用户服务", "centrality_score": 0.8},
                {"component": "数据库", "centrality_score": 0.7}
            ]
        }
    }


def main():
    """主函数"""
    init_page()
    show_header()
    
    page = show_sidebar()
    
    if page == "📊 系统概览":
        show_overview()
    elif page == "🔍 文本分析":
        show_text_analysis()
    elif page == "🎯 模式识别":
        show_pattern_recognition()
    elif page == "🕸️ 知识图谱":
        show_knowledge_graph()
    elif page == "⚠️ 风险评估":
        show_risk_assessment()
    elif page == "💡 改进建议":
        show_improvement_suggestions()
    elif page == "📈 数据分析":
        show_data_analysis()
    elif page == "⚙️ 系统设置":
        show_system_settings()


if __name__ == "__main__":
    main()
