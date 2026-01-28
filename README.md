# 质量问题智能分析系统

基于LLM和Graphiti知识图谱的质量问题智能分析系统，提供质量问题文本挖掘、根因分析、缺陷模式识别、预测性质量管理等功能。

## 功能特性

- 🔍 **质量问题文本挖掘与根因分析**: 使用本地Qwen2.5:3b-32k模型进行文本分析和根因识别
- 🎯 **缺陷模式识别与分类**: 自动识别和分类不同类型的质量缺陷
- 🕸️ **基于知识图谱的质量关联分析**: 使用Graphiti构建动态知识图谱
- 📊 **预测性质量管理与风险评估**: 基于历史数据预测质量风险
- 💡 **质量改进建议生成系统**: 智能生成质量改进建议

## 技术栈

- **后端**: FastAPI + Python
- **LLM**: 本地Ollama Qwen2.5:3b-32k
- **知识图谱**: Graphiti
- **前端**: Streamlit
- **数据处理**: Pandas, NumPy, Scikit-learn

## 安装和运行

1. 安装依赖:
```bash
pip install -r requirements.txt
```

2. 启动Ollama服务（确保已安装Ollama）:
```bash
ollama serve
ollama pull qwen2.5:3b-32k
```

3. 运行系统:
```bash
python main.py
```

4. 访问Web界面:
```
http://localhost:8501
```

## 项目结构

```
quality-analysis/
├── main.py                 # 主程序入口
├── requirements.txt        # 依赖配置
├── config.py              # 配置文件
├── models/                 # 模型相关
│   ├── llm_client.py      # LLM客户端
│   ├── text_analyzer.py   # 文本分析器
│   └── pattern_classifier.py # 模式分类器
├── knowledge_graph/        # 知识图谱
│   ├── graph_builder.py   # 图谱构建器
│   └── graph_analyzer.py  # 图谱分析器
├── quality_analysis/       # 质量分析核心
│   ├── root_cause.py      # 根因分析
│   ├── risk_assessment.py # 风险评估
│   └── improvement.py     # 改进建议
├── web/                   # Web界面
│   ├── app.py            # Streamlit应用
│   └── components/       # UI组件
└── data/                 # 数据文件
    ├── samples/          # 示例数据
    └── models/           # 模型文件
```
