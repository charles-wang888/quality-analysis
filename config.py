"""
配置文件
"""
import os
from typing import Dict, Any

# Ollama配置
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL = "qwen2.5:3b-32k"

# 知识图谱配置
GRAPHITI_CONFIG = {
    "api_key": "",  # 使用本地Ollama，不需要API key
    "base_url": "http://localhost:11434",  # 使用本地Ollama服务
    "model": "qwen2.5:3b-32k"  # 使用本地qwen2.5:3b-32k模型
}

# 文本分析配置
TEXT_ANALYSIS_CONFIG = {
    "min_text_length": 10,
    "max_text_length": 2000,
    "confidence_threshold": 0.7
}

# 质量分析配置
QUALITY_ANALYSIS_CONFIG = {
    "risk_levels": ["低", "中", "高", "严重"],
    "defect_categories": [
        "功能缺陷", "性能问题", "安全漏洞", 
        "兼容性问题", "用户体验问题", "数据质量问题"
    ],
    "root_cause_categories": [
        "设计缺陷", "实现错误", "测试不足", 
        "环境问题", "需求不明确", "技术债务"
    ]
}

# API配置
API_CONFIG = {
    "host": "0.0.0.0",
    "port": 8000,
    "debug": True
}

# Web界面配置
WEB_CONFIG = {
    "title": "质量问题智能分析系统",
    "page_icon": "🔍",
    "layout": "wide"
}
