"""
质量问题智能分析系统 - 主程序入口
"""
import uvicorn
import streamlit as st
import sys
import os
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).parent
sys.path.append(str(project_root))

from config import API_CONFIG, WEB_CONFIG


def run_streamlit_app():
    """运行Streamlit Web应用"""
    import subprocess
    
    try:
        # 启动Streamlit应用
        subprocess.run([
            "streamlit", "run", 
            str(project_root / "web" / "app.py"),
            "--server.port", "8501",
            "--server.address", "localhost",
            "--browser.gatherUsageStats", "false",
            "--server.headless", "true"
        ])
    except KeyboardInterrupt:
        print("\n👋 系统已停止")
    except Exception as e:
        print(f"❌ 启动失败: {e}")


# FastAPI相关代码已移除，只保留Web界面启动方式


def check_dependencies():
    """检查依赖项"""
    print("🔍 检查系统依赖...")
    
    # 检查Python包 - 使用正确的导入名称
    required_packages = {
        "streamlit": "streamlit",
        "pandas": "pandas", 
        "numpy": "numpy",
        "sklearn": "scikit-learn",  # 导入名: 包名
        "plotly": "plotly",
        "networkx": "networkx",
        "matplotlib": "matplotlib",
        "requests": "requests"
    }
    
    missing_packages = []
    for import_name, package_name in required_packages.items():
        try:
            __import__(import_name)
        except ImportError:
            missing_packages.append(package_name)
    
    if missing_packages:
        print(f"❌ 缺少以下依赖包: {', '.join(missing_packages)}")
        print("请运行: pip install -r requirements.txt")
        return False
    
    print("✅ 依赖检查完成")
    return True


def show_startup_info():
    """显示启动信息"""
    print("=" * 60)
    print("🔍 质量问题智能分析系统")
    print("=" * 60)
    print("📋 功能特性:")
    print("  • 质量问题文本挖掘与根因分析")
    print("  • 缺陷模式识别与分类")
    print("  • 基于知识图谱的质量关联分析")
    print("  • 预测性质量管理与风险评估")
    print("  • 质量改进建议生成系统")
    print("=" * 60)
    print("🚀 正在启动Web界面...")
    print("=" * 60)


def main():
    """主函数"""
    show_startup_info()
    
    try:
        # 检查依赖
        if not check_dependencies():
            print("❌ 依赖检查失败，请安装所需依赖后重试")
            print("运行命令: pip install -r requirements.txt")
            return
        
        # 检查Ollama服务
        print("🔍 检查Ollama服务...")
        try:
            import requests
            response = requests.get("http://localhost:11434/api/tags", timeout=5)
            if response.status_code == 200:
                print("✅ Ollama服务运行正常")
            else:
                print("⚠️  Ollama服务可能未运行，请确保已启动Ollama")
                print("启动命令: ollama serve")
        except:
            print("⚠️  无法连接到Ollama服务，请确保已启动Ollama")
            print("启动命令: ollama serve")
            print("拉取模型: ollama pull qwen2.5:3b-32k")
        
        # 直接启动Web界面
        print("🌐 启动Web界面...")
        print("📱 请在浏览器中访问: http://localhost:8501")
        print("⏹️  按 Ctrl+C 停止服务")
        print()
        
        run_streamlit_app()
        
    except KeyboardInterrupt:
        print("\n👋 系统已停止")
    except Exception as e:
        print(f"❌ 启动失败: {e}")
        print("请检查系统配置和依赖项")


if __name__ == "__main__":
    main()
