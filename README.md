# BERT 新闻分类项目

## 项目简介

这是一个基于BERT的新闻分类项目，包含多种模型实现，如随机森林、FastText、BERT、LLM以及模型蒸馏和量化版本。

## 项目结构

- `01-data/`: 数据处理和探索性分析
- `02-random_forest/`: 随机森林模型实现
- `03-fasttext/`: FastText模型实现
- `04-bert/`: BERT模型实现
- `05-LLM/`: 大语言模型实现
- `06-bert-quantization/`: BERT模型量化
- `07-bert_distil/`: BERT模型蒸馏
- `08-frontend/`: 前端界面

## 环境要求

- Python 3.8+
- PyTorch 2.0+
- Transformers 4.35+
- Flask 1.1+
- Node.js 20+
- npm 10+

## 快速开始

### 后端服务

```bash
# 启动BERT模型后端服务
python 04-bert/src/api.py
```

### 前端服务

```bash
# 进入前端目录
cd 08-frontend
# 安装依赖
npm install
# 启动前端服务
npm run dev
```

### 一键启动

```bash
# 运行启动脚本
start_project.bat
```

## 模型说明

1. **随机森林**: 传统机器学习方法，作为 baseline
2. **FastText**: 轻量级词向量模型
3. **BERT**: 基于Transformer的预训练模型
4. **LLM**: 大语言模型分类
5. **BERT量化**: 模型量化版本，减小模型体积
6. **BERT蒸馏**: 知识蒸馏版本，提高模型效率

## API接口

### 预测接口

- **URL**: `http://localhost:8004/predict`
- **方法**: POST
- **参数**: `{"text": "新闻文本"}`
- **返回**: 分类结果和置信度

## 前端界面

前端使用Vue 3 + Element Plus构建，提供简单的新闻分类界面，支持输入文本并查看分类结果。

## 许可证

MIT
