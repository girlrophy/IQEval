# 📊 IQEval：多智能体微调指令选取框架

IQEval 是一个面向大语言模型（LLM）微调场景的多智能体指令质量评估与选取框架。系统通过 **规划—评估—协商—决策** 四阶段协同机制，实现对指令数据的高效、可解释与可复现筛选。

## ✨ 核心特点

- 🧠 多智能体协作：规划、评估、协商与裁决分工明确  
- 🔍 多维质量评估：融合统计学指标、模型指标与 LLM 评估  
- ⚖️ 可解释决策：全过程可追踪、可复现、可审计  
- 🔧 高度可扩展：支持新增指标、领域、策略与模型  

## 🏗️ 系统整体架构

IQEval 的处理流程分为四个核心阶段：

1. **🧭 规划阶段（PlannerAgent）**  
   解析指令元信息，生成完整评估规划。

2. **📏 评估阶段（BasicEvalAgent + EvalAgents）**  
   执行统计/模型指标与基于 LLM 的质量评估。

3. **🗣️ 协商阶段（DebateAgents）**  
   通过多策略协商机制整合多智能体观点。

4. **⚖️ 决策阶段（JudgeAgent）**  
   综合所有信息输出最终质量评分与等级判定。

所有中间结果统一存储于 `IQEval_data/`，确保全过程可追溯。

## 🔍 各阶段功能说明

### 1️⃣ 规划阶段：PlannerAgent 🧭

**目标：** 将原始指令转化为结构化评估规划。

主要功能包括：

- 📌 **指令元信息解析**
  - 任务类别（生成/总结/改写/代码等）
  - 领域（通用/医学/法律/电力等）
  - 复杂度（基于长度、逻辑层级、推理深度等）

- 📊 **评估指标生成与约束**
  - 统计/模型指标：Length、MTLD、PPL、IFD、Naturalness、Coherence 等
  - LLM 指标：Accuracy、Clarity、Factual Consistency、Professionalism、Readability 等
  - 约束规则：
    - 每类指标选取 2–5 个
    - 权重归一化为 1.0

- 🧑‍🤝‍🧑 **智能体分配与协商策略选择**
  - 指定由哪个智能体评估哪些指标
  - 自适应选择协商策略（投票、加权、辩论、证据检索）

**输出：**  
👉 完整规划 = 元信息 + 指标集合与权重 + 智能体分配 + 协商策略

### 2️⃣ 评估阶段：BasicEvalAgent 与 EvalAgents 📏

#### 🔹 BasicEvalAgent（统计 + 模型指标）

```yaml
basic_eval_agent:
  metrics:
    - Length
    - MTLD
    - PPL
    - IFD
  ppl_model: gpt2
  batch_size: 8

**#### 🔹 EvalAgents（基于LLMs的指标）**

```yaml
basic_eval_agent:
  metrics:
    - Length
    - MTLD
    - PPL
    - IFD
  ppl_model: gpt2
  batch_size: 8


**#### 🔹 DebaterAgents**
```yaml
debate_agents:
  strategy: multi_round
  debate_round: 3

**#### 🔹 JudgeAgent**
```yaml
judge_agent:
  use_planner_plan: true
  use_metrics: true
  use_debate_logs: true
  output:
    save_path: IQEval_data/JudgeAgent.json


## 🧠 PlannerAgent 的训练流程（SWIFT：LoRA + DPO）
###IQEval 采用两阶段训练流程：

####🔹 阶段一：监督微调（LoRA）
目标： 学会生成格式规范、约束满足的评估规划。

脚本路径：PlannerAgent/ms-swift-main/examples/train/tuners/lora/train.sh

'''bash
bash PlannerAgent/ms-swift-main/examples/train/tuners/lora/train.sh
🔹 阶段二：偏好对齐（DPO）
目标： 让规划结果更符合人类偏好与策略约束。

脚本路径：PlannerAgent/ms-swift-main/examples/train/rlhf/dpo/lora.sh

'''bash
bash PlannerAgent/ms-swift-main/examples/train/rlhf/dpo/lora.sh
##🧰 环境与依赖
推荐 Python ≥ 3.9

###📦 安装依赖
'''bash
pip install -r requirements.txt


使用 scripts/ 与 ui/ 目录中的相关工具

####🔐 环境变量配置
'''bash
export OPENAI_API_KEY="your_api_key_here"
export DASHSCOPE_API_KEY="your_dashscope_key_here"
##🚀 快速上手
###1️⃣ 克隆项目
'''bash
git clone https://github.com/girlrophy/IQEval
###2️⃣ 安装依赖
'''bash
pip install -r requirements.txt
###3️⃣ 准备数据集
基础指令：alpaca_data_1000.json

DPO 数据：dpo-*-data.json

###4️⃣ 训练 PlannerAgent
'''bash
# LoRA 监督微调
bash PlannerAgent/ms-swift-main/examples/train/tuners/lora/train.sh

# DPO 偏好对齐
bash PlannerAgent/ms-swift-main/examples/train/rlhf/dpo/lora.sh
##5️⃣ 运行完整多智能体评估流程
PlannerAgent 生成规划

BasicEvalAgent + EvalAgents 执行评估

DebateAgents 进行协商

JudgeAgent 输出最终评分与等级

##🔬 复现与扩展建议
###📂 每阶段均保存输入输出到 IQEval_data/，保证可复现性

###➕ 新增指标或协商策略时同步扩展对应智能体与日志结构

###🌐 支持新领域或新任务类型时：

扩展 PlannerAgent 提示词与指标选择规则

定义新的领域 EvalAgents

调整 JudgeAgent 聚合权重策略


## 📬 联系方式

如有问题或建议，请通过以下方式联系：
- GitHub Issues: [https://github.com/girlrophy/IQEval/issues](https://github.com/girlrophy/IQEval/issues)
- 邮箱: [girlrophy@163.com]



