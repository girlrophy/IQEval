# 📊 AdaP-CoIS：基于多智能体自适应协作的微调指令选取框架

AdaP-CoIS 是一个面向大语言模型（LLM）微调场景的多智能体指令质量评估与选取框架。系统通过 **规划—评估—协商—决策** 四阶段协同机制，实现对指令数据的高效、可解释与可复现筛选。

![AdaP-CoIS 整体框架](整体框架.png)
---

## ✨ 核心特点

- 🧠 **多智能体协作**：规划、评估、协商与裁决分工明确，模拟专家组评审。
- 🔍 **多维质量评估**：融合统计学指标（Length/PPL/IFD）、传统模型指标与 LLM 语义评估。
- ⚖️ **可解释决策**：全过程日志化，评估路径可追踪、可复现、可审计。
- 🔧 **高度可扩展**：模块化设计，支持轻松新增指标、领域、协商策略与基础模型。

---

## 🏗️ 系统整体架构

AdaP-CoIS 的处理流程分为四个核心阶段，形成一个闭环的决策链条：

1. **🧭 规划阶段 (PlannerAgent)**：解析指令元信息，生成定制化的评估规划书。
2. **📏 评估阶段 (BasicEval & EvalAgents)**：并行执行统计指标计算与 LLM 维度打分。
3. **🗣️ 协商阶段 (DebaterAgents)**：通过多策略协商机制整合不同智能体的冲突观点。
4. **⚖️ 决策阶段 (JudgeAgent)**：综合全流程证据，输出最终质量评分与等级判定。

> **注意**：所有中间结果统一存储于 `AdaP-CoIS_data/` 目录下，确保评估透明度。

---

## 🔍 各阶段功能说明

### 1️⃣ 规划阶段：PlannerAgent 🧭
**目标**：将原始指令转化为结构化评估规划。
- **指令元信息解析**：识别任务类别（生成/改写/代码等）、领域及复杂度。
- **指标生成与约束**：从指标池中选取 2–5 个指标并进行权重归一化。
- **智能体与策略分配**：指定评估执行者及协商策略（投票/辩论等）。

### 2️⃣ 评估阶段：BasicEvalAgent 与 EvalAgents 📏

#### 🔹 BasicEvalAgent（统计 + 模型指标）
```yaml
basic_eval_agent:
  statistics-based_indicators:
    - Length
    - Alphanumeric
    - word_num
    - word_rep 
    - stopword
    - char_rep
    - MTLD
  model-based_indicators:
    - PPL
    - IFD
    - naturalness
    - coherence
    - understandability
    - groundness
  ppl_model: gpt2
  unieval_model: T5
  batch_size: 8
```

#### 🔹 EvalAgents（基于 LLMs 的指标）
```yaml
eval_agents:
  indicators:
    - Accuracy
    - Clarity
    - Factual Consistency
    - Professionalism
  llm_model: qwen-max、qwen-plus、qwen-turbo
```

### 3️⃣ 协商阶段：DebaterAgents 🗣️
通过多轮协商解决智能体间的评分歧义。
```yaml
debate_agents:
  strategy: multi_round
  debate_round: 2-4
  llm_model: qwen3-32B、qwen3-14B、qwen3-8B
```

### 4️⃣ 决策阶段：JudgeAgent ⚖️
综合 Planner 的权重、指标结果及辩论记录，给出最终定论。
```yaml
judge_agent:
  use_planner_plan: true
  use_indicators: true
  use_debate_logs: true
  output:
    save_path: AdaP-CoIS_data/JudgeAgent.json
```

---

## 🧠 PlannerAgent 的训练流程（SWIFT：LoRA + DPO）

AdaP-CoIS 采用两阶段训练流程以提升规划的有效性：

### 🔹 阶段一：监督微调（LoRA）
**目标**：学会生成格式规范、约束满足的评估规划。
**脚本**：`bash PlannerAgent/ms-swift-main/examples/train/tuners/lora/train.sh`

### 🔹 阶段二：偏好对齐（DPO）
**目标**：优化规划结果，使其更符合人类偏好与评估策略。
**脚本**：`bash PlannerAgent/ms-swift-main/examples/train/rlhf/dpo/lora.sh`

---

## 🧰 环境与依赖
推荐 Python ≥ 3.9

### 📦 安装依赖
```bash
# 安装依赖
pip install -r requirements.txt

# 开发模式安装（推荐）
pip install -e .
```

### 🔐 环境变量配置
```bash
export OPENAI_API_KEY="your_api_key_here"
export DASHSCOPE_API_KEY="your_dashscope_key_here"
```

### 🛠️ 命令行工具
安装项目后，您可以直接使用以下命令行工具：

```bash
# PlannerAgent: 生成评估规划

adap-cois-planner --model-path <模型路径> --lora-path <LoRA路径> --test-file <测试文件>

# BasicEvalAgent: 基本指标评估

adap-cois-basic --input <输入文件> --output <输出文件>

# EvalAgents: 基于LLM的指标评估

adap-cois-eval <输入文件> <输出文件>

# DebateAgents: 通过辩论解决评分歧义

adap-cois-debater <输入文件> <输出文件>

# JudgeAgent: 基于所有证据做出最终决策

adap-cois-judge --input <输入文件> --output <输出文件> --log <日志文件>
```

---

## 🚀 快速上手

1. **克隆项目**：
   ```bash
   git clone [https://github.com/girlrophy/AdaP-CoIS](https://github.com/girlrophy/AdaP-CoIS)
   ```
2. **准备数据集**：将基础指令 `alpaca_data_1000.json` 及 DPO 相关数据放置在 `AdaP-CoIS_data/` 目录下。
3. **安装依赖**：运行 `pip install -r requirements.txt` 或 `pip install -e .` 进行开发模式安装。
4. **训练 Planner**：先后执行 LoRA 与 DPO 训练脚本。
5. **运行评估**：使用命令行工具按顺序运行每个 Agent，或使用系统的自动调用机制：
   ```bash
   # 示例工作流
   adap-cois-planner --model-path <模型路径> --lora-path <LoRA路径> --test-file AdaP-CoIS_data/alpaca_data_1000.json
   adap-cois-basic --input AdaP-CoIS_data/PlannerAgent.json --output AdaP-CoIS_data/BasicEvalAgent.json
   adap-cois-eval AdaP-CoIS_data/BasicEvalAgent.json AdaP-CoIS_data/EvalAgents.json
   adap-cois-debater AdaP-CoIS_data/EvalAgents.json AdaP-CoIS_data/DebateAgents.json
   adap-cois-judge --input AdaP-CoIS_data/DebateAgents.json --output AdaP-CoIS_data/JudgeAgent.json --log AdaP-CoIS_data/judge.log
   ```

---

## 🔬 复现与扩展建议

- **全过程保存**：每个阶段的 I/O 均记录在 `AdaP-CoIS_data/`，保证可复现性。
- **自定义扩展**：新增指标或策略时，需同步扩展对应 Agent 的 Logic。
- **领域适配**：针对医疗、法律等专业领域，可定义专属 EvalAgents 及评分准则。

---

## 📬 联系方式

如有问题或建议，请通过以下方式联系：
- GitHub Issues: [https://github.com/girlrophy/AdaP-CoIS/issues](https://github.com/girlrophy/AdaP-CoIS/issues)
- 邮箱: girlrophy@163.com
