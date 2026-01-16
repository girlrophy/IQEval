## IQEval 多智能体微调指令选取框架（中文说明）

IQEval 面向大语言模型微调场景，提出了一个由多智能体协同完成指令选取与质量评估的框架。整体流程被拆分为四个核心阶段：**规划阶段、评估阶段、协商阶段与决策阶段**，各阶段由不同角色的智能体分工协作，并通过共享记忆库与链式推理机制，构建了一个高效且可解释的指令选取体系。

本说明主要阐述：
- **整体框架与四个阶段的角色分工**  
- **如何配置各类智能体**  
- **如何基于 SWIFT 对 PlannerAgent 进行 LoRA + DPO 训练**

![IQEval 整体框架](整体框架.png)

---

## 1. 整体框架概述

从原始指令输入到最终质量打分与是否被选入微调集，IQEval 依次经历四个阶段：

- **规划阶段（PlannerAgent）**：解析指令元信息并生成完整评估规划。  
- **评估阶段（BasicEvalAgent + EvalAgents）**：执行基于统计学/模型的指标与基于 LLMs 的指标评估。  
- **协商阶段（DebateAgents）**：在多种协商策略下，对多智能体评估结果进行深度协商与整合。  
- **决策阶段（JudgeAgent）**：综合规划、评估与协商记录，给出最终质量评分、等级判定及解释。

所有中间结果与日志均存放在 `IQEval_data/` 目录中，便于追踪与复现。

---

## 2. 核心模块与阶段说明（结合 `IQEval_data` 示例）

### 2.1 规划阶段：PlannerAgent

**目标：** 将原始指令转换为结构化的“评估规划”。

PlannerAgent 的主要功能包括：

- **指令元信息解析**  
  - 任务类别：生成、总结、改写、代码等；  
  - 所属领域：通用、医学、法律、电力等；  
  - 复杂度判定：由输入长度、逻辑层级、外部知识依赖、推理深度等综合得到。

- **评估指标集合生成与约束**  
  - 统计学/模型指标：Length、MTLD、avg_linelength、alphanumeric、stopwords、word_num、word_rep、char_rep、PPL、IFD、Naturalness、Coherence、Understandability、Groundness 等；  
  - 基于 LLMs 的指标：Accuracy、Clarity、Factual Consistency、Professionalism、Readability 等。  
  - 约束规则：  
    - 每个指令需生成 **2–5 个统计/模型指标**，权重归一化为 **1.0**；  
    - 每个指令需生成 **2–5 个 LLM 指标**，权重也归一化为 **1.0**。

- **智能体分配与协商策略确定**  
  - 为每个指标指定由 BasicEvalAgent 或某个 EvalAgent 执行；  
  - 根据指令元信息在四类协商策略（投票合并、置信度加权、多轮辩论、证据检索）中自适应选择。

最终，PlannerAgent 输出一份包含 **指令元信息 + 指标集合及权重 + 智能体分配 + 协商策略** 的完整规划。


### 2.2 评估阶段：BasicEvalAgent 与 EvalAgents

评估阶段分为两条主线：

- **BasicEvalAgent：统计学 + 基于模型的指标**  
  - 统计指标：  
    - Length、MTLD、avg_linelength、alphanumeric、stopwords、word_num、word_rep、char_rep 等；  
  - 模型指标：  
    - Perplexity（PPL）、Instruction Following Difficulty（IFD）、Naturalness、Coherence、Understandability、Groundness 等。

- **EvalAgents：基于 LLMs 的指标**  
  - 通过提示工程与领域知识，对 Accuracy、Clarity、Factual Consistency、Professionalism、Readability 等进行评估；  
  - 输出 **分数 + 文字理由**，为后续协商与裁决提供可解释证据。


### 2.3 协商阶段：DebateAgents

**目标：** 在多指标、多智能体意见基础上，通过协同/竞争/竞合的过程，得到更鲁棒的质量判断。

支持的协商策略包括（对应论文表 3.2）：

- **投票合并**  
  - 以多数表决整合各智能体独立立场；  
  - 优点：快速、稳定、计算成本低；  
  - 适用：文本分类、标签判断、低歧义复述、简单偏好选择。

- **置信度加权**  
  - 按智能体置信度对观点进行加权融合；  
  - 优点：可融合更细粒度的概率信息；  
  - 局限：依赖置信度校准，易受异常置信度影响；  
  - 适用：打分、排序、偏好强弱判断等需要概率信息的任务。

- **多轮辩论**  
  - 智能体在多轮中不断提出观点、反驳、修正；  
  - 优点：推理深度强、解释性最好；  
  - 局限：计算代价高，可能不收敛，需要轮次与停止条件设计；  
  - 适用：高主观性任务、复杂逻辑推理、多视角论证任务。

- **证据检索**  
  - 通过外部知识库或搜索工具检索证据以支持/修正观点；  
  - 优点：提供事实可验证性，适合专业领域与事实敏感场景；  
  - 局限：依赖检索质量与证据筛选机制；  
  - 适用：事实核验、政策法规问答、科学/学术知识任务。

PlannerAgent 的规划自适应机制会根据任务类别、领域与复杂度为每条指令选择合适的协商策略。
 


### 2.4 决策阶段：JudgeAgent

**目标：** 在充分利用规划、评估与协商信息的基础上，对每条指令进行最终裁决。

JudgeAgent 综合：
- 指令文本与元信息；  
- PlannerAgent 生成的评估规划；  
- BasicEvalAgent 与 EvalAgents 的指标分数及理由；  
- DebateAgents 的协商记录与证据引用。

输出包括：
- **综合质量评分**（连续分值）；  
- **等级判定**（如 A/B/C 等级或通过/拒绝）；  
- **简明的判定依据说明**。


---

## 3. 数据集准备

`IQEval_data/` 目录中包含了本研究涉及的大部分数据与中间结果，本节按照用途进行简要组织说明。

### 3.1 基础指令数据

- `alpaca_data_1000.json` – Alpaca 风格的基础指令–输入-输出数据；  


### 3.2 PlannerAgent 监督数据

用于 PlannerAgent 的监督微调（LoRA）：

- `PlannerAgent\lora-data.jsonl`  
  - 记录了在约 1k 条 Alpaca 指令上的规划输出（包含指令元信息、指标集合与权重、协商策略、智能体分配等）。  


### 3.3 DPO（Direct Preference Optimization）数据

用于 PlannerAgent 的人类偏好优化：

- `IQEval_data\dpo-test-data.json`、`IQEval_data\dpo-train-data.json` – 主要的 DPO 训练/测试集(结构化)；  
- `PlannerAgent\dpo-test-dataset.json`、`PlannerAgent\dpo-train-dataset.json` – 主要的 DPO 训练/测试集(规范化)；  

这些数据通常对同一条指令包含两个规划结果（如 `chosen` 与 `rejected`），并附带偏好标签，用于训练 PlannerAgent 更符合人类/策略偏好。


## 4. 智能体配置说明

IQEval 基于 AgentVerse 的多智能体抽象（角色、记忆、工具），并针对指令选取任务进行了专门定制。核心智能体包括：

- **PlannerAgent** – 规划智能体，负责元信息解析、指标与策略生成，是整个系统的大脑；  
- **BasicEvalAgent** – 基础评估智能体，负责统计与模型指标计算；  
- **EvalAgents** – 一组特定评估智能体，各自负责一部分基于 LLM 的指标（可按领域/任务类型划分）；  
- **DebateAgents** – 协商智能体，在不同策略下进行投票、加权、多轮辩论或证据检索；  
- **JudgeAgent** – 裁判智能体，综合前述信息给出最终判决。

下面用伪配置示例说明关键参数（实际可通过 YAML 或 Python 配置）。

### 4.1 PlannerAgent 配置

关键字段：
- `llm`：后端模型类型（OpenAI、本地、vLLM 等）、模型名称、温度、最大生成长度等；  
- `prompt_template`：规划提示模版，需包含：  
  - 指令元信息字段（任务类别、领域、复杂度）；  
  - 指标选择与权重归一规则；  
  - 智能体分配与协商策略的描述；  
- `memory`：历史规划记录存储位置（例如 JSONL 用于自我分析）。

示例（伪 YAML）：

```yaml
planner_agent:
  llm:
    llm_type: openai
    model: gpt-4.1
    temperature: 0.3
    max_tokens: 1024
  memory:
    type: jsonl
    path: IQEval_data/alpaca_data_1000.json
```

### 4.2 BasicEvalAgent 配置

BasicEvalAgent 主要负责调用 `BasicEvalAgent/` 与 `BasicEvalAgent/UniEval-main/` 中的指标实现。配置要点：

- 启用哪些指标（Length、MTLD、PPL、IFD 等）；  
- PPL/IFD/Naturalness 等所用小模型的 checkpoint；  
- 归一化与多指标加权方式。

示例：

```yaml
basic_eval_agent:
  metrics:
    - name: Length
    - name: MTLD
    - name: PPL
    - name: IFD
  ppl_model: gpt2
  batch_size: 8
```

### 4.3 EvalAgents 配置

每个 EvalAgent 负责一组基于 LLM 的指标，可按任务/领域拆分：

```yaml
eval_agents:
  - name: factuality_agent
    metrics: [Accuracy, FactualConsistency]
    domain: general
    llm:
      llm_type: openai
      model: gpt-4.1
      temperature: 0.2
  - name: professionalism_agent
    metrics: [Professionalism, Readability]
    domain: medical
    llm:
      llm_type: openai
      model: gpt-4.1
      temperature: 0.3
```


### 4.4 DebateAgents 配置

DebateAgents 在同一或相似的 LLM 背景下，通过不同协商协议进行交互。配置要点：

- `strategy`：`vote_merge` / `confidence_weighted` / `multi_round` / `evidence_retrieve`；  
- `debate_round`：多轮辩论时的轮次上限与终止条件；  


示例：

```yaml
debate_agents:
  strategy: multi_round
  debate_round: 3
  llm:
    llm_type: openai
    model: gpt-4.1
    temperature: 0.5
```


### 4.5 JudgeAgent 配置

JudgeAgent 决定是否以及如何使用各阶段信息：

```yaml
judge_agent:
  llm:
    llm_type: openai
    model: gpt-4.1
    temperature: 0.1
  use_planner_plan: true
  use_metrics: true
  use_debate_logs: true
  output:
    save_path: IQEval_data/JudgeAgent.json
```

---

## 5. PlannerAgent 的 SWIFT 训练流程（LoRA + DPO）

在 IQEval 中，PlannerAgent 基于 SWIFT 框架，采用“两阶段”训练：先监督微调，再通过 DPO 做偏好对齐。

### 5.1 阶段一：监督微调（LoRA）

- 训练脚本路径：  
  - `PlannerAgent/ms-swift-main/examples/train/tuners/lora/train.sh`

该阶段主要让 PlannerAgent 学会：
- 输出字段完整、格式规范的评估规划；  
- 正确生成满足约束的指标集合与权重；  
- 合理完成智能体分配与协商策略选择。

运行示例：

```bash
bash PlannerAgent/ms-swift-main/examples/train/tuners/lora/train.sh
```

训练数据可由 `PlannerAgent\lora-data.jsonl`   作为参考。

### 5.2 阶段二：人类偏好优化（DPO）

- DPO 训练脚本路径：  
  - `PlannerAgent/ms-swift-main/examples/train/rlhf/dpo/full.sh`  
  - `PlannerAgent/ms-swift-main/examples/train/rlhf/dpo/lora.sh`

- 数据来源：  
  - `IQEval_data/dpo-train-data.json`、`dpo-test-data.json`；  
  - 转换后的 JSONL：`PlannerAgent/dpo-train-dataset.json`、`PlannerAgent/dpo-test-dataset.jsonl`。

运行示例：

```bash
bash PlannerAgent/ms-swift-main/examples/train/rlhf/dpo/lora.sh
```


## 6. 环境与依赖

项目整体依赖已统一整理到根目录 `requirements.txt`，建议使用 Python 3.9+：

```bash
pip install -r requirements.txt
```

如需使用本地大模型或 FastChat，请参考：
- 根目录 `requirements_local.txt` 中的附加依赖；  
- `scripts/` 与 `ui/` 目录中的相关脚本（如 Web UI 或本地推理服务）。

常用环境变量：

```bash
export OPENAI_API_KEY="your_api_key_here"
export DASHSCOPE_API_KEY="your_dashscope_key_here"
```

---

## 7. 快速上手
1. **下载项目**

   ```bash
git clone https://github.com/girlrophy/IQEval
```

2. **安装依赖**

```bash
pip install -r requirements.txt
```

3. **准备数据集**
- 参考 `IQEval_data/` 中现有文件组织你的指令数据，例如：  
  - 基础指令：`alpaca_data_1000.json`；  
  - DPO 数据：`dpo-*-data.json`；  

4. **训练 PlannerAgent**

```bash
# 监督微调（LoRA）
bash PlannerAgent/ms-swift-main/examples/train/tuners/lora/train.sh

# DPO 偏好对齐
bash PlannerAgent/ms-swift-main/examples/train/rlhf/dpo/lora.sh
```

4. **运行多智能体全流程评估**
- 使用训练好的 PlannerAgent 对新指令生成评估规划；  
- 调用 BasicEvalAgent 与 EvalAgents 按规划执行指标评估；  
- 启动 DebateAgents 按策略协商；  
- 最后调用 JudgeAgent 输出质量评分与等级，并写入 `IQEval_data/JudgeAgent*.json`。

---

## 8. 复现与扩展建议

- 建议在每个阶段都将输入与输出写入 `IQEval_data/`，保证规划、评估、协商与裁决都可追踪与复现；  
- 增加新指标或新协商策略时，需同步扩展对应智能体配置与日志结构；  
- 支持新领域或新任务类型时，可以通过：  
  - 扩展 PlannerAgent 的提示词与指标选择规则；  
  - 定义新的领域特定 EvalAgents；  
  - 调整 JudgeAgent 对不同信息源的聚合权重。

在上述设计下，IQEval 提供了一个可扩展、可解释、可复现的多智能体微调指令选取框架，适合在不同任务与领域中进行对比实验与进一步研究。

