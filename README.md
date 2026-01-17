# 📊 IQEval: A Fine-Tuning Instruction Selection Framework Based on Multi-Agent Adaptive Collaboration 

IQEval is a multi-agent framework for evaluating and selecting instruction quality in the fine-tuning scenarios of large language models (LLMs). The system achieves efficient, interpretable, and reproducible screening of instruction data through a collaborative mechanism of four stages: planning, evaluation, negotiation, and decision-making. 

! [IQEval Overall Framework](整体框架.png) ---


## ✨ Core Features 

- 🧠 **Multi-agent Collaboration**: Clear division of labor in planning, evaluation, negotiation, and decision-making, simulating expert group reviews.
- 🔍 **Multi-dimensional Quality Assessment**: Integration of statistical indicators (Length/PPL/IFD), traditional model metrics, and LLM semantic evaluation.
- ⚖️ **Interpretable Decision-making**: Full process logging, with traceable, reproducible, and auditable evaluation paths.
- 🔧 **Highly Scalable**: Modular design, supporting easy addition of metrics, domains, negotiation strategies, and base models. 

---


## 🏗️ Overall System Architecture 

The processing flow of IQEval is divided into four core stages, forming a closed-loop decision-making chain: 

1. **🧭 Planning Stage (PlannerAgent)**: Parse the meta-information of the instructions and generate a customized assessment plan.
2. **📏 Evaluation Stage (BasicEval & EvalAgents)**: Parallelly execute statistical metric calculation and LLM dimension scoring.
3. **🗣️ Negotiation Stage (DebateAgents)**: Integrate conflicting viewpoints of different agents through a multi-strategy negotiation mechanism.
4. **⚖️ Decision Stage (JudgeAgent)**: Synthesize evidence from the entire process and output the final quality score and grade determination. 

> **Note**: All intermediate results should be uniformly stored in the `IQEval_data/` directory to ensure the transparency of the evaluation. 

---


## 🔍 Function Descriptions for Each Stage 

### 1️⃣ Planning Stage: PlannerAgent 🧭
**Objective**: Transform the original instruction into a structured assessment plan.
- **Instruction Meta-Information Parsing**: Identify the task category (generation/rewriting/code, etc.), domain, and complexity.
- **Metric Generation and Constraints**: Select 2–5 metrics from the metric pool and normalize their weights.
- **Agent and Strategy Allocation**: Designate the assessment executor and negotiation strategy (voting/debate, etc.). 

### 2️⃣ Evaluation Phase: BasicEvalAgent and EvalAgents 📏 

#### 🔹 BasicEvalAgent (Statistics + Model Metrics)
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


#### 🔹 EvalAgents (Metrics Based on LLMs) 
```yaml
eval_agents:
indicators:
- Accuracy
- Clarity
- Factual Consistency
- Professionalism
llm_model: qwen-max, qwen-plus, qwen-turbo
```


### 3️⃣ Negotiation Phase: DebateAgents 🗣️
Resolving rating discrepancies among agents through multiple rounds of negotiation.
```yaml
debate_agents:
strategy: multi_round
debate_round: 2-4
llm_model: qwen3-32B, qwen3-14B, qwen3-8B
 ```


### 4️⃣ Decision-making Stage: JudgeAgent ⚖️
Based on the weights from Planner, the results of the indicators, and the records of the debates, it provides the final conclusion.
 ```yaml
judge_agent:
use_planner_plan: true
use_indicators: true
use_debate_logs: true
output:
save_path: IQEval_data/JudgeAgent.json
```


---


## 🧠 Training Process of PlannerAgent (SWIFT: LoRA + DPO) 

IQEval employs a two-stage training process to enhance the effectiveness of planning: 

### 🔹 Phase One: Supervised Fine-Tuning (LoRA)
**Objective**: To learn to generate well-formatted and constraint-satisfying evaluation plans.
**Script**: `bash PlannerAgent/ms-swift-main/examples/train/tuners/lora/train.sh` 

### 🔹 Phase Two: Preference Alignment (DPO)
**Objective**: Optimize the planning results to better align with human preferences and evaluation strategies.
**Script**: `bash PlannerAgent/ms-swift-main/examples/train/rlhf/dpo/lora.sh` 

---


## 🧰 Environment and Dependencies
Python ≥ 3.9 is recommended. 

### 📦 Install Dependencies 
```bash
# Install dependencies
pip install -r requirements.txt

# Install in development mode (recommended)
pip install -e .
```


### 🔐 Environment Variable Configuration 
```bash
export OPENAI_API_KEY="your_api_key_here"
export DASHSCOPE_API_KEY="your_dashscope_key_here"
```

### 🛠️ Command Line Tools
After installing the project, you can use the following command line tools directly:

```bash
# PlannerAgent: Generate evaluation plans
iqeval-planner --model-path <model_path> --lora-path <lora_path> --test-file <test_file>

# BasicEvalAgent: Evaluate with basic indicators
iqeval-basic --input <input_file> --output <output_file>

# EvalAgents: Evaluate with LLM-based indicators
iqeval-eval <input_file> <output_file>

# DebateAgents: Resolve rating discrepancies through debate
iqeval-debater <input_file> <output_file>

# JudgeAgent: Make final decision based on all evidence
iqeval-judge --input <input_file> --output <output_file> --log <log_file>
```


---


## 🚀 Quick Start 

**Cloning Project**
```bash
git clone [https://github.com/girlrophy/IQEval](https://github.com/girlrophy/IQEval)
```
2. **Prepare the dataset**: Place the base instruction file `alpaca_data_1000.json` and DPO-related data in the `IQEval_data/` directory.
3. **Install dependencies**: Run `pip install -r requirements.txt` or `pip install -e .` for development mode.
4. **Train the Planner**: Sequentially execute the LoRA and DPO training scripts.
5. **Run the evaluation**: Use the command line tools to run each Agent in sequence, or use the system's automatic invocation mechanism:
   ```bash
   # Example workflow
   iqeval-planner --model-path <model_path> --lora-path <lora_path> --test-file IQEval_data/alpaca_data_1000.json
   iqeval-basic --input IQEval_data/PlannerAgent.json --output IQEval_data/BasicEvalAgent.json
   iqeval-eval IQEval_data/BasicEvalAgent.json IQEval_data/EvalAgents.json
   iqeval-debater IQEval_data/EvalAgents.json IQEval_data/DebateAgents.json
   iqeval-judge --input IQEval_data/DebateAgents.json --output IQEval_data/JudgeAgent.json --log IQEval_data/judge.log
   ``` 

---


## 🔬 Replication and Extension Suggestions 

- **Full Process Preservation**: The I/O of each stage is recorded in `IQEval_data/` to ensure reproducibility.
- **Customizable Expansion**: When adding new metrics or strategies, the corresponding Logic of the Agent needs to be expanded simultaneously.
- **Domain Adaptation**: For professional fields such as healthcare and law, dedicated EvalAgents and scoring criteria can be defined. 

---


## 📬 Contact Information 

If you have any questions or suggestions, please contact us through the following methods: - GitHub Issues: [https://github.com/girlrophy/IQEval/issues](https://github.com/girlrophy/IQEval/issues)
Email: girlrophy@163.com
