# 📊 IQEval: A Multi-Agent Adaptive Collaboration Framework for Fine-Tuning Instruction Selection

IQEval is a multi-agent instruction quality evaluation and selection framework designed for large language model (LLM) fine-tuning scenarios. Through a four-stage collaborative mechanism of **planning—evaluation—negotiation—decision**, the system achieves efficient, interpretable, and reproducible instruction data filtering.

![IQEval Overall Framework](整体框架.png)
---

## ✨ Core Features

- 🧠 **Multi-agent collaboration**: Clear division of labor among planning, evaluation, negotiation, and adjudication, simulating expert panel reviews.
- 🔍 **Multi-dimensional quality evaluation**: Integrates statistical indicators (Length/PPL/IFD), traditional model metrics, and LLM-based semantic evaluation.
- ⚖️ **Interpretable decision-making**: Full-process logging ensures that evaluation paths are traceable, reproducible, and auditable.
- 🔧 **Highly extensible**: Modular design supports easy addition of indicators, domains, negotiation strategies, and base models.

---

## 🏗️ Overall System Architecture

The IQEval processing pipeline is divided into four core stages, forming a closed-loop decision chain:

1. **🧭 Planning Stage (PlannerAgent)**: Parses instruction metadata and generates customized evaluation plans.
2. **📏 Evaluation Stage (BasicEval & EvalAgents)**: Executes statistical metric computation and LLM-based dimensional scoring in parallel.
3. **🗣️ Negotiation Stage (DebaterAgents)**: Integrates conflicting viewpoints from different agents through multi-strategy negotiation mechanisms.
4. **⚖️ Decision Stage (JudgeAgent)**: Synthesizes evidence from the entire process and outputs final quality scores and grade judgments.

> **Note**: All intermediate results are uniformly stored in the `IQEval_data/` directory to ensure evaluation transparency.

---

## 🔍 Functional Description of Each Stage

### 1️⃣ Planning Stage: PlannerAgent 🧭
**Objective**: Transform raw instructions into structured evaluation plans.
- **Instruction metadata parsing**: Identifies task category (generation/rewrite/code, etc.), domain, and complexity.
- **Indicator generation and constraints**: Selects 2–5 indicators from the indicator pool and performs weight normalization.
- **Agent and strategy assignment**: Specifies evaluation executors and negotiation strategies (voting/debate, etc.).

### 2️⃣ Evaluation Stage: BasicEvalAgent and EvalAgents 📏

#### 🔹 BasicEvalAgent (Statistical + Model-based Indicators)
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

🔹 EvalAgents (LLM-based Indicators)
eval_agents:
  indicators:
    - Accuracy
    - Clarity
    - Factual Consistency
    - Professionalism
  llm_model: qwen-max、qwen-plus、qwen-turbo

3️⃣ Negotiation Stage: DebaterAgents 🗣️

Resolves scoring disagreements among agents through multi-round negotiations.

debate_agents:
  strategy: multi_round
  debate_round: 2-4
  llm_model: qwen3-32B、qwen3-14B、qwen3-8B

4️⃣ Decision Stage: JudgeAgent ⚖️

Synthesizes the Planner’s weights, indicator results, and debate logs to produce the final verdict.

judge_agent:
  use_planner_plan: true
  use_indicators: true
  use_debate_logs: true
  output:
    save_path: IQEval_data/JudgeAgent.json

🧠 PlannerAgent Training Pipeline (SWIFT: LoRA + DPO)

IQEval adopts a two-stage training pipeline to improve planning effectiveness:

🔹 Stage 1: Supervised Fine-Tuning (LoRA)

Objective: Learn to generate format-compliant and constraint-satisfying evaluation plans.
Script: bash PlannerAgent/ms-swift-main/examples/train/tuners/lora/train.sh

🔹 Stage 2: Preference Alignment (DPO)

Objective: Optimize planning outputs to better align with human preferences and evaluation strategies.
Script: bash PlannerAgent/ms-swift-main/examples/train/rlhf/dpo/lora.sh

🧰 Environment and Dependencies

Recommended Python ≥ 3.9

📦 Install Dependencies
pip install -r requirements.txt

🔐 Environment Variable Configuration
export OPENAI_API_KEY="your_api_key_here"
export DASHSCOPE_API_KEY="your_dashscope_key_here"

🚀 Quick Start

Clone the repository:

git clone [https://github.com/girlrophy/IQEval](https://github.com/girlrophy/IQEval)

Prepare datasets: Place the base instruction dataset alpaca_data_1000.json and DPO-related data.

Train the Planner: Execute the LoRA and DPO training scripts sequentially.

Run evaluation: The system will automatically invoke each Agent to complete the full evaluation pipeline and output results to IQEval_data/.

🔬 Reproducibility and Extension Suggestions

Full-process preservation: All I/O from each stage are recorded in IQEval_data/ to ensure reproducibility.

Custom extensions: When adding new indicators or strategies, the corresponding Agent logic must be extended synchronously.

Domain adaptation: For professional domains such as healthcare and law, domain-specific EvalAgents and scoring criteria can be defined.

📬 Contact Information

If you have any questions or suggestions, please contact:

GitHub Issues: https://github.com/girlrophy/IQEval/issues

Email: girlrophy@163.com
