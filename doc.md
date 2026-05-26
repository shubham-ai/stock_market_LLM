# Detailed Documentation and Architecture for `stock.py`

## 1) Purpose

`stock.py` implements an end-to-end, multi-agent trading decision workflow:

1. Gather evidence from multiple analyst roles.
2. Stress-test that evidence through adversarial debate.
3. Turn research into a tradable plan.
4. Run risk-focused multi-perspective discussion.
5. Produce a final binding decision.
6. Evaluate and audit output quality.
7. Store reflections as long-term memory for future runs.

---

## 2) Core runtime stages

### Stage A: Environment and model setup

- Loads `.env` from project root.
- Initializes two LLMs:
  - `deep_thinking_llm`: higher quality reasoning (manager/judge tasks).
  - `quick_thinking_llm`: faster/cheaper for routine analyst and debate steps.
- Uses a central `config` dictionary for runtime behavior.

### Stage B: State schema definition

- `InvestDebateState`: tracks Bull/Bear debate transcript and counters.
- `RiskDebateState`: tracks Risky/Safe/Neutral debate sequence and counters.
- `AgentState` (extends `MessagesState`): main shared state object that carries:
  - ticker and trade date,
  - analyst reports,
  - investment and risk debate states,
  - intermediate and final decisions.

### Stage C: Data tool layer

`@tool` functions provide external market context:

- `get_yfinance_data(...)`: OHLCV price history.
- `get_technical_indicators(...)`: MACD, RSI, Bollinger bands, moving averages.
- `get_indian_stock_news(...)`: stock/company news.
- `get_social_media_sentiment(...)`: social sentiment retrieval.
- `get_fundamental_analysis(...)`: fundamental information.
- `get_macroeconomic_news(...)`: macro context.

`Toolkit` exposes these tools in a single object for agent nodes.

### Stage D: Memory layer

`FinancialSituationMemory`:

- Embeds situation text with `text-embedding-3-small`.
- Stores vectors + recommendations in ChromaDB collections.
- Retrieves similar prior recommendations for context-aware prompting.

Separate memory collections are used for different roles (`bull_memory`, `bear_memory`, `trader_memory`, etc.).

### Stage E: Analyst team execution

`create_analyst_node(...)` builds ReAct-style analyst nodes with tool binding.

Specialized analysts:

- Market Analyst
- Social Analyst
- News Analyst
- Fundamentals Analyst

`run_analyst(...)` executes tool loops up to `max_analyst_steps`, appending `ToolMessage` responses and stopping when a final report is generated.

### Stage F: Research debate (Bull vs Bear)

`create_researcher_node(...)` creates Bull/Bear debaters that:

- read analyst reports,
- pull relevant past memory,
- respond to opponent history,
- append structured arguments to debate state.

`create_research_manager(...)` synthesizes debate history into a directional investment plan (`Buy/Sell/Hold` + rationale).

### Stage G: Trader + Risk debate

- `create_trader(...)`: converts investment plan into a concise actionable proposal.
- `create_risk_debator(...)`: creates three risk perspectives:
  - `Risky Analyst`
  - `Safe Analyst`
  - `Neutral Analyst`
- `create_risk_manager(...)` (Risk Judge / Portfolio Manager): issues final binding decision.

### Stage H: Graph orchestration

`StateGraph(AgentState)` is assembled with:

- analyst nodes + dedicated tool nodes,
- researcher debate loop,
- trader and risk loop,
- final edge to `END`.

`ConditionalLogic` controls:

- analyst tool-loop continuation,
- Bull/Bear round termination,
- Risky/Safe/Neutral turn rotation and termination.

The graph is compiled into `trading_graph` and executed with stream mode.

### Stage I: Post-processing and evaluation

- `SignalProcessor.process_signal(...)`: extracts strict `BUY|SELL|HOLD`.
- `Reflector.reflect(...)`: stores outcome-based reflections into memory stores.
- `Evaluation` schema + evaluator chain: LLM-as-a-judge scoring.
- `evaluate_ground_truth(...)`: checks signal against 5-day realized market movement.
- `Audit` schema + auditor chain: verifies factual consistency between raw data and report.

---

## 3) End-to-end control flow

```mermaid
flowchart TD
    A[Config + LLM setup] --> B[State initialization]
    B --> C[Analyst Team]
    C --> C1[Market]
    C1 --> C2[Social]
    C2 --> C3[News]
    C3 --> C4[Fundamentals]
    C4 --> D[Research Debate]
    D --> D1[Bull]
    D1 --> D2[Bear]
    D2 -->|max rounds reached| E[Research Manager]
    D2 -->|continue| D1
    E --> F[Trader]
    F --> G[Risk Debate]
    G --> G1[Risky]
    G1 --> G2[Safe]
    G2 --> G3[Neutral]
    G3 -->|max rounds reached| H[Risk Judge]
    G3 -->|continue| G1
    H --> I[Final Natural-Language Decision]
    I --> J[SignalProcessor BUY/SELL/HOLD]
    J --> K[Ground Truth + LLM Evaluation + Audit]
    K --> L[Reflector updates memory]
```

---

## 4) Key design decisions in current code

- Two-model strategy separates expensive reasoning from frequent operations.
- Tool-enabled analysts are isolated by role but share a unified state.
- Debate loops are explicit and bounded by config counters.
- Message sanitization inside analyst node reduces malformed tool-call history errors.
- Memory is role-specific, enabling targeted recall rather than one global memory pool.

---

## 5) Operational guidance

### Required environment

- `.env` with:
  - `OPENAI_API_KEY`
  - `TAVILY_API_KEY`
- Python packages used in script: LangChain/LangGraph/OpenAI/yfinance/stockstats/chromadb/pandas/rich/pydantic.

### Typical run controls

- Change target symbol/date via `TICKER`, `TRADE_DATE`.
- Use `QUICK_MODE=True` for shorter runs.
- Toggle analysts using:
  - `RUN_MARKET`
  - `RUN_SOCIAL`
  - `RUN_NEWS`
  - `RUN_FUNDAMENTALS`

---

## 6) Known caveats in current `stock.py`

- Notebook-export structure means repeated definitions (for example, `create_research_manager` appears twice).
- Some cells are demonstration/test cells intermixed with production flow.
- Execution depends on external APIs and network quality.
- Full runs can be slow due to multi-agent + tool loops.

---

## 7) Suggested cleanup roadmap

1. Split into modules:
   - `tools.py`, `memory.py`, `agents.py`, `graph.py`, `evaluation.py`, `main.py`
2. Remove duplicate function definitions and demo-only cells.
3. Centralize prompts in one file for easier tuning.
4. Add unit tests for:
   - tool wrappers,
   - conditional routing logic,
   - signal extraction and ground-truth evaluator.
5. Add structured logging and optional trace IDs per run.

---

## 8) File references

- Main implementation: `stock.py`
- Project quickstart and overview: `README.md`
- This detailed architecture note: `doc.md`
