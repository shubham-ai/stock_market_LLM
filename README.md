# Stock Trading Multi-Agent System (`stock.py`)

This repository contains a notebook-exported Python workflow (`stock.py`) that runs a multi-agent trading analysis pipeline using LangGraph, LangChain tools, and OpenAI models.

The system collects market signals, runs internal debate between specialized agents, generates a final trading decision, and evaluates the result.

## What `stock.py` does

- Runs analyst agents for market, sentiment, news, and fundamentals.
- Runs a Bull vs Bear research debate.
- Converts the research outcome into a trader proposal.
- Runs a 3-perspective risk debate (Risky, Safe, Neutral).
- Produces a final Portfolio Manager decision.
- Extracts a structured signal (`BUY`, `SELL`, or `HOLD`).
- Evaluates output quality and checks factual consistency.

## High-level architecture

```mermaid
flowchart TD
    A[Market Analyst] --> B[Social Analyst]
    B --> C[News Analyst]
    C --> D[Fundamentals Analyst]
    D --> E[Bull Researcher]
    E --> F[Bear Researcher]
    F -->|loop until max rounds| E
    F --> G[Research Manager]
    G --> H[Trader]
    H --> I[Risky Analyst]
    I --> J[Safe Analyst]
    J --> K[Neutral Analyst]
    K -->|loop until max rounds| I
    K --> L[Risk Judge / Portfolio Manager]
    L --> M[Final Decision]
    M --> N[Signal Extraction]
    N --> O[Evaluation + Audit + Reflection]
```

## Main building blocks

- `AgentState`, `InvestDebateState`, `RiskDebateState`: shared workflow state.
- `Toolkit`: wrapper for live data tools (`yfinance`, Tavily-based news/sentiment, fundamentals).
- `FinancialSituationMemory`: ChromaDB + embeddings for retrieval of prior reflections.
- `create_analyst_node(...)`: ReAct-style analyst node factory with tool-calling.
- `create_researcher_node(...)`: Bull/Bear debate participant factory.
- `create_trader(...)`, `create_risk_debator(...)`, `create_risk_manager(...)`: downstream decision chain.
- `ConditionalLogic`: routing rules for debate and risk loops.
- `SignalProcessor`, `Reflector`, `Evaluation`, `Audit`: post-decision processing and quality checks.

## Configuration knobs

Defined in `config` inside `stock.py`:

- `QUICK_MODE`: reduces runtime and enabled analysts.
- `max_analyst_steps`: max ReAct/tool iterations per analyst.
- `max_debate_rounds`: Bull/Bear rounds.
- `max_risk_discuss_rounds`: risk debate rounds.
- `max_recur_limit`: LangGraph recursion safety limit.
- model selection via `deep_think_llm` and `quick_think_llm`.

## Running

1. Ensure `.env` contains required keys:
   - `OPENAI_API_KEY`
   - `TAVILY_API_KEY`
2. Install dependencies used by `stock.py` (LangChain/LangGraph, OpenAI, yfinance, stockstats, chromadb, rich, pandas, etc.).
3. Run:

```bash
python stock.py
```

## Notes

- `stock.py` is a notebook-export script with sequential "cells", so some objects are intentionally redefined later.
- The default ticker/date and run flags are defined in-script (`TICKER`, `TRADE_DATE`, `RUN_*`).
- For deeper design details, see `doc.md`.
