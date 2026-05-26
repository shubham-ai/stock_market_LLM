# stock.py
import os
import sys
import warnings
from pathlib import Path
from dotenv import load_dotenv
from rich.console import Console
from rich.markdown import Markdown
import yfinance as yf
from langchain_core.tools import tool
from stockstats import wrap as stockstats_wrap
from io import StringIO
import pandas as pd

console = Console()
# Always use repo folder (works when Jupyter cwd is wrong)
PROJECT_DIR = Path("/Users/shubham/Documents/share_market")
if not (PROJECT_DIR / ".env").exists():
    PROJECT_DIR = Path.cwd()
load_dotenv(PROJECT_DIR / ".env")
os.chdir(PROJECT_DIR)
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
import openai
import chromadb
from openai import OpenAI
from pprint import pprint
from typing import Annotated, Sequence, List
from typing_extensions import TypedDict
from langgraph.graph import MessagesState

warnings.filterwarnings("ignore", category=UserWarning, module="langsmith")
import logging
logging.getLogger("langsmith").setLevel(logging.CRITICAL)

print("Setup OK | OpenAI:", openai.__version__)
print("Project dir:", PROJECT_DIR)
for k in ("OPENAI_API_KEY", "TAVILY_API_KEY"):
    print(k, "OK" if os.getenv(k) else "MISSING — add to .env")




# LangSmith tracing is disabled to avoid callback/version compatibility issues
os.environ["LANGSMITH_TRACING"] = "false"
os.environ.pop("LANGSMITH_API_KEY", None)
os.environ.pop("LANGSMITH_PROJECT", None)
console = Console()


print("LangSmith tracing disabled.")
print("Environment variables set successfully.")



print("Kernel OK — if you see this, output is working.")
for _key in ("OPENAI_API_KEY", "TAVILY_API_KEY"):
    print(_key, "OK" if os.getenv(_key) else "MISSING — add to .env")
print("Working directory:", Path.cwd())



print("LangSmith tracing disabled.")
print("Environment variables set successfully.")


config = {
    "results_dir": "./results",
    "llm_provider": "openai",
    "deep_think_llm": "gpt-4o",
    "quick_think_llm": "gpt-4o-mini",
    "backend_url": "https://api.openai.com/v1",
    "max_debate_rounds": 2,
    "max_risk_discuss_rounds": 1,
    "max_recur_limit": 100,
    "online_tools": True,
    "data_cache_dir": "./data_cache",
    # Speed: True = faster runs (fewer LLM loops, run fewer analysts)
    "QUICK_MODE": True,
    "max_analyst_steps": 2,  # ReAct loops per analyst (5 = slow)
}
if config["QUICK_MODE"]:
    config["max_analyst_steps"] = min(config.get("max_analyst_steps", 2), 2)
    print("QUICK_MODE ON — analysts use 2 steps max; enable analysts via RUN_* flags below")
os.makedirs(config["data_cache_dir"], exist_ok=True)
print("Configuration:")
pprint(config)




from langchain_openai import ChatOpenAI

# Initialize the powerful LLM for high-stakes reasoning tasks.
deep_thinking_llm = ChatOpenAI(
    model=config["deep_think_llm"],
    base_url=config["backend_url"],
    temperature=0.1
)
# Initialize the faster, cost-effective LLM for routine data processing.
quick_thinking_llm = ChatOpenAI(
    model=config["quick_think_llm"],
    base_url=config["backend_url"],
    temperature=0.1
)


print('test')


# State for the researcher team's debate, acting as a dedicated scratchpad.
class InvestDebateState(TypedDict):
    bull_history: str      # Stores arguments made by the Bull agent.
    bear_history: str      # Stores arguments made by the Bear agent.
    history: str           # The full transcript of the debate.
    current_response: str  # The most recent argument made.
    judge_decision: str    # The manager's final decision.
    count: int             # A counter to track the number of debate rounds.

# State for the risk management team's debate.
class RiskDebateState(TypedDict):
    risky_history: str     # History of the aggressive risk-taker.
    safe_history: str      # History of the conservative agent.
    neutral_history: str   # History of the balanced agent.
    history: str           # Full transcript of the risk discussion.
    latest_speaker: str    # Tracks the last agent to speak.
    current_risky_response: str
    current_safe_response: str
    current_neutral_response: str
    judge_decision: str    # The portfolio manager's final decision.
    count: int 


class AgentState(MessagesState):
    company_of_interest: str          # The stock ticker we are analyzing.
    trade_date: str                   # The date for the analysis.
    sender: str                       # Tracks which agent last modified the state.
    # Each analyst will populate its own report field.
    market_report: str
    sentiment_report: str
    news_report: str
    fundamentals_report: str
    # Nested states for the debates.
    investment_debate_state: InvestDebateState
    investment_plan: str              # The plan from the Research Manager.
    trader_investment_plan: str       # The actionable plan from the Trader.
    risk_debate_state: RiskDebateState
    final_trade_decision: str   


@tool
def get_yfinance_data(
    symbol: Annotated[str, "ticker symbol of the company"],
    start_date: Annotated[str, "Start date in yyyy-mm-dd format"],
    end_date: Annotated[str, "End date in yyyy-mm-dd format"],
) -> str:
    """Fetch historical OHLCV data for one ticker and date range.

    Inputs:
        symbol: Exchange ticker symbol (for example, ``HDFCBANK.NS``).
        start_date: Inclusive start date in ``YYYY-MM-DD`` format.
        end_date: Exclusive end date in ``YYYY-MM-DD`` format.

    Returns:
        CSV text of Yahoo Finance history rows, or a human-readable error/status string.

    How it works:
        Normalizes the symbol, requests price history from ``yfinance``, checks empty
        results, and serializes the DataFrame to CSV for downstream agents/tools.
    """
    try:
        ticker = yf.Ticker(symbol.upper())
        data = ticker.history(start=start_date, end=end_date)
        if data.empty:
            return f"No data found for symbol '{symbol}' between {start_date} and {end_date}"
        return data.to_csv()
    except Exception as e:
        return f"Error fetching Yahoo Finance data: {e}"


@tool
def get_technical_indicators(
    symbol: Annotated[str, "ticker symbol of the company"],
    start_date: Annotated[str, "Start date in yyyy-mm-dd format"],
    end_date: Annotated[str, "End date in yyyy-mm-dd format"],
) -> str:
    """Compute common technical indicators for a ticker across a date window.

    Inputs:
        symbol: Exchange ticker symbol supported by Yahoo Finance.
        start_date: Inclusive start date in ``YYYY-MM-DD`` format.
        end_date: Exclusive end date in ``YYYY-MM-DD`` format.

    Returns:
        CSV text containing the latest rows of selected indicators, or an error string.

    How it works:
        Downloads candles with ``yfinance``, wraps data with ``stockstats``, selects MACD,
        RSI, Bollinger bands, and moving averages, then returns the trailing rows as CSV.
    """
    try:
        df = yf.download(symbol, start=start_date, end=end_date, progress=False)
        if df.empty:
            return "No data to calculate indicators."
        stock_df = stockstats_wrap(df)
        indicators = stock_df[['macd', 'rsi_14', 'boll', 'boll_ub', 'boll_lb', 'close_50_sma', 'close_200_sma']]
        return indicators.tail().to_csv()
    except Exception as e:
        return f"Error calculating stockstats indicators: {e}"

result = get_technical_indicators.invoke({
    "symbol": "HDFCBANK.NS",
    "start_date": "2022-03-10",
    "end_date": "2022-03-15",
})

indicators_df = pd.read_csv(StringIO(result))
date_col = indicators_df.columns[0]
indicators_df = indicators_df[~indicators_df[date_col].isin(["Ticker", "Date"])].copy()
indicators_df = indicators_df.rename(columns={date_col: "Date"}).set_index("Date")
indicators_df = indicators_df.apply(pd.to_numeric, errors="coerce")

indicators_df.head()




@tool
def get_indian_stock_news(ticker: str, start_date: str, end_date: str) -> str:
    """Collect recent company news for an Indian equity ticker from Yahoo metadata.

    Inputs:
        ticker: Stock symbol such as ``RELIANCE.NS``.
        start_date: Lower date bound in ``YYYY-MM-DD`` format.
        end_date: Upper date bound in ``YYYY-MM-DD`` format.

    Returns:
        A formatted text digest of up to five matching items, or a status/error message.

    How it works:
        Pulls ``Ticker.news`` entries, normalizes title/summary/publisher fields, parses
        publish timestamps, filters by the requested range, and formats top matches.
    """
    try:
        import datetime as dt
        stock = yf.Ticker(ticker.upper().strip())
        news_list = stock.news or []
        start_dt = dt.datetime.strptime(start_date, "%Y-%m-%d").date()
        end_dt = dt.datetime.strptime(end_date, "%Y-%m-%d").date()

        news_items = []
        for news in news_list:
            content = news.get("content", {}) if isinstance(news, dict) else {}
            headline = news.get("title") or content.get("title") or "Untitled"
            provider = content.get("provider") if isinstance(content, dict) else None
            publisher = news.get("publisher") or (provider.get("displayName") if isinstance(provider, dict) else provider) or "Unknown publisher"
            summary = news.get("summary") or content.get("summary") or content.get("description") or "No summary available."
            published_at = news.get("providerPublishTime") or content.get("pubDate") or content.get("displayTime")
            published_date = None

            if isinstance(published_at, (int, float)):
                published_date = dt.datetime.fromtimestamp(published_at, tz=dt.timezone.utc).date()
            elif isinstance(published_at, str):
                try:
                    published_date = dt.datetime.fromisoformat(published_at.replace("Z", "+00:00")).date()
                except ValueError:
                    published_date = None

            if published_date and not (start_dt <= published_date <= end_dt):
                continue

            news_items.append(f"Headline: {headline}\nSummary: {summary}\nPublisher: {publisher}")
            if len(news_items) == 5:
                break

        if news_items:
            return "\n\n".join(news_items)
        return f"No yfinance news found for {ticker} from {start_date} to {end_date}. yfinance news is usually recent and may not include older historical dates."
    except Exception as e:
        return f"Error fetching yfinance news: {e}"

# Backward-compatible alias for older notebook cells/toolkit references.
get_finnhub_news = get_indian_stock_news




result = get_indian_stock_news.invoke({
    "ticker": "RELIANCE.NS",
    "start_date": "2026-04-01",
    "end_date": "2026-04-24",
})

print(result)


# In[158]:


from langchain_tavily import TavilySearch


# Initialize the Tavily search tool once. We can reuse this instance for multiple specialized tools.
tavily_tool = TavilySearch(max_results=3)





@tool
def get_social_media_sentiment(ticker: str, trade_date: str) -> str:
    """Search social platforms for ticker sentiment around a trading date.

    Inputs:
        ticker: Company ticker (with or without Indian exchange suffixes).
        trade_date: Reference date in ``YYYY-MM-DD`` format.

    Returns:
        JSON string with query metadata and ranked social-discussion search results.

    How it works:
        Builds a Tavily query constrained to social/market discussion domains, tags each
        result by platform, keeps relevant hits, ranks by score, and serializes payload.
    """
    import json
    from urllib.parse import urlparse
    from langchain_tavily import TavilySearch

    base_ticker = ticker.replace(".NS", "").replace(".BO", "")
    social_domains = [
        "reddit.com",
        "x.com",
        "twitter.com",
        "stocktwits.com",
        "youtube.com",
        "tradingview.com",
        "investing.com",
        "moneycontrol.com",
        "economictimes.indiatimes.com",
    ]
    site_filter = " OR ".join([f"site:{domain}" for domain in social_domains])
    query = (
        f"{base_ticker} {ticker} social media sentiment discussion opinions traders "
        f"India NSE BSE around {trade_date} ({site_filter})"
    )

    social_tool = TavilySearch(max_results=12)
    raw_result = social_tool.invoke({"query": query})
    result_dict = raw_result if isinstance(raw_result, dict) else {"results": raw_result}
    results = result_dict.get("results", [])

    def platform_tag(url: str) -> str:
        """Map a result URL to a known social/news platform identifier.

        Inputs:
            url: Absolute URL string from Tavily search output.

        Returns:
            Matched domain label from ``social_domains`` or ``"other"``.

        How it works:
            Parses hostname, strips ``www.`` prefix, then checks whether any configured
            platform domain is contained in the host.
        """
        host = (urlparse(url).netloc or "").lower()
        if host.startswith("www."):
            host = host[4:]
        for domain in social_domains:
            if domain in host:
                return domain
        return "other"

    filtered = []
    for item in results:
        if not isinstance(item, dict):
            continue
        url = item.get("url", "")
        platform = platform_tag(url)
        if platform == "other":
            continue
        filtered.append({**item, "platform": platform})

    filtered.sort(key=lambda row: row.get("score", 0), reverse=True)
    top_results = filtered[:8] if filtered else results[:8]
    payload = {
        "query": query,
        "ticker": ticker,
        "trade_date": trade_date,
        "results": top_results,
        "total_candidates": len(results),
        "social_matches": len(filtered),
    }
    return json.dumps(payload, ensure_ascii=False)

@tool
def get_fundamental_analysis(ticker: str, trade_date: str) -> str:
    """Fetch web snippets about recent fundamental analysis for a company.

    Inputs:
        ticker: Stock ticker to investigate.
        trade_date: Anchor date used to bias recency in search results.

    Returns:
        JSON string containing Tavily search output.

    How it works:
        Builds a fundamentals-focused search query and forwards it to the shared Tavily
        tool instance, then serializes results to JSON for agent consumption.
    """
    import json
    query = f"fundamental analysis and key financial metrics for {ticker} stock published around {trade_date}"
    return json.dumps(tavily_tool.invoke({"query": query}), ensure_ascii=False)
@tool
def get_macroeconomic_news(trade_date: str) -> str:
    """Retrieve macroeconomic headlines and commentary relevant to market context.

    Inputs:
        trade_date: Date context in ``YYYY-MM-DD`` format.

    Returns:
        JSON string of Tavily search results for macro themes.

    How it works:
        Constructs a macro/market trend query around the specified date and executes it
        with Tavily, returning the serialized result payload.
    """
    import json
    query = f"macroeconomic news and market trends affecting the stock market on {trade_date}"
    return json.dumps(tavily_tool.invoke({"query": query}), ensure_ascii=False)





# Demo: social/discussion-focused results
res = get_social_media_sentiment.invoke({
    "ticker": "HDFCBANK.NS",
    "trade_date": "2026-04-24",
})
import json
res = json.loads(res) if isinstance(res, str) else res

print("query:", res.get("query"))
for i, item in enumerate(res.get("results", []), 1):
    print(f"\n#{i}: {item.get('title')}\n{item.get('url')}")




class Toolkit:
    def __init__(self, config):
        """Expose all data tools through one container object.

        Inputs:
            config: Runtime configuration dictionary for the broader workflow.

        Returns:
            None. Initializes instance attributes that point to callable tool functions.

        How it works:
            Stores config and assigns each tool function to a named attribute so agent
            setup code can reference tools through a consistent toolkit interface.
        """
        self.config = config
        self.get_yfinance_data = get_yfinance_data
        self.get_technical_indicators = get_technical_indicators
        self.get_indian_stock_news = get_indian_stock_news
        self.get_finnhub_news = get_indian_stock_news
        self.get_social_media_sentiment = get_social_media_sentiment
        self.get_fundamental_analysis = get_fundamental_analysis
        self.get_macroeconomic_news = get_macroeconomic_news

# Instantiate the Toolkit, making all tools available through this single object.
toolkit = Toolkit(config)
print(f"Toolkit class defined and instantiated with live data tools.")




import chromadb
from openai import OpenAI  

# The FinancialSituationMemory class provides long-term memory 
# for storing and retrieving financial situations + recommendations.
class FinancialSituationMemory:
    def __init__(self, name, config):
        """Initialize persistent vector memory for situation-to-advice retrieval.

        Inputs:
            name: Collection name used to namespace stored memories.
            config: Runtime settings containing at least ``backend_url``.

        Returns:
            None. Creates OpenAI and Chroma clients and a reusable collection.

        How it works:
            Selects an embedding model, creates API/database clients, and gets or creates
            a Chroma collection to store encoded situations plus recommendations.
        """
        # Use OpenAI's small embedding model for vectorizing text
        self.embedding_model = "text-embedding-3-small"
        
        # Initialize OpenAI client (pointing to your configured backend)
        self.client = OpenAI(base_url=config["backend_url"])
        
        # Create a ChromaDB client (with reset allowed for testing)
        self.chroma_client = chromadb.Client(chromadb.config.Settings(allow_reset=True))

        # Re-runnable notebook safety: reuse collection if it already exists.
        self.situation_collection = self.chroma_client.get_or_create_collection(name=name)

    def get_embedding(self, text):
        """Convert free text into an embedding vector.

        Inputs:
            text: Situation string to embed.

        Returns:
            List[float] embedding generated by the configured embedding model.

        How it works:
            Sends text to OpenAI embeddings endpoint and extracts the first vector from
            the response object.
        """
        # Generate an embedding (vector) for the given text
        response = self.client.embeddings.create(model=self.embedding_model, input=text)
        return response.data[0].embedding

    def add_situations(self, situations_and_advice):
        """Store multiple situation/recommendation pairs in vector memory.

        Inputs:
            situations_and_advice: Iterable of ``(situation, recommendation)`` tuples.

        Returns:
            None. Writes embeddings and metadata into the Chroma collection.

        How it works:
            Builds stable IDs, separates text and advice, embeds each situation, then
            inserts documents, vectors, and recommendation metadata into Chroma.
        """
        # Add new situations and recommendations to memory
        if not situations_and_advice:
            return
        
        # Offset ensures unique IDs (in case new data is added later)
        offset = self.situation_collection.count()
        ids = [str(offset + i) for i, _ in enumerate(situations_and_advice)]
        
        # Separate situations and their corresponding advice
        situations = [s for s, r in situations_and_advice]
        recommendations = [r for s, r in situations_and_advice]
        
        # Generate embeddings for all situations
        embeddings = [self.get_embedding(s) for s in situations]
        
        # Store everything in Chroma (vector DB)
        self.situation_collection.add(
            documents=situations,
            metadatas=[{"recommendation": rec} for rec in recommendations],
            embeddings=embeddings,
            ids=ids,
        )

    def get_memories(self, current_situation, n_matches=1):
        """Retrieve nearest historical recommendations for a new situation.

        Inputs:
            current_situation: Current analysis context to match against memory.
            n_matches: Maximum number of nearest recommendations to return.

        Returns:
            List of dictionaries containing ``recommendation`` text.

        How it works:
            Embeds the query text, performs vector similarity search in Chroma, and
            transforms matched metadata into a compact recommendation list.
        """
        # Retrieve the most similar past situations for a given query
        if self.situation_collection.count() == 0:
            return []
        
        # Embed the new/current situation
        query_embedding = self.get_embedding(current_situation)
        
        # Query the collection for similar embeddings
        results = self.situation_collection.query(
            query_embeddings=[query_embedding],
            n_results=min(n_matches, self.situation_collection.count()),
            include=["metadatas"],  # Only return recommendations
        )
        
        # Return extracted recommendations from the matches
        return [{'recommendation': meta['recommendation']} for meta in results['metadatas'][0]]




bull_memory = FinancialSituationMemory("bull_memory", config)
bear_memory = FinancialSituationMemory("bear_memory", config)
trader_memory = FinancialSituationMemory("trader_memory", config)
invest_judge_memory = FinancialSituationMemory("invest_judge_memory", config)
risk_manager_memory = FinancialSituationMemory("risk_manager_memory", config)




from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# This function is a factory that creates a LangGraph node for a specific type of analyst.
def create_analyst_node(llm, toolkit, system_message, tools, output_field):
    """
    Creates a node for an analyst agent.
    Args:
        llm: The language model instance to be used by the agent.
        toolkit: The collection of tools available to the agent.
        system_message: The specific instructions defining the agent's role and goals.
        tools: A list of specific tools from the toolkit that this agent is allowed to use.
        output_field: The key in the AgentState where this agent's final report will be stored.
    """
    # Define the prompt template for the analyst agent.
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a helpful AI assistant, collaborating with other assistants."
         " Use the provided tools to progress towards answering the question."
         " If you are unable to fully answer, that's OK; another assistant with different tools"
         " will help where you left off. Execute what you can to make progress."
         " You have access to the following tools: {tool_names}.\n{system_message}"
         " For your reference, the current date is {current_date}. The company we want to look at is {ticker}"),
        # MessagesPlaceholder allows us to pass in the conversation history.
        MessagesPlaceholder(variable_name="messages"),
    ])
    # Partially fill the prompt with the specific system message and tool names for this analyst.
    prompt = prompt.partial(system_message=system_message)
    prompt = prompt.partial(tool_names=", ".join([tool.name for tool in tools]))
    # Bind the specified tools to the LLM. This tells the LLM which functions it can call.
    chain = prompt | llm.bind_tools(tools)
    # This is the actual function that will be executed as a node in the graph.
    def analyst_node(state):
        """Execute one analyst step with safe message/tool-call handling.

        Inputs:
            state: Current LangGraph state containing messages and stock metadata.

        Returns:
            Delta dict with new message(s) and optional report text in ``output_field``.

        How it works:
            Rebuilds a safe message history (keeping only complete AI/tool call blocks),
            invokes the tool-enabled chain, and writes final report text when no further
            tool calls are requested by the model.
        """
        # Sanitize message history so tool messages are only kept when paired
        # with a preceding AI tool call. This prevents OpenAI 400 errors
        # when multiple analyst branches share one global messages list.
        safe_messages = []
        pending_ai = None
        pending_expected_ids = set()
        pending_tool_messages = []

        for msg in state["messages"]:
            msg_type = type(msg).__name__

            if msg_type == "AIMessage":
                # Flush previous pending AI block only when all tool responses exist.
                if pending_ai is not None:
                    if not pending_expected_ids:
                        safe_messages.append(pending_ai)
                        safe_messages.extend(pending_tool_messages)
                pending_ai = None
                pending_expected_ids = set()
                pending_tool_messages = []

                tool_calls = getattr(msg, "tool_calls", None) or []
                tool_ids = {tc.get("id") for tc in tool_calls if tc.get("id")}
                if tool_ids:
                    pending_ai = msg
                    pending_expected_ids = set(tool_ids)
                else:
                    safe_messages.append(msg)

            elif msg_type == "ToolMessage":
                tool_call_id = getattr(msg, "tool_call_id", None)
                if pending_ai is not None and tool_call_id in pending_expected_ids:
                    pending_tool_messages.append(msg)
                    pending_expected_ids.discard(tool_call_id)

            else:
                # Boundary message (human/system/etc.) closes a pending block.
                if pending_ai is not None:
                    if not pending_expected_ids:
                        safe_messages.append(pending_ai)
                        safe_messages.extend(pending_tool_messages)
                    pending_ai = None
                    pending_expected_ids = set()
                    pending_tool_messages = []
                safe_messages.append(msg)

        # Flush trailing pending block if complete.
        if pending_ai is not None and not pending_expected_ids:
            safe_messages.append(pending_ai)
            safe_messages.extend(pending_tool_messages)

        # Fill in the final pieces of the prompt with data from the current state.
        prompt_with_data = prompt.partial(current_date=state["trade_date"], ticker=state["company_of_interest"])
        # Invoke the chain with the current messages from the state.
        result = chain.invoke({"messages": safe_messages, "current_date": state["trade_date"], "ticker": state["company_of_interest"]})
        report = ""
        # If the LLM didn't call a tool, it means it has generated the final report.
        if not getattr(result, "tool_calls", None):
            report = result.content
        # Return only state updates (delta), not the full state.
        # This avoids concurrent write conflicts in LangGraph streaming.
        return {"messages": [result], output_field: report}
    return analyst_node




market_analyst_system_message = "You are a trading assistant specialized in analyzing financial markets. Your role is to select the most relevant technical indicators to analyze a stock's price action, momentum, and volatility. You must use your tools to get historical data and then generate a report with your findings, including a summary table."
market_analyst_node = create_analyst_node(
    quick_thinking_llm, 
    toolkit, 
    market_analyst_system_message, 
    [get_yfinance_data, get_technical_indicators],  # Use the functions, not toolkit-bound methods
    "market_report"
)




# Social Media Analyst: Gauges public sentiment (Tavily via get_social_media_sentiment).
social_analyst_system_message = "You are a social media analyst. Your job is to analyze social media posts and public sentiment for a specific company over the past week. Use your tools to find relevant discussions and write a comprehensive report detailing your analysis, insights, and implications for traders, including a summary table."
social_analyst_node = create_analyst_node(
    quick_thinking_llm,
    toolkit,
    social_analyst_system_message,
    [get_social_media_sentiment],
    "sentiment_report",
)




# News Analyst: Covers company-specific and macroeconomic news.
news_analyst_system_message = "You are a news researcher analyzing recent news and trends over the past week. Write a comprehensive report on the current state of the world relevant for trading and macroeconomics. Use your tools to be comprehensive and provide detailed analysis, including a summary table."
news_analyst_node = create_analyst_node(
    quick_thinking_llm, 
    toolkit, 
    news_analyst_system_message, 
    [get_indian_stock_news, get_macroeconomic_news],
    "news_report"
)




# Fundamentals Analyst: Dives into the company's financial health.
fundamentals_analyst_system_message = "You are a researcher analyzing fundamental information about a company. Write a comprehensive report on the company's financials, insider sentiment, and transactions to gain a full view of its fundamental health, including a summary table."
fundamentals_analyst_node = create_analyst_node(
    quick_thinking_llm, 
    toolkit, 
    fundamentals_analyst_system_message, 
    [toolkit.get_fundamental_analysis], 
    "fundamentals_report"
)




from langgraph.prebuilt import tools_condition
from langchain_core.messages import HumanMessage, ToolMessage
import time

def show_report(title: str, text: str) -> None:
    """Print a formatted section header and report body to stdout.

    Inputs:
        title: Display title for the report section.
        text: Report content; empty/None is replaced with fallback text.

    Returns:
        None. Produces console output only.

    How it works:
        Normalizes empty content, prints separators with the title, then prints body.
    """
    body = text or "No report generated."
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}\n")
    print(body)

def run_analyst(analyst_node, initial_state, label="analyst"):
    """Run an analyst node in a ReAct-style loop with tool execution.

    Inputs:
        analyst_node: Callable that returns LangGraph-style state deltas.
        initial_state: Starting state dictionary for the analyst pass.
        label: Human-readable label used in timing/log output.

    Returns:
        Updated state after report completion or max-step cutoff.

    How it works:
        Iteratively calls the analyst, checks whether tool calls are requested, executes
        mapped tools, appends ToolMessages, and stops when final report text is produced.
    """
    state = initial_state
    max_steps = config.get("max_analyst_steps", 5)
    all_tools_in_toolkit = [
        get_yfinance_data,
        get_technical_indicators,
        get_indian_stock_news,
        get_social_media_sentiment,
        get_fundamental_analysis,
        get_macroeconomic_news,
    ]
    tool_dict = {tool.name: tool for tool in all_tools_in_toolkit}
    t0 = time.perf_counter()
    print(f"  [{label}] starting (max {max_steps} LLM steps)...")
    for step in range(1, max_steps + 1):
        t_step = time.perf_counter()
        result = analyst_node(state)
        merged_state = {**state, **result}
        if tools_condition(merged_state) == "tools":
            last_message = merged_state["messages"][-1]
            tool_messages = []
            if getattr(last_message, "tool_calls", None):
                names = [tc["name"] for tc in last_message.tool_calls]
                print(f"  [{label}] step {step}: tools {names} ({time.perf_counter()-t_step:.1f}s)")
                for tool_call in last_message.tool_calls:
                    tool_name = tool_call["name"]
                    tool_args = tool_call["args"]
                    tool_id = tool_call["id"]
                    if tool_name in tool_dict:
                        try:
                            tool_result = tool_dict[tool_name].invoke(tool_args)
                            tool_messages.append(ToolMessage(content=str(tool_result), tool_call_id=tool_id))
                        except Exception as e:
                            tool_messages.append(ToolMessage(content=f"Error: {str(e)}", tool_call_id=tool_id))
                    else:
                        tool_messages.append(ToolMessage(content=f"Tool {tool_name} not found", tool_call_id=tool_id))
            state = {**merged_state, "messages": merged_state["messages"] + tool_messages}
        else:
            print(f"  [{label}] done in {time.perf_counter()-t0:.1f}s (report ready)")
            state = merged_state
            break
    else:
        print(f"  [{label}] stopped after {max_steps} steps ({time.perf_counter()-t0:.1f}s)")
    return state




from langchain_core.messages import HumanMessage, ToolMessage
from datetime import date, timedelta

TICKER = "HDFCBANK.NS"
TRADE_DATE = (date.today() - timedelta(days=2)).strftime('%Y-%m-%d')

# Toggle which analysts to run (QUICK_MODE: run only one at a time)
RUN_MARKET = True
RUN_SOCIAL = not config.get("QUICK_MODE", False)
RUN_NEWS = not config.get("QUICK_MODE", False)
RUN_FUNDAMENTALS = not config.get("QUICK_MODE", False)

initial_state = AgentState(
    messages=[HumanMessage(content=f"Analyze {TICKER} for trading on {TRADE_DATE}")],
    company_of_interest=TICKER,
    trade_date=TRADE_DATE,
    investment_debate_state=InvestDebateState({'history': '', 'current_response': '', 'count': 0, 'bull_history': '', 'bear_history': '', 'judge_decision': ''}),
    risk_debate_state=RiskDebateState({'history': '', 'latest_speaker': '', 'current_risky_response': '', 'current_safe_response': '', 'current_neutral_response': '', 'count': 0, 'risky_history': '', 'safe_history': '', 'neutral_history': '', 'judge_decision': ''})
)
print(f"Ticker={TICKER} date={TRADE_DATE} | RUN: market={RUN_MARKET} social={RUN_SOCIAL} news={RUN_NEWS} fund={RUN_FUNDAMENTALS}")





import time
if RUN_MARKET:
    print("Running Market Analyst...")
    t0 = time.perf_counter()
    market_analyst_result = run_analyst(market_analyst_node, initial_state, label="market")
    initial_state["market_report"] = market_analyst_result.get("market_report") or "Failed."
    show_report("Market Analyst Report", initial_state["market_report"])
    print(f"Total market cell: {time.perf_counter()-t0:.1f}s")
else:
    print("Skipped market analyst (RUN_MARKET=False)")



from copy import deepcopy
if RUN_SOCIAL:
    print("Running Social Media Analyst...")
    social_state = deepcopy(initial_state)
    social_state["messages"] = [HumanMessage(content=f"Analyze social sentiment for {social_state['company_of_interest']} around {social_state['trade_date']}")]
    social_analyst_result = run_analyst(social_analyst_node, social_state, label="social")
    initial_state["sentiment_report"] = social_analyst_result.get("sentiment_report") or "Failed."
    show_report("Social Media Analyst Report", initial_state["sentiment_report"])
else:
    print("Skipped social analyst (RUN_SOCIAL=False)")




if RUN_NEWS:
    print("Running News Analyst...")
    news_analyst_result = run_analyst(news_analyst_node, initial_state, label="news")
    initial_state["news_report"] = news_analyst_result.get("news_report") or "Failed."
    show_report("News Analyst Report", initial_state["news_report"])
else:
    print("Skipped news analyst (RUN_NEWS=False)")




if RUN_FUNDAMENTALS:
    print("Running Fundamentals Analyst...")
    fundamentals_analyst_result = run_analyst(fundamentals_analyst_node, initial_state, label="fundamentals")
    initial_state["fundamentals_report"] = fundamentals_analyst_result.get("fundamentals_report") or "Failed."
    show_report("Fundamentals Analyst Report", initial_state["fundamentals_report"])
else:
    print("Skipped fundamentals analyst (RUN_FUNDAMENTALS=False)")




# The function `create_researcher_node` is a factory that builds a custom node for a conversational AI agent (such as a bull or bear analyst in a debate about a stock). 
# It takes a language model (`llm`), a memory system, a prompt describing the role, and the agent's name.
# The returned `researcher_node` builds context for the agent by:
#   - Combining the latest analytic reports and the debate history ("situation_summary"),
#   - Pulling relevant past debate memories from memory,
#   - Constructing a new prompt for the agent using the role prompt, context, latest history, opponent's last argument, and past findings.
# The agent (LLM) then generates a new conversational argument based on this data.
# The function updates the ongoing debate state (overall, bull or bear as appropriate), increments the count, and returns an updated state.

def create_researcher_node(llm, memory, role_prompt, agent_name):
    """
    Factory to construct a debate participant node (Bull or Bear Analyst).
    - llm: a language model with .invoke(prompt) API.
    - memory: source of relevant past recommendations based on context.
    - role_prompt: role description (e.g., Bull or Bear stance).
    - agent_name: 'Bull Analyst' or 'Bear Analyst'.

    Returns a function (researcher_node) that, given debate state, generates the next agent argument and updates the debate state accordingly.
    """
    def researcher_node(state):
        """Generate one debate turn for a bull/bear research participant.

        Inputs:
            state: Global state containing analyst reports and debate transcript.

        Returns:
            Dict with updated ``investment_debate_state``.

        How it works:
            Builds situation context from analyst outputs, retrieves similar memories,
            prompts the role-specific LLM, and appends the generated argument/history.
        """
        # Collect the most recent analysis for debate context
        situation_summary = (
            f"\nMarket Report: {state.get('market_report', 'Not available')}\n"
            f"Sentiment Report: {state.get('sentiment_report', 'Not available')}\n"
            f"News Report: {state.get('news_report', 'Not available')}\n"
            f"Fundamentals Report: {state.get('fundamentals_report', 'Not available')}\n"
        )

        # Retrieve past memories (arguments/recommendations) relevant to the current situation
        past_memories = memory.get_memories(situation_summary)
        past_memory_str = "\n".join([mem['recommendation'] for mem in past_memories])

        # Prepare prompt for the LLM with current debate history and opponent's last argument
        prompt = (
            f"{role_prompt}\n"
            f"Here is the current state of the analysis:\n{situation_summary}\n"
            f"Conversation history: {state['investment_debate_state']['history']}\n"
            f"Your opponent's last argument: {state['investment_debate_state']['current_response']}\n"
            f"Reflections from similar past situations: {past_memory_str or 'No past memories found.'}\n"
            "Based on all this information, present your argument conversationally."
        )

        # Generate the next argument for the debate
        response = llm.invoke(prompt)
        argument = f"{agent_name}: {response.content}"

        # Update the debate state (full history, side-specific, and current response)
        debate_state = state['investment_debate_state'].copy()
        debate_state['history'] += "\n" + argument
        if agent_name == 'Bull Analyst':
            debate_state['bull_history'] += "\n" + argument
        else:
            debate_state['bear_history'] += "\n" + argument
        debate_state['current_response'] = argument
        debate_state['count'] += 1

        return {"investment_debate_state": debate_state}

    return researcher_node
bull_prompt = "You are a Bull Analyst. Your goal is to argue for investing in the stock. Focus on growth potential, competitive advantages, and positive indicators from the reports. Counter the bear's arguments effectively."
bear_prompt = "You are a Bear Analyst. Your goal is to argue against investing in the stock. Focus on risks, challenges, and negative indicators. Counter the bull's arguments effectively."










bull_researcher_node = create_researcher_node(quick_thinking_llm, bull_memory, bull_prompt, "Bull Analyst")
bear_researcher_node = create_researcher_node(quick_thinking_llm, bear_memory, bear_prompt, "Bear Analyst")

def create_research_manager(llm, memory):
    """Create the judge node that converts debate history into an investment plan.

    Inputs:
        llm: Model used to evaluate arguments and draft the final plan.
        memory: Reserved parameter for interface symmetry (not used directly here).

    Returns:
        Callable ``research_manager_node(state)`` for LangGraph execution.

    How it works:
        Produces a closure that prompts the model with debate transcript and asks for a
        buy/sell/hold recommendation plus actionable strategy.
    """
    def research_manager_node(state):
        """Summarize debate history and emit an investment plan.

        Inputs:
            state: State containing ``investment_debate_state['history']``.

        Returns:
            Dict with ``investment_plan`` text generated by the LLM.

        How it works:
            Injects transcript into a manager prompt, calls the LLM, and stores output.
        """
        prompt = f"""As the Research Manager, your role is to critically evaluate the debate between the Bull and Bear analysts and make a definitive decision.
        Summarize the key points, then provide a clear recommendation: Buy, Sell, or Hold. Develop a detailed investment plan for the trader, including your rationale and strategic actions.
        
        Debate History:
        {state['investment_debate_state']['history']}"""
        response = llm.invoke(prompt)
        return {"investment_plan": response.content}
    return research_manager_node

research_manager_node = create_research_manager(deep_thinking_llm, invest_judge_memory)

print("Researcher and Manager agent creation functions are now available.")




def create_research_manager(llm, memory):
    """Create the judge node that converts debate history into an investment plan.

    Inputs:
        llm: Model used to evaluate arguments and draft the final plan.
        memory: Reserved parameter for interface symmetry (not used directly here).

    Returns:
        Callable ``research_manager_node(state)`` for LangGraph execution.

    How it works:
        Produces a closure that prompts the model with debate transcript and asks for a
        buy/sell/hold recommendation plus actionable strategy.
    """
    def research_manager_node(state):
        """Summarize debate history and emit an investment plan.

        Inputs:
            state: State containing ``investment_debate_state['history']``.

        Returns:
            Dict with ``investment_plan`` text generated by the LLM.

        How it works:
            Injects transcript into a manager prompt, calls the LLM, and stores output.
        """
        prompt = f"""As the Research Manager, your role is to critically evaluate the debate between the Bull and Bear analysts and make a definitive decision.
        Summarize the key points, then provide a clear recommendation: Buy, Sell, or Hold. Develop a detailed investment plan for the trader, including your rationale and strategic actions.
        
        Debate History:
        {state['investment_debate_state']['history']}"""
        response = llm.invoke(prompt)
        return {"investment_plan": response.content}
    return research_manager_node

research_manager_node = create_research_manager(deep_thinking_llm, invest_judge_memory)

print("Researcher and Manager agent creation functions are now available.")




# We'll use the state from the end of the Analyst section.
current_state = initial_state

# Loop through the number of debate rounds defined in our config.
for i in range(config['max_debate_rounds']):
    print(f"--- Investment Debate Round {i+1} ---")
    # The Bull goes first.
    bull_result = bull_researcher_node(current_state)
    current_state['investment_debate_state'] = bull_result['investment_debate_state']
    print("\nBull's Argument:")
    # We parse the response to print only the new argument.
    print(current_state['investment_debate_state']['current_response'].replace('Bull Analyst: ', ''))
    # Then, the Bear rebuts.
    bear_result = bear_researcher_node(current_state)
    current_state['investment_debate_state'] = bear_result['investment_debate_state']
    print("\nBear's Rebuttal:")
    print(current_state['investment_debate_state']['current_response'].replace('Bear Analyst: ', ''))
    print("\n")
# After the loops, store the final debate state back into the main initial_state
initial_state['investment_debate_state'] = current_state['investment_debate_state']





print("Running Research Manager...")
# The manager receives the final state containing the full debate history.
manager_result = research_manager_node(initial_state)
# The manager's output is stored in the 'investment_plan' field.
initial_state['investment_plan'] = manager_result['investment_plan']

console.print("\n----- Research Manager's Investment Plan -----")
console.print(Markdown(initial_state['investment_plan']))




import functools

# This function creates the Trader agent node.
def create_trader(llm, memory):
    """Build the trader node that transforms strategy into an action proposal.

    Inputs:
        llm: Language model used to draft the trading proposal.
        memory: Reserved parameter for future memory integration.

    Returns:
        Callable ``trader_node(state, name)`` used in graph execution.

    How it works:
        Wraps trader prompt logic in a closure so the returned function can consume
        current state and produce a transaction-oriented recommendation.
    """
    def trader_node(state, name):
        """Generate a trader-facing plan with a mandatory final signal line.

        Inputs:
            state: Workflow state with ``investment_plan`` from research manager.
            name: Sender label written back into state.

        Returns:
            Dict containing ``trader_investment_plan`` and ``sender`` fields.

        How it works:
            Prompts the model to convert strategy into concise execution guidance and
            requires standardized BUY/HOLD/SELL marker in the output.
        """
        # The prompt is simple: take the plan and create a proposal.
        # The key instruction is the mandatory final tag.
        prompt = f"""You are a trading agent. Based on the provided investment plan, create a concise trading proposal. 
        Your response must end with 'FINAL TRANSACTION PROPOSAL: **BUY/HOLD/SELL**'.
        
        Proposed Investment Plan: {state['investment_plan']}"""
        result = llm.invoke(prompt)
        # The output updates the state with the trader's plan and identifies the sender.
        return {"trader_investment_plan": result.content, "sender": name}
    return trader_node




# This function is a factory for creating the risk debater nodes.
def create_risk_debator(llm, role_prompt, agent_name):
    """Create a role-specific risk debate node.

    Inputs:
        llm: Language model used to draft the risk perspective.
        role_prompt: Persona instructions (risky/safe/neutral).
        agent_name: Speaker name to stamp into transcript entries.

    Returns:
        Callable ``risk_debator_node(state)`` for one debate turn.

    How it works:
        Returns a closure that reads prior risk transcript, incorporates opponents'
        latest points, and appends a new agent-specific response to state.
    """
    def risk_debator_node(state):
        """Produce one risk-analysis message and update shared debate state.

        Inputs:
            state: Current global state including trader plan and risk transcript.

        Returns:
            Dict with updated ``risk_debate_state``.

        How it works:
            Collects other analysts' latest arguments, prompts the role-specific model,
            appends response to history, updates speaker markers, and increments count.
        """
        # First, get the arguments from the other two debaters from the state.
        risk_state = state['risk_debate_state']
        opponents_args = []
        if agent_name != 'Risky Analyst' and risk_state['current_risky_response']: opponents_args.append(f"Risky: {risk_state['current_risky_response']}")
        if agent_name != 'Safe Analyst' and risk_state['current_safe_response']: opponents_args.append(f"Safe: {risk_state['current_safe_response']}")
        if agent_name != 'Neutral Analyst' and risk_state['current_neutral_response']: opponents_args.append(f"Neutral: {risk_state['current_neutral_response']}")
        
        # Construct the prompt with the trader's plan, debate history, and opponent's arguments.
        prompt = f"""{role_prompt}
        Here is the trader's plan: {state['trader_investment_plan']}
        Debate history: {risk_state['history']}
        Your opponents' last arguments:\n{'\n'.join(opponents_args)}
        Critique or support the plan from your perspective."""
        
        response = llm.invoke(prompt).content
        
        # Update the risk debate state with the new argument.
        new_risk_state = risk_state.copy()
        new_risk_state['history'] += f"\n{agent_name}: {response}"
        new_risk_state['latest_speaker'] = agent_name
        # Store the response in the specific field for this agent.
        if agent_name == 'Risky Analyst': new_risk_state['current_risky_response'] = response
        elif agent_name == 'Safe Analyst': new_risk_state['current_safe_response'] = response
        else: new_risk_state['current_neutral_response'] = response
        new_risk_state['count'] += 1
        return {"risk_debate_state": new_risk_state}
    return risk_debator_node




# The Risky persona advocates for maximizing returns, even if it means higher risk.
risky_prompt = "You are the Risky Risk Analyst. You advocate for high-reward opportunities and bold strategies."

# The Safe persona prioritizes capital preservation above all else.
safe_prompt = "You are the Safe/Conservative Risk Analyst. You prioritize capital preservation and minimizing volatility."
# The Neutral persona provides a balanced, objective viewpoint.
neutral_prompt = "You are the Neutral Risk Analyst. You provide a balanced perspective, weighing both benefits and risks."




# Create the Trader node. We use functools.partial to pre-fill the 'name' argument.
trader_node_func = create_trader(quick_thinking_llm, trader_memory)
trader_node = functools.partial(trader_node_func, name="Trader")

# Create the three risk debater nodes using their specific prompts.
risky_node = create_risk_debator(quick_thinking_llm, risky_prompt, "Risky Analyst")
safe_node = create_risk_debator(quick_thinking_llm, safe_prompt, "Safe Analyst")
neutral_node = create_risk_debator(quick_thinking_llm, neutral_prompt, "Neutral Analyst")





print("Running Trader...")
# Pass the current state to the trader node.
trader_result = trader_node(initial_state)
# Update the state with the trader's output.
initial_state['trader_investment_plan'] = trader_result['trader_investment_plan']

console.print("\n----- Trader's Proposal -----")
console.print(Markdown(initial_state['trader_investment_plan']))





print("--- Risk Management Debate Round 1 ---")

risk_state = initial_state
# We run the debate for the number of rounds specified in our config (currently 1).
for _ in range(config['max_risk_discuss_rounds']):
    
    # Risky analyst goes first.
    risky_result = risky_node(risk_state)
    risk_state['risk_debate_state'] = risky_result['risk_debate_state']
    console.print("\n**Risky Analyst's View:**")
    console.print(Markdown(risk_state['risk_debate_state']['current_risky_response']))
    
    # Then the Safe analyst.
    safe_result = safe_node(risk_state)
    risk_state['risk_debate_state'] = safe_result['risk_debate_state']
    console.print("\n**Safe Analyst's View:**")
    console.print(Markdown(risk_state['risk_debate_state']['current_safe_response']))
    
    # Finally, the Neutral analyst.
    neutral_result = neutral_node(risk_state)
    risk_state['risk_debate_state'] = neutral_result['risk_debate_state']
    console.print("\n**Neutral Analyst's View:**")
    console.print(Markdown(risk_state['risk_debate_state']['current_neutral_response']))

# Update the main state with the final debate transcript.
initial_state['risk_debate_state'] = risk_state['risk_debate_state']





# This function creates the Portfolio Manager node.
def create_risk_manager(llm, memory):
    """Create portfolio-manager node for final risk-adjusted decision.

    Inputs:
        llm: Decision-making model for final buy/sell/hold judgment.
        memory: Reserved parameter for compatibility with other factories.

    Returns:
        Callable ``risk_manager_node(state)``.

    How it works:
        Wraps a prompt template that combines trader proposal and risk debate, then
        returns the closure that writes model output to ``final_trade_decision``.
    """
    def risk_manager_node(state):
        """Generate the final portfolio decision from plan and risk debate.

        Inputs:
            state: Workflow state with trader plan and risk discussion transcript.

        Returns:
            Dict containing ``final_trade_decision`` text.

        How it works:
            Formats a decision prompt, invokes the LLM, and returns the final judgment.
        """
        # The prompt asks for a final, binding decision based on all prior work.
        prompt = f"""As the Portfolio Manager, your decision is final. Review the trader's plan and the risk debate.
        Provide a final, binding decision: Buy, Sell, or Hold, and a brief justification.
        
        Trader's Plan: {state['trader_investment_plan']}
        Risk Debate: {state['risk_debate_state']['history']}"""
        response = llm.invoke(prompt).content
        # The output is stored in the 'final_trade_decision' field of the state.
        return {"final_trade_decision": response}
    return risk_manager_node

# Create the callable manager node.
risk_manager_node = create_risk_manager(deep_thinking_llm, risk_manager_memory)



print("Running Portfolio Manager for final decision...")
# The manager receives the final state containing the trader's plan and the full risk debate.
risk_manager_result = risk_manager_node(initial_state)
# The manager's output is stored in the 'final_trade_decision' field.
initial_state['final_trade_decision'] = risk_manager_result['final_trade_decision']

console.print("\n----- Portfolio Manager's Final Decision -----")
console.print(Markdown(initial_state['final_trade_decision']))



from langchain_core.messages import HumanMessage, RemoveMessage
from langgraph.prebuilt import tools_condition

# The ConditionalLogic class holds the routing functions for our graph.
class ConditionalLogic:
    def __init__(self, max_debate_rounds=1, max_risk_discuss_rounds=1):
        """Store routing thresholds used by conditional graph edges.

        Inputs:
            max_debate_rounds: Number of bull/bear rounds before escalation.
            max_risk_discuss_rounds: Number of risky-safe-neutral cycles allowed.

        Returns:
            None. Persists threshold values on the instance.

        How it works:
            Saves round limits that later routing methods use to decide next nodes.
        """
        # Store the maximum number of rounds from our config.
        self.max_debate_rounds = max_debate_rounds
        self.max_risk_discuss_rounds = max_risk_discuss_rounds
    
    # This function decides whether an analyst agent should continue or call a tool.
    def should_continue_analyst(self, state: AgentState):
        """Route analyst flow to tools or next node based on latest message.

        Inputs:
            state: Current graph state containing latest model/tool messages.

        Returns:
            ``"tools"`` when a tool call is pending, otherwise ``"continue"``.

        How it works:
            Delegates decision to LangGraph's ``tools_condition`` helper.
        """
        # The tools_condition helper checks the last message in the state.
        # If it's a tool call, it returns "tools". Otherwise, it returns "continue".
        return "tools" if tools_condition(state) == "tools" else "continue"
    
    # This function controls the flow of the investment debate.
    # It is called only after the Bear turn to avoid concurrent writes.
    def should_continue_debate(self, state: AgentState) -> str:
        """Decide whether investment debate continues or goes to manager.

        Inputs:
            state: Graph state containing investment debate count/history.

        Returns:
            ``"Research Manager"`` when max rounds reached, else ``"Bull Researcher"``.

        How it works:
            Uses debate turn counter (2 turns per full round) against configured limit.
        """
        # One round = Bull + Bear, so count increases by 2 per full round.
        if state["investment_debate_state"]["count"] >= 2 * self.max_debate_rounds:
            return "Research Manager"
        return "Bull Researcher"
    
    # This function controls the flow of the risk management discussion.
    def should_continue_risk_analysis(self, state: AgentState) -> str:
        """Route to next risk speaker or final risk judge.

        Inputs:
            state: Graph state with risk transcript and latest speaker marker.

        Returns:
            Next node label among risk agents or ``"Risk Judge"`` when complete.

        How it works:
            Checks whether total turns hit configured cap, otherwise cycles speakers in
            Risky -> Safe -> Neutral order.
        """
        # If the risk discussion has reached its maximum rounds, route to the judge.
        if state["risk_debate_state"]["count"] >= 3 * self.max_risk_discuss_rounds:
            return "Risk Judge"
        # Otherwise, continue the discussion by cycling through speakers.
        speaker = state["risk_debate_state"]["latest_speaker"]
        if speaker == "Risky Analyst": return "Safe Analyst"
        if speaker == "Safe Analyst": return "Neutral Analyst"
        return "Risky Analyst"

# Instantiate the logic class with values from our central config.
conditional_logic = ConditionalLogic(
    max_debate_rounds=config['max_debate_rounds'],
    max_risk_discuss_rounds=config['max_risk_discuss_rounds']
)




# This function creates a node that clears the messages from the state.
def create_msg_delete():
    """Build a node that clears prior chat messages before next phase.

    Inputs:
        None.

    Returns:
        Callable ``delete_messages(state)`` that emits RemoveMessage operations.

    How it works:
        Returns a closure that replaces all existing messages with deletions plus one
        fresh ``HumanMessage("Continue")`` to keep graph progression valid.
    """
    # This helper function is designed to be used as a node in the graph.
    def delete_messages(state):
        """Return state update that removes old messages and seeds continuation.

        Inputs:
            state: Graph state containing a ``messages`` list with message IDs.

        Returns:
            Dict with replacement ``messages`` operations for LangGraph.

        How it works:
            Creates a ``RemoveMessage`` for each existing message and appends one new
            human prompt to continue downstream node execution cleanly.
        """
        # We use RemoveMessage to specify which messages to delete.
        # Here, we delete all existing messages and add a fresh HumanMessage to continue the flow.
        return {"messages": [RemoveMessage(id=m.id) for m in state["messages"]] + [HumanMessage(content="Continue")]}
    return delete_messages

# Create the callable message clearing node.
msg_clear_node = create_msg_delete()




from langgraph.prebuilt import ToolNode

# Create a list of all tools available in our toolkit.
all_tools = [
    toolkit.get_yfinance_data,
    toolkit.get_technical_indicators,
    toolkit.get_finnhub_news,
    toolkit.get_social_media_sentiment,
    toolkit.get_fundamental_analysis,
    toolkit.get_macroeconomic_news
]
# Use dedicated tool nodes per analyst path to prevent accidental fan-out.
tool_node_market = ToolNode(all_tools)
tool_node_social = ToolNode(all_tools)
tool_node_news = ToolNode(all_tools)
tool_node_fundamentals = ToolNode(all_tools)




from langgraph.graph import StateGraph, START, END

# Initialize a new StateGraph with our main AgentState.
workflow = StateGraph(AgentState)

# --- Add all nodes to the graph ---
# Add Analyst Team Nodes
workflow.add_node("Market Analyst", market_analyst_node)
workflow.add_node("Social Analyst", social_analyst_node)
workflow.add_node("News Analyst", news_analyst_node)
workflow.add_node("Fundamentals Analyst", fundamentals_analyst_node)
workflow.add_node("tools_market", tool_node_market)
workflow.add_node("tools_social", tool_node_social)
workflow.add_node("tools_news", tool_node_news)
workflow.add_node("tools_fundamentals", tool_node_fundamentals)
workflow.add_node("Msg Clear", msg_clear_node)

# Add Researcher Team Nodes
workflow.add_node("Bull Researcher", bull_researcher_node)
workflow.add_node("Bear Researcher", bear_researcher_node)
workflow.add_node("Research Manager", research_manager_node)

# Add Trader and Risk Team Nodes
workflow.add_node("Trader", trader_node)
workflow.add_node("Risky Analyst", risky_node)
workflow.add_node("Safe Analyst", safe_node)
workflow.add_node("Neutral Analyst", neutral_node)
workflow.add_node("Risk Judge", risk_manager_node)

# --- Wire the nodes together with edges ---
# Set the entry point for the entire workflow.
workflow.set_entry_point("Market Analyst")

# Define the sequential flow and ReAct loops for the Analyst Team.
workflow.add_conditional_edges("Market Analyst", conditional_logic.should_continue_analyst, {"tools": "tools_market", "continue": "Msg Clear"})
workflow.add_edge("tools_market", "Market Analyst")
workflow.add_edge("Msg Clear", "Social Analyst")
workflow.add_conditional_edges("Social Analyst", conditional_logic.should_continue_analyst, {"tools": "tools_social", "continue": "News Analyst"})
workflow.add_edge("tools_social", "Social Analyst")
workflow.add_conditional_edges("News Analyst", conditional_logic.should_continue_analyst, {"tools": "tools_news", "continue": "Fundamentals Analyst"})
workflow.add_edge("tools_news", "News Analyst")
workflow.add_conditional_edges("Fundamentals Analyst", conditional_logic.should_continue_analyst, {"tools": "tools_fundamentals", "continue": "Bull Researcher"})
workflow.add_edge("tools_fundamentals", "Fundamentals Analyst")

# Define the research debate loop (strict sequence to avoid concurrent state writes).
workflow.add_edge("Bull Researcher", "Bear Researcher")
workflow.add_conditional_edges("Bear Researcher", conditional_logic.should_continue_debate)
workflow.add_edge("Research Manager", "Trader")

# Define the risk debate loop.
workflow.add_edge("Trader", "Risky Analyst")
workflow.add_conditional_edges("Risky Analyst", conditional_logic.should_continue_risk_analysis)
workflow.add_conditional_edges("Safe Analyst", conditional_logic.should_continue_risk_analysis)
workflow.add_conditional_edges("Neutral Analyst", conditional_logic.should_continue_risk_analysis)

# Define the final edge to the end of the workflow.
workflow.add_edge("Risk Judge", END)




# The compile() method finalizes the graph and makes it ready for execution.
trading_graph = workflow.compile()
print("Graph compiled successfully.")

# To visualize, you need graphviz installed: pip install pygraphviz
try:
    from IPython.display import Image, display
    # The get_graph() method returns a representation of the graph structure.
    # The draw_png() method renders this structure as a PNG image.
    png_image = trading_graph.get_graph().draw_png()
    display(Image(png_image))
except Exception as e:
    print(f"Graph visualization failed: {e}. Please ensure pygraphviz is installed.")




graph_input = AgentState(
    messages=[HumanMessage(content=f"Analyze {TICKER} for trading on {TRADE_DATE}")],
    company_of_interest=TICKER,
    trade_date=TRADE_DATE,
    # Initialize the debate states with default empty values to ensure a clean start.
    investment_debate_state=InvestDebateState({'history': '', 'current_response': '', 'count': 0, 'bull_history': '', 'bear_history': '', 'judge_decision': ''}),
    risk_debate_state=RiskDebateState({'history': '', 'latest_speaker': '','current_risky_response': '', 'current_safe_response': '', 'current_neutral_response': '', 'count': 0, 'risky_history': '', 'safe_history': '', 'neutral_history': '', 'judge_decision': ''})
)

print(f"Running full analysis for {TICKER} on {TRADE_DATE}")




final_state = None
print("\n--- Invoking Graph Stream ---")
# Set the recursion limit from our config, a safety measure for complex graphs.
graph_config = {"recursion_limit": config['max_recur_limit']}

# Stream full state snapshots at each step.
for step, state_snapshot in enumerate(
    trading_graph.stream(graph_input, config=graph_config, stream_mode="values"),
    start=1,
):
    print(f"Completed step: {step}")
    final_state = state_snapshot

print("\n--- Graph Stream Finished ---")
if final_state is None:
    raise RuntimeError("Graph did not produce a final state.")
print("Final state ready. Keys:", sorted(final_state.keys()))




console.print("\n----- Final Raw Output from Portfolio Manager -----")
console.print(Markdown(final_state['final_trade_decision']))




# 1) Re-run / redefine the class
class SignalProcessor:
    def __init__(self, llm):
        """Initialize signal normalizer with an LLM backend.

        Inputs:
            llm: Chat model used to extract canonical trade signal words.

        Returns:
            None. Stores the model on the instance.

        How it works:
            Persists the LLM so ``process_signal`` can reuse it for classification.
        """
        self.llm = llm

    def process_signal(self, full_signal: str) -> str:
        """Convert free-form decision text into BUY/SELL/HOLD.

        Inputs:
            full_signal: Raw recommendation text generated by upstream agents.

        Returns:
            One of ``BUY``, ``SELL``, ``HOLD``, or ``ERROR_UNPARSABLE_SIGNAL``.

        How it works:
            Prompts the LLM with strict extraction instructions, normalizes casing, and
            validates output against an allowed signal set.
        """
        messages = [
            ("system", "Extract only one of: BUY, SELL, HOLD."),
            ("human", full_signal),
        ]
        result = self.llm.invoke(messages).content.strip().upper()
        return result if result in ["BUY", "SELL", "HOLD"] else "ERROR_UNPARSABLE_SIGNAL"

# 2) Recreate object AFTER class cell
signal_processor = SignalProcessor(quick_thinking_llm)

# 3) Call method
final_signal = signal_processor.process_signal(final_state["final_trade_decision"])
print(final_signal)




# hard reset reflector behavior in current kernel
class Reflector:
    def __init__(self, llm):
        """Prepare reflection helper for post-trade learning updates.

        Inputs:
            llm: Model used to generate reflective advice from outcomes.

        Returns:
            None. Stores model and reusable reflection template.

        How it works:
            Initializes prompt scaffold so later calls can inject context/outcomes and
            write learned guidance into memory stores.
        """
        self.llm = llm
        self.reflection_prompt = """You are an expert financial analyst.
Market Context & Analysis: {situation}
Outcome (Profit/Loss): {returns_losses}"""

    def reflect(self, current_state, returns_losses, memory, component_key_func):
        """Generate reflection text and persist it in vector memory.

        Inputs:
            current_state: Latest workflow state with reports/decisions.
            returns_losses: Numeric or textual outcome signal (profit/loss).
            memory: ``FinancialSituationMemory`` instance to update.
            component_key_func: Callback that extracts component-specific text.

        Returns:
            None. Side effect is adding one new situation/recommendation record.

        How it works:
            Builds a robust situation snapshot, applies extractor callback safely,
            prompts the LLM for reflection, and stores result in memory.
        """
        safe_state = current_state or {}
        try:
            component_text = component_key_func(safe_state)
        except Exception:
            component_text = ""

        situation = (
            f"Reports: {safe_state.get('market_report','')} "
            f"{safe_state.get('sentiment_report','')} "
            f"{safe_state.get('news_report','')} "
            f"{safe_state.get('fundamentals_report','')}\n"
            f"Decision/Analysis Text: {component_text}"
        )
        prompt = self.reflection_prompt.format(
            situation=situation, returns_losses=returns_losses
        )
        result = self.llm.invoke(prompt).content
        memory.add_situations([(situation, result)])

reflector = Reflector(quick_thinking_llm)
hypothetical_returns = 1000
reflection_state = final_state if isinstance(final_state, dict) else {}

print("Reflecting and updating memory for Bull Researcher...")
reflector.reflect(reflection_state, hypothetical_returns, bull_memory, lambda s: s.get("investment_debate_state", {}).get("bull_history", ""))

print("Reflecting and updating memory for Bear Researcher...")
reflector.reflect(reflection_state, hypothetical_returns, bear_memory, lambda s: s.get("investment_debate_state", {}).get("bear_history", ""))

print("Reflecting and updating memory for Trader...")
reflector.reflect(reflection_state, hypothetical_returns, trader_memory, lambda s: s.get("trader_investment_plan", ""))

print("Reflecting and updating memory for Risk Manager...")
reflector.reflect(reflection_state, hypothetical_returns, risk_manager_memory, lambda s: s.get("final_trade_decision", ""))




from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate

# Define a structured schema for evaluation results.
# This ensures the LLM outputs scores in a controlled format.
class Evaluation(BaseModel):
    reasoning_quality: int = Field(description="Score 1-10 on the coherence and logic.")
    evidence_based_score: int = Field(description="Score 1-10 on citation of evidence from reports.")
    actionability_score: int = Field(description="Score 1-10 on how clear and actionable the decision is.")
    justification: str = Field(description="A brief justification for the scores.")

# Create a prompt template for the evaluator model.
# The prompt instructs the LLM to act like a financial auditor.
evaluator_prompt = ChatPromptTemplate.from_template(
    """You are an expert financial auditor. Evaluate the 'Final Trading Decision' based on the provided 'Analyst Reports'.
    Analyst Reports:
    {reports}
    Final Trading Decision to Evaluate:
    {final_decision}
    """
)

# Combine the prompt with an LLM, enforcing structured output via the Evaluation schema.
# `deep_thinking_llm` here is assumed to be a previously defined LLM instance.
evaluator_chain = evaluator_prompt | deep_thinking_llm.with_structured_output(Evaluation)

# Build the full text summary of analyst reports from final_state.
reports_summary = (
    f"Market: {final_state['market_report']}\n"
    f"Sentiment: {final_state['sentiment_report']}\n"
    f"News: {final_state['news_report']}\n"
    f"Fundamentals: {final_state['fundamentals_report']}"
)

# Prepare evaluator input with both reports and the decision to evaluate.
eval_input = {
    "reports": reports_summary,
    "final_decision": final_state['final_trade_decision']
}

# Run the evaluator chain — returns structured Evaluation object.
evaluation_result = evaluator_chain.invoke(eval_input)

# Print the evaluation report in a readable format.
print("----- LLM-as-a-Judge Evaluation Report -----")
pprint(evaluation_result.dict())




def evaluate_ground_truth(ticker, trade_date, signal):
    """Score a trade signal against 5-trading-day market movement.

    Inputs:
        ticker: Yahoo Finance ticker to evaluate.
        trade_date: Intended decision date in ``YYYY-MM-DD`` format.
        signal: Normalized recommendation (BUY/SELL/HOLD).

    Returns:
        Human-readable report string with prices, performance, and correctness verdict.

    How it works:
        Downloads an 8-day window, aligns to first tradable day, computes 5-day return,
        applies threshold rules by signal type, and formats a diagnostic summary.
    """
    try:
        import datetime as dt

        # Parse the input trade date and define an evaluation window of 8 days
        start_date = dt.datetime.strptime(trade_date, "%Y-%m-%d").date()
        end_date = start_date + dt.timedelta(days=8)
        
        # Download market data from Yahoo Finance
        data = yf.download(
            ticker, 
            start=start_date.isoformat(), 
            end=end_date.isoformat(), 
            progress=False
        )
        
        # Ensure enough trading days exist (at least 5 for evaluation)
        if len(data) < 5: 
            return "Insufficient data for ground truth evaluation."
        
        # Find the first trading day index (accounting for weekends/holidays)
        first_trading_day_index = 0
        while data.index[first_trading_day_index].date() < start_date:
            first_trading_day_index += 1
            if first_trading_day_index >= len(data) - 5:
                return "Could not align trade date."
        
        # Get opening price on the aligned trade date
        open_price = data['Open'].iloc[first_trading_day_index]
        
        # Get closing price 5 trading days later
        close_price_5_days_later = data['Close'].iloc[first_trading_day_index + 4]
        
        # Compute % change over 5 days
        performance = ((close_price_5_days_later - open_price) / open_price) * 100
        
        # Default evaluation result
        result = "INCORRECT DECISION"
        
        # Rule-based correctness:
        # - BUY is correct if price went up > +1%
        # - SELL is correct if price went down < -1%
        # - HOLD is correct if price stayed roughly flat (-1% to +1%)
        if ((signal == "BUY" and performance > 1) or 
            (signal == "SELL" and performance < -1) or 
            (signal == "HOLD" and -1 <= performance <= 1)):
            result = "CORRECT DECISION"
            
        # Return a detailed evaluation report
        return (f"----- Ground Truth Evaluation Report -----\n"
                f"Agent Signal: {signal} on {trade_date}\n"
                f"Opening Price on {data.index[first_trading_day_index].strftime('%Y-%m-%d')}: ${open_price:.2f}\n"
                f"Closing Price 5 days later ({data.index[first_trading_day_index+4].strftime('%Y-%m-%d')}): ${close_price_5_days_later:.2f}\n"
                f"Actual Market Performance: {performance:+.2f}%\n"
                f"Evaluation Result: {result}")
    
    # Catch-all error handling (network issues, bad ticker, etc.)
    except Exception as e: 
        return f"Ground truth evaluation failed: {e}"


# Example usage: evaluates if the agent’s signal was correct in hindsight
ground_truth_report = evaluate_ground_truth(TICKER, TRADE_DATE, final_signal)
print(ground_truth_report)




from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
import datetime as dt

# Define schema for audit results
class Audit(BaseModel):
    is_consistent: bool = Field(description="Whether the report is factually consistent with the data.")
    discrepancies: list[str] = Field(description="A list of any identified discrepancies.")
    justification: str = Field(description="A brief justification for the audit result.")

# Prompt template for the auditing task
# The auditor compares the raw data (truth source) against the agent's report
auditor_prompt = ChatPromptTemplate.from_template(
    """You are an auditor. Compare the 'Agent Report' against the 'Raw Data' and check for factual consistency.
    Ignore differences in formatting or summarization, but flag any direct contradictions or claims in the report 
    that are not supported by the data.
    
    Raw Data:
    {raw_data}
    
    Agent Report to Audit:
    {agent_report}
    """
)

# Chain: prompt → deep_thinking_llm → structured output following the Audit schema
auditor_chain = auditor_prompt | deep_thinking_llm.with_structured_output(Audit)

# Pull ~60 days of technical indicator data for context leading up to the trade date
start_date_audit = (
    dt.datetime.strptime(TRADE_DATE, "%Y-%m-%d") - dt.timedelta(days=60)
).strftime('%Y-%m-%d')

raw_market_data_for_audit = toolkit.get_technical_indicators.invoke({
    "symbol": TICKER,
    "start_date": start_date_audit,
    "end_date": TRADE_DATE,
})

# Build input for the auditor (raw technical data + agent’s narrative report)
audit_input = {
    "raw_data": raw_market_data_for_audit,
    "agent_report": final_state['market_report']
}

# Run the chain → structured audit output
audit_result = auditor_chain.invoke(audit_input)

# Pretty-print the audit results
print("----- Factual Consistency Audit Report -----")
pprint(audit_result.dict())


