"""
Python MCP Client
Connects to the MCP Server via Stdio transport and processes user queries
Uses Ollama LLM to intelligently select and call tools
"""

import asyncio
import json
import re
from typing import Optional
from pathlib import Path

import httpx
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import TextContent


# Configuration
OLLAMA_API_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "llama3.2"


async def run_client(server_script_path: str):
    """
    Run the MCP client with proper async context management

    Args:
        server_script_path: Path to the server Python script
    """
    # Get the server directory to run poetry from there
    server_dir = str(Path(server_script_path).parent)

    # Configure server parameters for stdio transport
    # Run poetry from the server directory so it uses the server's environment
    server_params = StdioServerParameters(
        command="bash",
        args=["-c", f"cd {server_dir} && poetry run python {server_script_path}"],
        env=None
    )

    print(f"Connecting to MCP server at {server_script_path}...")

    # Use async context managers properly
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            # Initialize the session
            await session.initialize()

            print("Connected successfully!")

            # Fetch available tools
            tools_list = await session.list_tools()
            tools = tools_list.tools
            print(f"Available tools: {[tool.name for tool in tools]}")

            # Interactive loop
            await interactive_loop(session, tools)


async def interactive_loop(session: ClientSession, tools: list):
    """
    Interactive loop for processing user queries

    Args:
        session: Active MCP client session
        tools: List of available tools
    """
    print("\n" + "=" * 60)
    print("Connection successful! You can now send queries.")
    print("Type 'tools' to list available tools")
    print("Type 'exit' or 'quit' to exit")
    print("=" * 60)

    try:
        while True:
            print()
            query = input("Query> ").strip()

            if not query:
                continue

            if query.lower() in ["exit", "quit", "q"]:
                print("Goodbye!")
                break

            if query.lower() == "tools":
                await list_tools(tools)
                continue

            # Process the query using LLM
            response = await process_query_with_llm(session, tools, query)
            if response:
                print(f"\nResponse: {response}")

    except KeyboardInterrupt:
        print("\n\nGoodbye!")
    except Exception as e:
        print(f"\nError: {e}")


async def list_tools(tools: list):
    """
    Display available tools

    Args:
        tools: List of tool information
    """
    print("\nAvailable Tools:")
    for tool in tools:
        print(f"\n  - {tool.name}: {tool.description}")
        if hasattr(tool, 'inputSchema'):
            print(f"    Schema: {tool.inputSchema}")


def build_system_prompt(tools: list) -> str:
    """
    Build a system prompt that instructs the LLM on available tools

    Args:
        tools: List of available tools

    Returns:
        System prompt string
    """
    tool_descriptions = []

    for tool in tools:
        # Get the properties and required fields
        properties = tool.inputSchema.get('properties', {})
        required = tool.inputSchema.get('required', [])

        # Build argument description with types
        arg_desc = []
        example_args = {}

        for prop_name, prop_info in properties.items():
            prop_type = prop_info.get('type', 'string')
            prop_description = prop_info.get('description', '')
            is_required = prop_name in required

            arg_desc.append(f"    - {prop_name} ({prop_type}){' [required]' if is_required else ''}: {prop_description}")

            # Create example value based on type
            if prop_type == 'string':
                example_args[prop_name] = "example_value"
            elif prop_type == 'integer':
                example_args[prop_name] = 0
            elif prop_type == 'number':
                example_args[prop_name] = 0.0
            elif prop_type == 'boolean':
                example_args[prop_name] = True
            else:
                example_args[prop_name] = "value"

        args_text = "\n".join(arg_desc) if arg_desc else "    (no arguments)"

        tool_desc = f"""
Tool: {tool.name}
Description: {tool.description}
Arguments:
{args_text}

Example:
```json
{{
  "tool": "{tool.name}",
  "arguments": {json.dumps(example_args, indent=4)}
}}
```
"""
        tool_descriptions.append(tool_desc)

    tools_text = "\n".join(tool_descriptions)

    system_prompt = f"""You are a smart assistant connected to tools.

Available tools:
{tools_text}

IMPORTANT INSTRUCTIONS:
- When the user asks to VALIDATE, CHECK, or VERIFY backtest DECISIONS against actual data, use the 'validate_backtest_decisions' tool
- When the user asks to ANALYZE, EVALUATE, or get TRADING ADVICE on trading logs, use the 'analyze_trading_log' tool
- When the user asks to ANALYZE, EVALUATE, or get strategy feedback on BACKTEST results, use the 'analyze_backtest_log' tool
- When the user asks to READ or SHOW the backtest log (without analysis), use the 'read_backtest_log' tool
- When the user asks to read, show, or get log files (without analysis), use the 'read_log_file' tool
- When the user asks to list or see available logs, use the 'list_log_files' tool
- When the user asks for STOCK DATA, PRICE, QUOTE, or MARKET INFO for a ticker/symbol, use the 'get_stock_data' tool
- When the user asks to greet someone, use the 'hello' tool
- When the user asks to add numbers, use the 'add_numbers' tool
- When the user asks for server information, use the 'get_server_info' tool

If a tool is needed, respond ONLY with a JSON block inside triple backticks with the exact format shown in the examples above.
Replace example values with actual values from the user's query.

Do not explain anything. Do not write anything else. Only return valid JSON when a tool is required.

If the user query does NOT require a tool (like greetings, general questions), respond normally in plain text.
"""

    return system_prompt


async def query_llm(query: str, tools: list) -> str:
    """
    Query the Ollama LLM to determine which tool to use

    Args:
        query: User query
        tools: List of available tools

    Returns:
        LLM response as string
    """
    system_prompt = build_system_prompt(tools)

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": query}
    ]

    payload = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": False
    }

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(OLLAMA_API_URL, json=payload)
            response.raise_for_status()
            data = response.json()

            # Extract the message content from Ollama response
            if "message" in data and "content" in data["message"]:
                return data["message"]["content"]
            else:
                return "Error: Unexpected response format from LLM"

    except httpx.ConnectError:
        return "Error: Cannot connect to Ollama. Make sure Ollama is running at http://localhost:11434"
    except Exception as e:
        return f"Error querying LLM: {str(e)}"


def parse_tool_call(llm_response: str) -> Optional[dict]:
    """
    Parse the LLM response to extract tool call JSON

    Args:
        llm_response: Raw response from LLM

    Returns:
        Dictionary with 'tool' and 'arguments' or None if no tool call
    """
    # Look for JSON block inside triple backticks (with or without 'json' marker)
    # Handles both ```json {...} ``` and ``` {...} ```
    patterns = [
        r'```json\s*(\{.*?\})\s*```',  # With json marker
        r'```\s*(\{.*?\})\s*```',       # Without json marker
    ]

    for pattern in patterns:
        match = re.search(pattern, llm_response, re.DOTALL)
        if match:
            try:
                json_str = match.group(1)
                tool_call = json.loads(json_str)

                if "tool" in tool_call and "arguments" in tool_call:
                    return tool_call
            except json.JSONDecodeError as e:
                print(f"Failed to parse JSON: {e}")
                print(f"JSON string was: {json_str[:200]}...")
                continue

    return None


def extract_stock_symbols(log_content: str) -> list:
    """
    Extract stock ticker symbols from trading log content

    Args:
        log_content: Raw content from trading log file

    Returns:
        List of unique stock symbols found in the log
    """
    import re

    # Common stock symbols pattern (2-5 uppercase letters)
    # Look for common stock symbols mentioned in logs
    common_symbols = ['SPY', 'QQQ', 'AAPL', 'MSFT', 'NVDA', 'TSLA', 'AMD', 'META', 'GOOGL', 'AMZN']

    found_symbols = set()

    # First check for common symbols
    for symbol in common_symbols:
        if symbol in log_content:
            found_symbols.add(symbol)

    # Also look for "Watchlist:" pattern
    watchlist_pattern = r'Watchlist:\s*([A-Z,\s]+)'
    watchlist_match = re.search(watchlist_pattern, log_content)
    if watchlist_match:
        symbols = watchlist_match.group(1).split(',')
        for symbol in symbols:
            symbol = symbol.strip()
            if symbol:
                found_symbols.add(symbol)

    # Look for position/trade patterns like "BUY AAPL" or "SELL TSLA"
    trade_pattern = r'\b(?:BUY|SELL|BOUGHT|SOLD|POSITION)\s+([A-Z]{2,5})\b'
    for match in re.finditer(trade_pattern, log_content):
        found_symbols.add(match.group(1))

    return list(found_symbols)


async def fetch_stock_data_for_symbols(session: ClientSession, symbols: list) -> dict:
    """
    Fetch current stock data for a list of symbols (intraday focus)

    Args:
        session: Active MCP client session
        symbols: List of stock ticker symbols

    Returns:
        Dictionary mapping symbols to their stock data
    """
    stock_data = {}

    print(f"Fetching current intraday market data for {len(symbols)} symbols...")

    for symbol in symbols:
        try:
            # Get intraday data: last 1 day with 5-minute intervals for intraday analysis
            result = await session.call_tool("get_stock_data", {"symbol": symbol, "period": "1d", "interval": "5m"})

            # Extract text content
            if result.content:
                for content in result.content:
                    if isinstance(content, TextContent):
                        stock_data[symbol] = content.text
                        break
        except Exception as e:
            print(f"Warning: Could not fetch data for {symbol}: {e}")
            stock_data[symbol] = f"Error fetching data: {str(e)}"

    return stock_data


async def analyze_backtest_validation(validation_data: str) -> str:
    """
    Analyze backtest validation data comparing bot decisions vs actual market data

    Args:
        validation_data: JSON string with backtest vs actual data comparison

    Returns:
        Expert analysis of decision quality and optimization recommendations
    """
    validation_expert_prompt = """You are an expert intraday trading strategy analyst. You will receive JSON data comparing backtest decisions against actual market data.

The JSON contains:
- "actual_market_data": Day's actual LOW, HIGH, OPEN, CLOSE, and times of min/max
- "backtest_metrics": Performance results (profit, number of trades)
- "trades": List of all BUY/SELL trades with times and prices
- "trade_analysis": Each trade analyzed with quality ratings and distances from optimal prices

Your task:
1. Review each trade in "trade_analysis"
2. Look at "distance_from_day_low" for BUYs (lower is better)
3. Look at "distance_from_day_high" for SELLs (lower is better)
4. Check "buy_quality" or "sell_quality" ratings
5. Compare trade times to "time_of_low" and "time_of_high"

Analyze:
- How many BUYs were Excellent/Good/Fair/Poor?
- How many SELLs were Excellent/Good/Fair/Poor?
- Did the bot buy near the day's minimum?
- Did the bot sell near the day's maximum?
- What was the day's range? Was it sufficient for the $1 delta strategy?

Provide specific recommendations:
1. **OVERALL PERFORMANCE**: Rate the decision quality
2. **ENTRY TIMING**: When should the bot have bought? (compare to time_of_low)
3. **EXIT TIMING**: When should the bot have sold? (compare to time_of_high)
4. **DELTA THRESHOLD**: Given the day_range, should $1 be adjusted?
5. **MISSED PROFITS**: Calculate potential profit if bought at LOW and sold at HIGH
6. **ACTIONABLE IMPROVEMENTS**: Specific changes to make

Be specific and use the numbers from the JSON. For example:
"The bot bought at $509.73 at 09:37, which was $X from the day's low of $Y at TIME. This is QUALITY buy."

Use actual data from the JSON to provide concrete, actionable feedback."""

    messages = [
        {"role": "system", "content": validation_expert_prompt},
        {"role": "user", "content": f"""Here is the JSON data comparing backtest trading decisions to actual market data. Please analyze it carefully:

{validation_data}

Focus on:
1. Look at each trade in "trade_analysis" array
2. For BUY trades: check "distance_from_day_low" and "buy_quality"
3. For SELL trades: check "distance_from_day_high" and "sell_quality"
4. Compare to the day's actual LOW and HIGH in "actual_market_data"
5. Evaluate if the $1 delta threshold was appropriate for this day's range

Provide a detailed analysis with specific numbers and actionable recommendations."""}
    ]

    payload = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": False
    }

    try:
        async with httpx.AsyncClient(timeout=90.0) as client:
            print("Analyzing backtest decision quality with expert AI...")
            response = await client.post(OLLAMA_API_URL, json=payload)
            response.raise_for_status()
            data = response.json()

            if "message" in data and "content" in data["message"]:
                return data["message"]["content"]
            else:
                return "Error: Unexpected response format from validation expert AI"

    except httpx.ConnectError:
        return "Error: Cannot connect to Ollama. Make sure Ollama is running at http://localhost:11434"
    except Exception as e:
        return f"Error in validation analysis: {str(e)}"


async def analyze_backtest_results(backtest_content: str) -> str:
    """
    Analyze backtest results with LLM as a trading strategy expert

    Args:
        backtest_content: Raw content from backtest log file

    Returns:
        Backtest analysis and strategy evaluation
    """
    backtest_expert_prompt = """You are an expert trading strategy analyst evaluating backtest results.

Your task:
1. Analyze the backtest performance metrics (profit, win rate, number of trades)
2. Evaluate the BUY/SELL decisions and timing
3. Assess the strategy's risk management (stop losses, position sizing)
4. Identify patterns in successful vs unsuccessful trades
5. Provide specific recommendations to improve the strategy

For your analysis, clearly state:
- OVERALL PERFORMANCE: Rate the strategy (Excellent/Good/Fair/Poor)
- WIN RATE: Calculate the percentage of profitable trades
- AVERAGE PROFIT PER TRADE: Based on the results
- STRENGTHS: What the strategy does well
- WEAKNESSES: What needs improvement
- RISK ASSESSMENT: Is the strategy too aggressive or too conservative?
- OPTIMIZATION RECOMMENDATIONS: Specific changes to improve results

Focus on:
- Entry timing accuracy
- Exit timing and profit-taking strategy
- Loss management
- Trade frequency (overtrading vs undertrading)
- Consistency of results
- Risk-reward ratio
- Drawdown management

Be specific, data-driven, and actionable. Provide concrete suggestions for strategy optimization."""

    messages = [
        {"role": "system", "content": backtest_expert_prompt},
        {"role": "user", "content": f"Please analyze these backtest results and provide strategy evaluation:\n\n{backtest_content}"}
    ]

    payload = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": False
    }

    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            print("Analyzing backtest results with strategy expert AI...")
            response = await client.post(OLLAMA_API_URL, json=payload)
            response.raise_for_status()
            data = response.json()

            if "message" in data and "content" in data["message"]:
                return data["message"]["content"]
            else:
                return "Error: Unexpected response format from backtest expert AI"

    except httpx.ConnectError:
        return "Error: Cannot connect to Ollama. Make sure Ollama is running at http://localhost:11434"
    except Exception as e:
        return f"Error in backtest analysis: {str(e)}"


async def analyze_with_trading_expert(session: ClientSession, log_content: str) -> str:
    """
    Analyze trading log content with LLM as a trading expert, including current market data

    Args:
        session: Active MCP client session
        log_content: Raw content from trading log file

    Returns:
        Trading analysis and recommendations
    """
    # Extract stock symbols from log
    symbols = extract_stock_symbols(log_content)

    # Fetch current stock data for those symbols
    stock_data = {}
    if symbols:
        stock_data = await fetch_stock_data_for_symbols(session, symbols)

    # Build enhanced context with current market data
    market_data_context = ""
    if stock_data:
        market_data_context = "\n\n=== CURRENT MARKET DATA ===\n"
        for symbol, data in stock_data.items():
            market_data_context += f"\n{symbol}:\n{data}\n"

    trading_expert_prompt = """You are an expert INTRADAY/DAY TRADING advisor analyzing a trading bot's log file with current market data.

IMPORTANT: This is an INTRADAY TRADING strategy designed for SINGLE DAY trades. All positions should be entered and exited within the same trading day.

Your task:
1. Analyze the INTRADAY trading activities, positions, P&L from the LOG
2. Compare historical intraday performance with CURRENT MARKET DATA
3. Identify any open positions that should be closed TODAY
4. Evaluate intraday setups and opportunities for TODAY
5. Provide specific actionable recommendations for INTRADAY trades

For each recommendation, clearly state:
- ACTION: CLOSE / OPEN / HOLD (for today only)
- SYMBOL: Which stock/ticker
- ENTRY_PRICE: Suggested entry price for new positions
- TARGET: Intraday profit target price
- STOP_LOSS: Tight stop loss for intraday risk management
- REASON: Why this action is recommended (reference both log history and current market data)
- TIMEFRAME: Best time window for the trade (e.g., "Market open momentum", "Mid-day consolidation break", "Power hour")
- CURRENT_PRICE: Latest market price
- INTRADAY_SETUP: What pattern/setup justifies this trade (e.g., VWAP bounce, EMA crossover, ORB breakout, momentum continuation)

Focus on INTRADAY strategies:
- VWAP (Volume Weighted Average Price) - buy below, sell above
- EMA crossovers (9 EMA / 20 EMA) for momentum
- Opening Range Breakouts (ORB) - first 15-30 min range
- Volume surges and momentum bursts
- Support/resistance levels for the day
- Tight stop losses (0.5% - 1.5% max)
- Quick profit targets (1% - 3%)
- NO overnight positions - close everything before market close
- Scalping opportunities
- News/catalyst-driven moves
- Market open volatility (9:30-10:30 AM EST)
- Power hour momentum (3:00-4:00 PM EST)

Risk management for INTRADAY:
- Position size: 1% risk per trade maximum
- Daily loss limit: 2% maximum
- Close all positions at market close (4:00 PM EST)
- Trailing stops on winners
- Quick exits on losers

Be specific, concise, and actionable. Focus on SAME-DAY opportunities only. Use the current market data to identify intraday setups."""

    user_content = f"""Please analyze this INTRADAY trading log with the current market data and provide SAME-DAY trading recommendations:

=== INTRADAY TRADING LOG ===
{log_content}
{market_data_context}

Based on the historical intraday trading activity and the CURRENT market data, what INTRADAY actions should be taken TODAY?

Remember:
- All positions must be closed by market close (4:00 PM EST)
- Focus on quick intraday setups (VWAP, EMA, ORB, momentum)
- Tight stops (0.5%-1.5%)
- Quick targets (1%-3%)
- Identify best time windows for entries

What are the specific INTRADAY trade recommendations for TODAY?"""

    messages = [
        {"role": "system", "content": trading_expert_prompt},
        {"role": "user", "content": user_content}
    ]

    payload = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": False
    }

    try:
        async with httpx.AsyncClient(timeout=90.0) as client:
            print("Analyzing with trading expert AI (this may take a moment)...")
            response = await client.post(OLLAMA_API_URL, json=payload)
            response.raise_for_status()
            data = response.json()

            if "message" in data and "content" in data["message"]:
                return data["message"]["content"]
            else:
                return "Error: Unexpected response format from trading expert AI"

    except httpx.ConnectError:
        return "Error: Cannot connect to Ollama. Make sure Ollama is running at http://localhost:11434"
    except Exception as e:
        return f"Error in trading analysis: {str(e)}"


async def call_tool(session: ClientSession, tool_name: str, arguments: dict) -> Optional[str]:
    """
    Call a tool on the MCP server

    Args:
        session: Active MCP client session
        tool_name: Name of the tool to call
        arguments: Dictionary of arguments for the tool

    Returns:
        Tool response text or None if call failed
    """
    try:
        print(f"Calling tool '{tool_name}' with arguments: {arguments}")

        # Call the tool
        result = await session.call_tool(tool_name, arguments)

        # Extract text content from response
        tool_result = None
        if result.content:
            for content in result.content:
                if isinstance(content, TextContent):
                    tool_result = content.text
                    break

        if not tool_result:
            tool_result = str(result.content) if result.content else "No response from tool"

        # Special handling for analyze_trading_log tool
        if tool_name == "analyze_trading_log" and not tool_result.startswith("Error:"):
            # Send the log content to LLM for expert analysis with current market data
            analysis = await analyze_with_trading_expert(session, tool_result)
            return analysis

        # Special handling for analyze_backtest_log tool
        if tool_name == "analyze_backtest_log" and not tool_result.startswith("Error:"):
            # Send the backtest content to LLM for strategy evaluation
            analysis = await analyze_backtest_results(tool_result)
            return analysis

        # Special handling for validate_backtest_decisions tool
        if tool_name == "validate_backtest_decisions" and not tool_result.startswith("Error:"):
            # Send the validation data to LLM for expert analysis
            analysis = await analyze_backtest_validation(tool_result)
            return analysis

        return tool_result

    except Exception as e:
        print(f"Error calling tool '{tool_name}': {e}")
        return f"Error: {str(e)}"


async def process_query_with_llm(session: ClientSession, tools: list, query: str) -> Optional[str]:
    """
    Process a user query using LLM to determine which tool to call

    Args:
        session: Active MCP client session
        tools: List of available tools
        query: User's natural language query

    Returns:
        Response text or None if processing failed
    """
    print("Asking LLM to analyze query...")

    # Query the LLM
    llm_response = await query_llm(query, tools)

    # Try to parse as a tool call
    tool_call = parse_tool_call(llm_response)

    if tool_call:
        # LLM wants to call a tool
        tool_name = tool_call["tool"]
        arguments = tool_call["arguments"]

        # Call the tool
        result = await call_tool(session, tool_name, arguments)
        return result
    else:
        # LLM responded with plain text (no tool needed)
        return llm_response


async def interactive_mode(server_script_path: str):
    """Main interactive CLI interface for the MCP client"""
    print("=" * 60)
    print("Python MCP Client - Interactive Mode with LLM")
    print("=" * 60)

    try:
        await run_client(server_script_path)
    except Exception as e:
        print(f"Failed to connect: {e}")
        import traceback
        traceback.print_exc()


def main():
    """Entry point for the client"""
    # Determine the server script path
    # Assumes server is in ../server/python_mcp_server.py relative to this file
    current_file = Path(__file__).resolve()
    server_script_path = str(current_file.parent.parent / "server" / "python_mcp_server.py")

    # Run the interactive mode
    asyncio.run(interactive_mode(server_script_path))


if __name__ == "__main__":
    main()
