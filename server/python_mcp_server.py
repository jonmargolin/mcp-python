"""
Python MCP Server using FastMCP with Stdio transport
Provides a simple 'hello' tool that greets users by name
"""

from pathlib import Path
import json
import re
import subprocess
import yfinance as yf
from datetime import datetime, timedelta
import pytz
from fastmcp import FastMCP

# Initialize MCP server
mcp = FastMCP("MCP Demo Server")

# Get the logs directory path (relative to the server script)
LOGS_DIR = Path(__file__).parent.parent / "logs"


@mcp.tool()
def hello(username: str) -> str:
    """
    Greets a user by their username

    Args:
        username: The name of the user to greet

    Returns:
        A personalized greeting message
    """
    return f"Hello, {username}! Welcome to the MCP Server."


@mcp.tool()
def add_numbers(a: int, b: int) -> int:
    """
    Add two numbers together

    Args:
        a: First number
        b: Second number

    Returns:
        The sum of a and b
    """
    return a + b


@mcp.tool()
def get_server_info() -> dict:
    """
    Get information about the MCP server

    Returns:
        Dictionary with server information
    """
    return {
        "name": "MCP Demo Server",
        "version": "1.0.0",
        "description": "A simple MCP server with greeting and math tools"
    }


@mcp.tool()
def start_backtest() -> str:
    """
    Starts the backtest script located in the backtest folder.

    Returns:
        A message indicating if the backtest was started successfully or an error message.
    """
    try:
        # Construct the full path to the backtest script
        backtest_script_path = Path(__file__).parent.parent / "backtest" / "back_test.py"

        # Security check: ensure the script exists
        if not backtest_script_path.exists():
            return "Error: backtest/back_test.py not found."

        # Run the backtest script in a separate process
        # We use Popen to run it in the background so it doesn't block the server
        subprocess.Popen(["python", str(backtest_script_path)])

        return "Backtest started successfully. You can check the output in 'backtest.log'."

    except Exception as e:
        return f"Error starting backtest: {str(e)}"



@mcp.tool()
def read_log_file(file_path: str) -> str:
    """
    Read a log file from the logs directory

    Args:
        file_path: Relative path to the log file from the logs folder (e.g., "28/10.25.txt")

    Returns:
        Contents of the log file or error message if file not found
    """
    try:
        # Construct full path
        full_path = LOGS_DIR / file_path

        # Security check: make sure the resolved path is within logs directory
        if not full_path.resolve().is_relative_to(LOGS_DIR.resolve()):
            return f"Error: Access denied. Path must be within logs directory."

        # Check if file exists
        if not full_path.exists():
            return f"Error: Log file not found at {file_path}"

        # Check if it's a file
        if not full_path.is_file():
            return f"Error: {file_path} is not a file"

        # Read the file
        with open(full_path, 'r', encoding='utf-8') as f:
            content = f.read()

        return content

    except Exception as e:
        return f"Error reading log file: {str(e)}"


@mcp.tool()
def list_log_files() -> dict:
    """
    List all available log files in the logs directory

    Returns:
        Dictionary with list of available log files organized by subdirectory
    """
    try:
        if not LOGS_DIR.exists():
            return {"error": "Logs directory not found"}

        log_files = {}

        # Walk through the logs directory
        for path in sorted(LOGS_DIR.rglob("*.txt")):
            relative_path = str(path.relative_to(LOGS_DIR))

            # Get subdirectory name (e.g., "28" from "28/10.25.txt")
            parts = relative_path.split('/')
            if len(parts) > 1:
                subdir = parts[0]
                if subdir not in log_files:
                    log_files[subdir] = []
                log_files[subdir].append(relative_path)
            else:
                if "root" not in log_files:
                    log_files["root"] = []
                log_files["root"].append(relative_path)

        return {
            "logs_directory": str(LOGS_DIR),
            "files": log_files
        }

    except Exception as e:
        return {"error": f"Error listing log files: {str(e)}"}


@mcp.tool()
def read_backtest_log() -> str:
    """
    Read the backtest.log file from the logs directory

    Returns:
        Contents of the backtest log file or error message if file not found
    """
    try:
        # Backtest log is always at logs/backtest.log
        backtest_path = LOGS_DIR / "backtest.log"

        # Check if file exists
        if not backtest_path.exists():
            return "Error: backtest.log file not found in logs directory"

        # Check if it's a file
        if not backtest_path.is_file():
            return "Error: backtest.log is not a file"

        # Read the file
        with open(backtest_path, 'r', encoding='utf-8') as f:
            content = f.read()

        return content

    except Exception as e:
        return f"Error reading backtest log file: {str(e)}"


@mcp.tool()
def analyze_backtest_log() -> str:
    """
    Analyze the backtest.log file and provide expert trading strategy evaluation

    Returns:
        Backtest log content ready for analysis (client will analyze this with LLM expert)
    """
    try:
        # Backtest log is always at logs/backtest.log
        backtest_path = LOGS_DIR / "backtest.log"

        # Check if file exists
        if not backtest_path.exists():
            return "Error: backtest.log file not found in logs directory"

        # Check if it's a file
        if not backtest_path.is_file():
            return "Error: backtest.log is not a file"

        # Read the file
        with open(backtest_path, 'r', encoding='utf-8') as f:
            content = f.read()

        return content

    except Exception as e:
        return f"Error reading backtest log file: {str(e)}"


@mcp.tool()
def analyze_trading_log(file_path: str) -> str:
    """
    Analyze a trading log file and provide expert trading advice on positions and actions

    Args:
        file_path: Relative path to the trading log file from the logs folder (e.g., "28/10.25.txt")

    Returns:
        Trading log content ready for analysis (client will analyze this with LLM trading expert)
    """
    try:
        # Construct full path
        full_path = LOGS_DIR / file_path

        # Security check: make sure the resolved path is within logs directory
        if not full_path.resolve().is_relative_to(LOGS_DIR.resolve()):
            return f"Error: Access denied. Path must be within logs directory."

        # Check if file exists
        if not full_path.exists():
            return f"Error: Trading log file not found at {file_path}"

        # Check if it's a file
        if not full_path.is_file():
            return f"Error: {file_path} is not a file"

        # Read the file
        with open(full_path, 'r', encoding='utf-8') as f:
            content = f.read()

        return content

    except Exception as e:
        return f"Error reading trading log file: {str(e)}"


@mcp.tool()
def validate_backtest_decisions() -> str:
    """
    Validate backtest trading decisions against actual historical data from yfinance

    This tool analyzes if the bot's BUY/SELL decisions in the backtest were optimal by:
    1. Reading the backtest.log file
    2. Fetching actual historical intraday data for the backtest date
    3. Comparing bot decisions vs actual min/max price points
    4. Evaluating the aggregation mode (delta > $1 strategy)
    5. Identifying missed opportunities or suboptimal exits

    Returns:
        JSON string with backtest data, actual market data, and comparison analysis
    """
    try:
        # Read backtest log
        backtest_path = LOGS_DIR / "backtest.log"

        if not backtest_path.exists():
            return json.dumps({"error": "backtest.log file not found"})

        with open(backtest_path, 'r', encoding='utf-8') as f:
            backtest_content = f.read()

        # Parse backtest log to extract key information
        # Extract symbol
        symbol_match = re.search(r'Starting Final Backtest for (\w+)', backtest_content)
        if not symbol_match:
            return json.dumps({"error": "Could not extract symbol from backtest log"})

        symbol = symbol_match.group(1)

        # Extract date
        date_match = re.search(r'on (\d{4}-\d{2}-\d{2})', backtest_content)
        if not date_match:
            return json.dumps({"error": "Could not extract date from backtest log"})

        backtest_date = date_match.group(1)

        # Extract all trades (BUY and SELL)
        trades = []

        # Extract BUY trades
        buy_pattern = r'BUY:\s+([\d.]+)\s+shares\s+at\s+\$([\d.]+)\s+at\s+(\d{2}:\d{2})'
        for match in re.finditer(buy_pattern, backtest_content):
            trades.append({
                "type": "BUY",
                "shares": float(match.group(1)),
                "price": float(match.group(2)),
                "time": match.group(3)
            })

        # Extract SELL trades
        sell_pattern = r'SELL:\s+([\d.]+)\s+shares\s+at\s+\$([\d.]+)\s+at\s+(\d{2}:\d{2})\s+\(([^)]+)\)'
        for match in re.finditer(sell_pattern, backtest_content):
            trades.append({
                "type": "SELL",
                "shares": float(match.group(1)),
                "price": float(match.group(2)),
                "time": match.group(3),
                "reason": match.group(4)
            })

        # Extract final metrics
        final_value_match = re.search(r'Final Portfolio Value:\s+\$([\d,]+\.[\d]+)', backtest_content)
        net_profit_match = re.search(r'Net Profit:\s+\$([\d.]+)\s+\(([\d.]+)\%\)', backtest_content)
        total_trades_match = re.search(r'Total Trades.*:\s+(\d+)', backtest_content)

        backtest_metrics = {
            "final_value": float(final_value_match.group(1).replace(',', '')) if final_value_match else None,
            "net_profit": float(net_profit_match.group(1)) if net_profit_match else None,
            "net_profit_pct": float(net_profit_match.group(2)) if net_profit_match else None,
            "total_trades": int(total_trades_match.group(1)) if total_trades_match else None
        }

        # Fetch actual historical data from yfinance
        ticker = yf.Ticker(symbol)

        # Get 1-minute intraday data for the backtest date
        # Need to fetch data for the day + next day to ensure we get the full trading day
        start_date = datetime.strptime(backtest_date, '%Y-%m-%d')
        end_date = start_date + timedelta(days=2)

        hist_data = ticker.history(
            start=start_date.strftime('%Y-%m-%d'),
            end=end_date.strftime('%Y-%m-%d'),
            interval='1m'
        )

        if hist_data.empty:
            return json.dumps({
                "error": f"Could not fetch historical data for {symbol} on {backtest_date}",
                "symbol": symbol,
                "date": backtest_date
            })

        # Calculate actual min/max for the day
        day_low = float(hist_data['Low'].min())
        day_high = float(hist_data['High'].max())
        day_open = float(hist_data['Open'].iloc[0])
        day_close = float(hist_data['Close'].iloc[-1])

        # Find time of min and max
        min_time = hist_data['Low'].idxmin()
        max_time = hist_data['High'].idxmax()

        # Convert to string for JSON serialization
        min_time_str = min_time.strftime('%Y-%m-%d %H:%M:%S') if hasattr(min_time, 'strftime') else str(min_time)
        max_time_str = max_time.strftime('%Y-%m-%d %H:%M:%S') if hasattr(max_time, 'strftime') else str(max_time)

        # Analyze each trade against actual data
        trade_analysis = []

        # Get timezone from the yfinance data (usually US/Eastern for US stocks)
        if not hist_data.empty and hist_data.index.tz is not None:
            data_tz = hist_data.index.tz
        else:
            # Default to US/Eastern for US stocks
            data_tz = pytz.timezone('America/New_York')

        for trade in trades:
            trade_time_str = trade['time']
            trade_hour, trade_min = map(int, trade_time_str.split(':'))

            # Create timezone-aware datetime to match yfinance data
            trade_datetime = start_date.replace(hour=trade_hour, minute=trade_min)

            # Make it timezone-aware if hist_data has timezone info
            if hist_data.index.tz is not None:
                trade_datetime = data_tz.localize(trade_datetime)

            # Get price at trade time from actual data
            closest_data = hist_data.iloc[(hist_data.index - trade_datetime).abs().argsort()[:1]]

            if not closest_data.empty:
                actual_price = float(closest_data['Close'].iloc[0])
                actual_high = float(closest_data['High'].iloc[0])
                actual_low = float(closest_data['Low'].iloc[0])

                analysis = {
                    "trade": trade,
                    "actual_price_at_time": actual_price,
                    "actual_high_at_time": actual_high,
                    "actual_low_at_time": actual_low,
                    "price_difference": trade['price'] - actual_price,
                    "distance_from_day_low": trade['price'] - day_low,
                    "distance_from_day_high": day_high - trade['price']
                }

                if trade['type'] == 'BUY':
                    analysis['buy_quality'] = 'Excellent' if analysis['distance_from_day_low'] < 2 else \
                                             'Good' if analysis['distance_from_day_low'] < 5 else \
                                             'Fair' if analysis['distance_from_day_low'] < 10 else 'Poor'
                else:  # SELL
                    analysis['sell_quality'] = 'Excellent' if analysis['distance_from_day_high'] < 2 else \
                                              'Good' if analysis['distance_from_day_high'] < 5 else \
                                              'Fair' if analysis['distance_from_day_high'] < 10 else 'Poor'

                trade_analysis.append(analysis)

        # Prepare result
        result = {
            "symbol": symbol,
            "backtest_date": backtest_date,
            "actual_market_data": {
                "day_low": day_low,
                "day_high": day_high,
                "day_open": day_open,
                "day_close": day_close,
                "day_range": day_high - day_low,
                "time_of_low": min_time_str,
                "time_of_high": max_time_str
            },
            "backtest_metrics": backtest_metrics,
            "trades": trades,
            "trade_analysis": trade_analysis,
            "aggregation_mode_evaluation": {
                "strategy": "Wait for delta (max - current) > $1 before setting take profit",
                "day_range": day_high - day_low,
                "sufficient_range": (day_high - day_low) > 1,
                "comment": "Good volatility for this strategy" if (day_high - day_low) > 5 else "Limited range, consider wider delta threshold"
            }
        }

        return json.dumps(result, indent=2)

    except Exception as e:
        return json.dumps({"error": f"Error validating backtest: {str(e)}"})


@mcp.tool()
def get_stock_data(symbol: str, period: str = "1mo", interval: str = "1d") -> str:
    """
    Get stock market data from Yahoo Finance for a given symbol

    Args:
        symbol: Stock ticker symbol (e.g., "AAPL", "TSLA", "SPY")
        period: Time period for data - valid periods: 1d, 5d, 1mo, 3mo, 6mo, 1y, 2y, 5y, 10y, ytd, max (default: 1mo)
        interval: Data interval - valid intervals: 1m, 2m, 5m, 15m, 30m, 60m, 90m, 1h, 1d, 5d, 1wk, 1mo, 3mo (default: 1d)

    Returns:
        JSON string with stock data including current price, historical data, and key statistics
    """
    try:
        # Create ticker object
        ticker = yf.Ticker(symbol)

        # Get stock info
        info = ticker.info

        # Get historical data
        hist = ticker.history(period=period, interval=interval)

        # Prepare response data
        result = {
            "symbol": symbol.upper(),
            "current_price": info.get("currentPrice", "N/A"),
            "previous_close": info.get("previousClose", "N/A"),
            "open": info.get("open", "N/A"),
            "day_high": info.get("dayHigh", "N/A"),
            "day_low": info.get("dayLow", "N/A"),
            "volume": info.get("volume", "N/A"),
            "market_cap": info.get("marketCap", "N/A"),
            "fifty_two_week_high": info.get("fiftyTwoWeekHigh", "N/A"),
            "fifty_two_week_low": info.get("fiftyTwoWeekLow", "N/A"),
            "company_name": info.get("longName", symbol),
            "sector": info.get("sector", "N/A"),
            "industry": info.get("industry", "N/A"),
        }

        # Add historical data summary
        if not hist.empty:
            latest = hist.iloc[-1]
            result["latest_data"] = {
                "date": str(hist.index[-1]),
                "open": float(latest["Open"]),
                "high": float(latest["High"]),
                "low": float(latest["Low"]),
                "close": float(latest["Close"]),
                "volume": int(latest["Volume"])
            }

            # Calculate some basic statistics
            result["period_stats"] = {
                "period": period,
                "interval": interval,
                "data_points": len(hist),
                "period_high": float(hist["High"].max()),
                "period_low": float(hist["Low"].min()),
                "period_avg_volume": int(hist["Volume"].mean()),
                "price_change": float(hist["Close"].iloc[-1] - hist["Close"].iloc[0]),
                "price_change_pct": float((hist["Close"].iloc[-1] - hist["Close"].iloc[0]) / hist["Close"].iloc[0] * 100)
            }

        return json.dumps(result, indent=2)

    except Exception as e:
        error_result = {
            "error": f"Failed to fetch stock data for {symbol}: {str(e)}",
            "symbol": symbol
        }
        return json.dumps(error_result, indent=2)




if __name__ == "__main__":
    mcp.run(transport="http", port=8000)