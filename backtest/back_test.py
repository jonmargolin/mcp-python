#!/usr/bin/env python3
"""
Final Backtest: The full Aggregation Strategy with Dynamic Prediction.
"""

import yfinance as yf
import pandas as pd
import numpy as np
import logging
import requests
import json
from datetime import datetime
from typing import Optional, Dict

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('backtest.log', mode='w'),
        logging.StreamHandler()
    ]
)

class FinalTrader:
    def __init__(self, symbol: str = "MSFT", initial_cash: float = 10000):
        self.symbol = symbol
        self.initial_cash = initial_cash
        self.stop_loss_pct = 0.0075
        self.reset_portfolio()

    def reset_portfolio(self):
        self.cash = self.initial_cash
        self.shares = 0
        self.trades = []
        self.price_history = []
        self.active_trade = None
        self.in_downtrend = True

    def get_backtest_data(self, start_date: str, end_date: Optional[str] = None, interval: str = '1m') -> pd.DataFrame:
        logging.info(f"◰ Downloading {interval} data for {self.symbol} from {start_date} to {end_date or 'now'}...")
        try:
            ticker = yf.Ticker(self.symbol)
            df = ticker.history(start=start_date, end=end_date, interval=interval)
            if df.empty: return pd.DataFrame()
            df = df.between_time('09:30', '16:00')
            df = df[df.index.date >= datetime.strptime(start_date, '%Y-%m-%d').date()]
            logging.info(f"✅ Downloaded {len(df)} data points")
            return df
        except Exception as e:
            logging.error(f"❌ Error downloading data: {e}")
            return pd.DataFrame()

    def _calculate_trend(self, prices: list) -> Dict:
        if len(prices) < 3: return {'is_parabolic': False}
        changes = [prices[i] - prices[i-1] for i in range(1, len(prices))]
        accelerations = [changes[i] - changes[i-1] for i in range(1, len(changes))]
        positive_accel = sum(1 for a in accelerations if a > 0)
        if positive_accel >= len(accelerations) * 0.5 and len(accelerations) >= 2:
            current_price = prices[-1]
            avg_change = np.mean(changes[-3:])
            avg_accel = np.mean(accelerations[-2:]) if len(accelerations) >= 2 else 0
            return {
                'is_parabolic': True,
                'estimated_max': current_price + (avg_change * 3) + (avg_accel * 1.5),
            }
        return {'is_parabolic': False}

    def buy_stock(self, price: float, timestamp: datetime):
        shares_to_buy = (self.cash * 0.9) / price
        self.shares += shares_to_buy
        self.cash -= shares_to_buy * price
        self.trades.append({'timestamp': timestamp, 'action': 'BUY', 'price': price, 'shares': shares_to_buy})
        logging.info(f"✅ BUY: {shares_to_buy:.2f} shares at ${price:.2f} at {timestamp.strftime('%H:%M')}")

    def sell_stock(self, price: float, timestamp: datetime, reason: str):
        logging.info(f"❌ SELL: {self.shares:.2f} shares at ${price:.2f} at {timestamp.strftime('%H:%M')} ({reason})")
        self.cash += self.shares * price
        self.shares = 0
        self.trades.append({'timestamp': timestamp, 'action': 'SELL', 'price': price, 'reason': reason})

    def _get_trend(self) -> Optional[Dict]:
        # Prefer 5-min trend
        if len(self.price_history) >= 5:
            prices_5_min = [h['price'] for h in self.price_history[-5:]]
            trend_5_min = self._calculate_trend(prices_5_min)
            if trend_5_min.get('is_parabolic'):
                trend_5_min['source'] = '5-min'
                return trend_5_min

        # Fallback to 10-min trend
        if len(self.price_history) >= 10:
            prices_10_min = [h['price'] for h in self.price_history[-10:]]
            trend_10_min = self._calculate_trend(prices_10_min)
            if trend_10_min.get('is_parabolic'):
                trend_10_min['source'] = '10-min'
                return trend_10_min
        
        return None

    def call_mcp_tool(self, tool_name: str, arguments: dict) -> Optional[dict]:
        """Calls a tool on the MCP HTTP server."""
        try:
            response = requests.post(
                f"http://localhost:8000/tools/{tool_name}/call",
                json=arguments,
                timeout=10
            )
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            logging.error(f"❌ Error calling MCP tool '{tool_name}': {e}")
            return None

    def run_backtest(self, df: pd.DataFrame):
        logging.info("\n-- Running Backtest with Corrected Logic --")
        previous_price = None
        for timestamp, row in df.iterrows():
            current_price = float(row['Close'])
            self.price_history.append({'price': current_price})
            if len(self.price_history) > 200: self.price_history.pop(0)

            # --- Example of calling an MCP tool ---
            if timestamp.minute % 15 == 0: # Every 15 minutes
                logging.info("Calling MCP tool 'get_server_info'...")
                info = self.call_mcp_tool("get_server_info", {})
                if info:
                    # The response from the server is a JSON representation of a ToolResult object.
                    # The actual return value of the tool is inside the 'content' list.
                    content = info.get('content', [])
                    if content:
                        # The content is a list of dicts, e.g., [{'type': 'text', 'text': '...'}]
                        # We'll extract the text from the first text content part.
                        server_info_text = content[0].get('text', '{}')
                        try:
                            # The text itself is a JSON string representing the dictionary returned by the tool.
                            server_info = json.loads(server_info_text)
                            logging.info(f"MCP Server Info: {server_info}")
                        except json.JSONDecodeError:
                            logging.error(f"Could not parse server info: {server_info_text}")

            # --- Main logic is based on whether a trade is active ---
            if self.active_trade:
                # --- 1. Check for selling conditions (Stop Loss / Take Profit) ---
                if current_price <= self.active_trade['stop_loss_price']:
                    self.sell_stock(current_price, timestamp, "Stop Loss")
                    self.active_trade = None
                elif self.active_trade.get('sell_point_active', False) and current_price >= self.active_trade['predicted_max']:
                    self.sell_stock(current_price, timestamp, "Take Profit")
                    self.active_trade = None
                
                # If a sell happened, we update state and skip to the next tick
                if not self.active_trade:
                    if previous_price and current_price <= previous_price: self.in_downtrend = True
                    elif previous_price and current_price > previous_price: self.in_downtrend = False
                    previous_price = current_price
                    continue

                # --- 2. If not sold, perform trade management (Activation) ---
                if not self.active_trade.get('sell_point_active', False):
                    trend = self._get_trend()
                    if trend and trend.get('is_parabolic'):
                        new_pred_max = trend['estimated_max']
                        if (new_pred_max - self.active_trade['open_price']) >= 1:
                            self.active_trade['predicted_max'] = new_pred_max
                            self.active_trade['sell_point_active'] = True
                            logging.info(f"   Sell point activated. New Max=${new_pred_max:.2f}")
            
            else: # No active trade, look for an opportunity to buy
                # --- 3. Look for a buying opportunity ---
                if previous_price and self.in_downtrend and current_price > previous_price:
                    trend = self._get_trend()
                    if trend and trend.get('is_parabolic'):
                        pred_max = trend['estimated_max']
                        sell_point_active = (pred_max - current_price) >= 1
                        
                        self.buy_stock(current_price, timestamp)
                        self.active_trade = {
                            'open_price': current_price,
                            'predicted_max': pred_max,
                            'stop_loss_price': current_price * (1 - self.stop_loss_pct),
                            'sell_point_active': sell_point_active
                        }
                        logging.info(f"   Prediction ({trend['source']}): Max=${pred_max:.2f}")
                        if not sell_point_active:
                            logging.info("   Sell point not active: (Max - Current) < $1")

            # --- Update state for next tick ---
            if previous_price and current_price <= previous_price:
                self.in_downtrend = True
            elif previous_price and current_price > previous_price:
                self.in_downtrend = False
            previous_price = current_price

        if self.shares > 0: self.sell_stock(df['Close'].iloc[-1], df.index[-1], "End of Day")
        final_value = self.cash
        profit = final_value - self.initial_cash
        logging.info(f"\n-- BACKTEST COMPLETE --")
        logging.info(f"Final Portfolio Value: ${final_value:,.2f}")
        logging.info(f"Net Profit: ${profit:,.2f} ({profit/self.initial_cash:.2%})")
        logging.info(f"Total Trades (Buy/Sell pairs): {len(self.trades)/2:.0f}")

def main():
    symbol = "MSFT"
    start_date = "2025-10-17"
    end_date = "2025-10-18"
    logging.info(f"✨ Starting Final Backtest for {symbol} on {start_date}")
    trader = FinalTrader(symbol=symbol)
    df = trader.get_backtest_data(start_date=start_date, end_date=end_date, interval='1m')
    if df.empty or len(df) < 30: return
    trader.run_backtest(df)

if __name__ == "__main__":
    main()