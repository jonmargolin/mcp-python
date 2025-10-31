# Paper Trading Setup Guide

## 1. Install Dependencies

```bash
pip install alpaca-trade-api yfinance pandas numpy
```

## 2. Get Alpaca Paper Trading Credentials

1. Go to [Alpaca Markets](https://alpaca.markets/)
2. Sign up for a free account
3. Go to "Paper Trading" section
4. Generate API Key and Secret Key

## 3. Set Environment Variables

Add these to your shell profile (.zshrc, .bashrc, etc.):

```bash
export ALPACA_API_KEY="your_api_key_here"
export ALPACA_SECRET_KEY="your_secret_key_here"
```

Or create a `.env` file:
```
ALPACA_API_KEY=your_api_key_here
ALPACA_SECRET_KEY=your_secret_key_here
```

## 4. Run Paper Trading

### Single Test Run:
```bash
python paper_trader.py --once
```

### Continuous Trading:
```bash
python paper_trader.py
```

## 5. Features

- **Real-time Trading**: Executes trades every hour during market hours
- **Parabolic Detection**: Same algorithm as backtest
- **Stop Loss**: 0.75% below minimum after reaching estimated max
- **Paper Trading**: Safe testing with virtual money
- **Logging**: All activities logged to `paper_trader.log`

## 6. Safety Features

- Uses paper trading environment (no real money)
- Comprehensive logging
- Error handling and recovery
- Position size limits (90% of available cash)

## 7. Monitoring

The script logs:
- Account status and buying power
- Current positions and P&L
- Trading signals and decisions
- Order executions
- Errors and warnings

Check `paper_trader.log` for detailed activity logs.

## 8. Strategy Logic

1. **Buy Conditions**:
   - Current price > previous hour's price
   - Parabolic pattern detected
   - Estimated max > current price

2. **Sell Conditions**:
   - Priority 1: Price reaches estimated parabolic max
   - Priority 2: Stop loss (0.75% below minimum after reaching max)

3. **Position Sizing**:
   - Uses 90% of available buying power
   - Market orders for immediate execution