import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import time
import random
from datetime import datetime, timedelta
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
import warnings

# Suppress harmless sklearn warnings in this example
warnings.filterwarnings('ignore')

# ==============================================================================
# 1. CONFIGURATION (REQUIRED: EDIT THESE DETAILS)
# ==============================================================================
# NOTE: The MetaTrader 5 terminal MUST be running on your machine for this script to work.
ACCOUNT_CONFIG = {
    # Replace with your actual MT5 login details
    "login": 12345678,         # Your MT5 Account Number (as an integer)
    "password": "YOUR_PASSWORD", # Your MT5 Account Password
    "server": "YOUR_BROKER_SERVER_NAME", # e.g., "MetaQuotes-Demo" or your broker's server
    # The path is usually needed if MT5 terminal is not the default path
    "path": "C:\\Program Files\\MetaTrader 5\\terminal64.exe" # Adjust if necessary
}

SYMBOL = "EURUSD"
TIMEFRAME = mt5.TIMEFRAME_H1
VOLUME = 0.01  # Minimum trade volume (use cautiously)
RISK_PER_TRADE_PERCENT = 0.005 # 0.5% of equity to risk for SL calculation
MAX_CONCURRENT_TRADES = 2 # Max number of trades per strategy (2 * 2 = 4 total)

# ==============================================================================
# 2. MT5 CONNECTION AND UTILITY FUNCTIONS
# ==============================================================================

def initialize_mt5():
    """Initializes the connection to the MetaTrader 5 terminal."""
    if not mt5.initialize(path=ACCOUNT_CONFIG['path']):
        print(f"MT5 initialize() failed, error code: {mt5.last_error()}")
        return None
    
    if not mt5.login(ACCOUNT_CONFIG['login'], ACCOUNT_CONFIG['password'], ACCOUNT_CONFIG['server']):
        print(f"Login failed, error code: {mt5.last_error()}")
        mt5.shutdown()
        return None
    
    print("MT5 connection successful and account logged in.")
    return True

def shutdown_mt5():
    """Shuts down the connection to the MetaTrader 5 terminal."""
    mt5.shutdown()
    print("MT5 connection shut down.")

def get_market_data(symbol, timeframe, count=1000):
    """Retrieves historical OHLC data from MT5."""
    rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, count)
    if rates is None or len(rates) == 0:
        print(f"Error getting rates for {symbol}: {mt5.last_error()}")
        return pd.DataFrame()
    
    df = pd.DataFrame(rates)
    df['time'] = pd.to_datetime(df['time'], unit='s')
    df.set_index('time', inplace=True)
    return df

def send_trade_order(symbol, action, volume, price, sl, tp, deviation=20, comment="AI_TRADER"):
    """Sends a market order to the MT5 terminal."""
    
    # Calculate deviation for market execution
    symbol_info = mt5.symbol_info(symbol)
    if symbol_info is None:
        print(f"Error getting symbol info for {symbol}")
        return None

    # Determine trade type (BUY or SELL)
    order_type = mt5.ORDER_TYPE_BUY if action == mt5.TRADE_ACTION_BUY else mt5.ORDER_TYPE_SELL
    
    # Create the trade request
    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": symbol,
        "volume": volume,
        "type": order_type,
        "price": price,
        "sl": sl,
        "tp": tp,
        "deviation": deviation,
        "magic": random.randint(1000, 9999), # Unique ID for your bots
        "comment": comment,
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_FOK,
    }
    
    # Send the order
    result = mt5.order_send(request)
    
    if result.retcode != mt5.TRADE_RETCODE_DONE:
        print(f"Order failed. Code: {result.retcode}. Description: {result.comment}")
        return None
    
    print(f"Order successfully sent: {action} {volume} {symbol} @ {price}. Ticket: {result.order}")
    return result

def close_position(position):
    """Closes an open position."""
    if position is None:
        return
    
    # Determine the opposite trade type (BUY to close SELL, SELL to close BUY)
    trade_type = mt5.ORDER_TYPE_SELL if position.type == mt5.ORDER_TYPE_BUY else mt5.ORDER_TYPE_BUY
    
    price = mt5.symbol_info_tick(position.symbol).bid if trade_type == mt5.ORDER_TYPE_SELL else mt5.symbol_info_tick(position.symbol).ask
    
    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": position.symbol,
        "volume": position.volume,
        "type": trade_type,
        "position": position.ticket,
        "price": price,
        "deviation": 20,
        "magic": position.magic,
        "comment": "CLOSE_TRADER",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_FOK,
    }
    
    result = mt5.order_send(request)
    
    if result.retcode != mt5.TRADE_RETCODE_DONE:
        print(f"Closure failed for position {position.ticket}. Code: {result.retcode}. Desc: {result.comment}")
        return None
        
    print(f"Position {position.ticket} closed successfully.")
    return result

# ==============================================================================
# 3. MACHINE LEARNING MODEL (Strategy 1: AI-Assisted Mean Reversion)
# ==============================================================================

class AISignals:
    def __init__(self):
        self.model = LogisticRegression(solver='liblinear')
        self.is_trained = False
    
    def calculate_indicators(self, df):
        """Generates technical features for ML training and prediction."""
        # Simple Moving Averages (Features)
        df['SMA_10'] = df['close'].rolling(window=10).mean()
        df['SMA_50'] = df['close'].rolling(window=50).mean()
        
        # Mean Reversion Signal (Feature)
        # How far is the current close from the longer-term average?
        df['Dev_from_SMA'] = df['close'] - df['SMA_50']
        
        # Volatility (Feature)
        df['Volatility'] = df['close'].rolling(window=14).std()
        
        # Target variable: 1 (Buy) if price is significantly higher in 5 bars, -1 (Sell) if lower
        df['Future_Price'] = df['close'].shift(-5)
        df['Price_Change'] = (df['Future_Price'] - df['close']) / df['close']
        
        # Define the threshold for a 'significant' move (e.g., 0.05% move)
        threshold = 0.0005
        df['Target'] = 0
        df.loc[df['Price_Change'] > threshold, 'Target'] = 1  # Buy signal
        df.loc[df['Price_Change'] < -threshold, 'Target'] = -1 # Sell signal
        
        # Drop NaN values created by rolling windows and future shift
        df.dropna(inplace=True)
        
        return df

    def train_model(self, df):
        """Trains the ML model on historical data."""
        df_processed = self.calculate_indicators(df.copy())
        
        if df_processed.empty:
            print("Cannot train model: data is empty after processing.")
            return

        features = ['SMA_10', 'SMA_50', 'Dev_from_SMA', 'Volatility']
        X = df_processed[features]
        y = df_processed['Target']
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
        
        # Train the model
        self.model.fit(X_train, y_train)
        self.is_trained = True
        print("\n--- AI Model Training Report ---")
        print(f"Trained on {len(X_train)} samples.")
        
        # Evaluate performance (Optional: uncomment for detailed report)
        # y_pred = self.model.predict(X_test)
        # print(classification_report(y_test, y_pred, zero_division=0))
        print("--------------------------------")


    def predict_signal(self, df):
        """Uses the trained model to predict the next trade signal."""
        if not self.is_trained:
            print("Model not trained yet. Returning neutral signal (0).")
            return 0
        
        # Get the latest row for prediction
        latest_data = self.calculate_indicators(df.copy()).iloc[-1]
        
        features = ['SMA_10', 'SMA_50', 'Dev_from_SMA', 'Volatility']
        X_live = latest_data[features].values.reshape(1, -1)
        
        prediction = self.model.predict(X_live)[0]
        
        # Convert prediction back to meaningful signal
        if prediction == 1:
            return 1 # BUY
        elif prediction == -1:
            return -1 # SELL
        else:
            return 0 # HOLD

# ==============================================================================
# 4. TRADING STRATEGIES
# ==============================================================================

# Initialize AI model globally (or within a main function)
ai_model = AISignals()

def get_risk_params(symbol, entry_price, signal):
    """Calculates Stop Loss (SL) and Take Profit (TP) based on a simple risk rule."""
    
    # Get symbol properties for precision
    symbol_info = mt5.symbol_info(symbol)
    if symbol_info is None:
        return 0, 0
    
    point = symbol_info.point
    
    # Define SL/TP distance in points (e.g., 200 points = 20 pips)
    SL_POINTS = 200
    TP_POINTS = 400
    
    if signal == 1: # BUY
        sl = entry_price - SL_POINTS * point
        tp = entry_price + TP_POINTS * point
    elif signal == -1: # SELL
        sl = entry_price + SL_POINTS * point
        tp = entry_price - TP_POINTS * point
    else:
        return 0, 0

    # Ensure SL/TP respects symbol's stop level (min distance)
    sl = round(sl, symbol_info.digits)
    tp = round(tp, symbol_info.digits)
    
    return sl, tp

def strategy_ai_mean_reversion(symbol, df, ai_model, magic_id=1001):
    """
    Strategy 1: AI-Assisted Mean Reversion.
    Uses the trained model to find entry points. Trades in the direction 
    predicted by the AI.
    """
    print(f"\n--- Running Strategy 1 (AI Mean Reversion) ---")
    
    # Get current open positions for this strategy (based on magic number)
    positions = mt5.positions_get(symbol=symbol)
    active_positions = [pos for pos in positions if pos.magic == magic_id] if positions else []

    # Close logic (e.g., if price has moved against the trade significantly)
    # For simplicity, we rely on the MT5 SL/TP but you can add custom close logic here
    if active_positions:
        print(f"Active positions for AI Strategy: {len(active_positions)}")
        if len(active_positions) >= MAX_CONCURRENT_TRADES:
            print("Max positions reached for this strategy. Holding.")
            return

    # Entry Logic
    signal = ai_model.predict_signal(df)
    
    current_tick = mt5.symbol_info_tick(symbol)
    if current_tick is None:
        print("Error getting current tick. Skipping entry.")
        return

    entry_price = current_tick.ask if signal == 1 else current_tick.bid
    sl, tp = get_risk_params(symbol, entry_price, signal)

    if signal == 1 and len(active_positions) < MAX_CONCURRENT_TRADES: # BUY Signal
        send_trade_order(symbol, mt5.TRADE_ACTION_BUY, VOLUME, entry_price, sl, tp, comment="AI_MR_BUY")
    elif signal == -1 and len(active_positions) < MAX_CONCURRENT_TRADES: # SELL Signal
        send_trade_order(symbol, mt5.TRADE_ACTION_SELL, VOLUME, entry_price, sl, tp, comment="AI_MR_SELL")
    else:
        print("AI Signal: HOLD.")

def strategy_trend_following(symbol, df, magic_id=2002):
    """
    Strategy 2: Rules-Based Trend Following.
    Uses a simple Moving Average Crossover (e.g., SMA 10 and 50) for diversification.
    This provides a counter-correlated strategy to the Mean Reversion.
    """
    print(f"\n--- Running Strategy 2 (Rules Trend Follow) ---")
    
    # Calculate SMAs
    df['SMA_10'] = df['close'].rolling(window=10).mean()
    df['SMA_50'] = df['close'].rolling(window=50).mean()
    
    # Check for crossover on the last completed candle
    last_idx = -2 # Index for the last completed candle
    
    if df.empty or len(df) < 50:
        print("Not enough data for Trend Following Strategy.")
        return

    current_positions = mt5.positions_get(symbol=symbol)
    active_positions = [pos for pos in current_positions if pos.magic == magic_id] if current_positions else []
    
    # Check current trend signals
    fast_ma = df['SMA_10'].iloc[last_idx]
    slow_ma = df['SMA_50'].iloc[last_idx]
    
    # Trend is up if fast > slow, down if fast < slow
    signal = 0
    if fast_ma > slow_ma:
        signal = 1 # BUY Trend
    elif fast_ma < slow_ma:
        signal = -1 # SELL Trend
        
    print(f"Current MA Signal: {'BUY' if signal == 1 else 'SELL' if signal == -1 else 'HOLD'}")

    # Exit Logic (Optional: Close all positions if trend reverses)
    if active_positions:
        current_type = active_positions[0].type
        is_long = current_type == mt5.ORDER_TYPE_BUY
        
        if (is_long and signal == -1) or (not is_long and signal == 1):
            print("Trend reversal detected. Closing all existing positions for this strategy.")
            for pos in active_positions:
                close_position(pos)
            active_positions = []
            
        if len(active_positions) >= MAX_CONCURRENT_TRADES:
            print("Max positions reached for this strategy. Holding.")
            return

    # Entry Logic
    if signal != 0 and len(active_positions) < MAX_CONCURRENT_TRADES:
        current_tick = mt5.symbol_info_tick(symbol)
        if current_tick is None: return

        entry_price = current_tick.ask if signal == 1 else current_tick.bid
        sl, tp = get_risk_params(symbol, entry_price, signal)

        if signal == 1:
            send_trade_order(symbol, mt5.TRADE_ACTION_BUY, VOLUME, entry_price, sl, tp, comment="TF_MA_BUY")
        elif signal == -1:
            send_trade_order(symbol, mt5.TRADE_ACTION_SELL, VOLUME, entry_price, sl, tp, comment="TF_MA_SELL")

# ==============================================================================
# 5. MAIN EXECUTION LOOP
# ==============================================================================

def run_trading_bot():
    """Main function to run the bot."""
    if not initialize_mt5():
        return

    # --- Initial Model Training ---
    print("\n[STEP 1] Initializing and training the AI model...")
    history_df = get_market_data(SYMBOL, TIMEFRAME, count=5000)
    if history_df.empty:
        print("FATAL: Could not retrieve historical data for training.")
        shutdown_mt5()
        return

    ai_model.train_model(history_df)
    
    # --- Live Trading Loop ---
    print("\n[STEP 2] Entering live trading loop. Monitoring market...")
    print(f"Running strategies on {SYMBOL} ({str(TIMEFRAME).split('.')[-1]} timeframe).")
    
    try:
        while True:
            print(f"\n--- TRADING BOT CYCLE STARTED: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ---")
            
            # 1. Fetch the latest market data for both strategies
            latest_df = get_market_data(SYMBOL, TIMEFRAME, count=100)
            if latest_df.empty:
                print("Skipping cycle: Failed to get latest data.")
                time.sleep(60)
                continue

            # 2. Execute Strategy 1 (AI-Assisted Mean Reversion)
            strategy_ai_mean_reversion(SYMBOL, latest_df, ai_model, magic_id=1001)

            # 3. Execute Strategy 2 (Rules-Based Trend Following - Diversification)
            strategy_trend_following(SYMBOL, latest_df, magic_id=2002)

            # 4. Check account status (for monitoring)
            account_info = mt5.account_info()
            if account_info:
                print(f"\n[ACCOUNT] Equity: {account_info.equity:.2f} | Balance: {account_info.balance:.2f} | Margin: {account_info.margin:.2f}")
            
            # Wait for the next cycle (e.g., 5 minutes or based on your timeframe)
            print("Cycle complete. Waiting 5 minutes for next check...")
            time.sleep(300) # Wait 5 minutes
            
    except KeyboardInterrupt:
        print("\nTrading bot manually stopped.")
    except Exception as e:
        print(f"\nAn unexpected error occurred: {e}")
        
    finally:
        shutdown_mt5()

if __name__ == "__main__":
    run_trading_bot()

# To run this script:
# 1. Ensure MetaTrader 5 terminal is running.
# 2. Install necessary libraries: pip install MetaTrader5 pandas numpy scikit-learn
# 3. Fill in your ACCOUNT_CONFIG details.
# 4. Run the script: python mt5_ai_trader.py
