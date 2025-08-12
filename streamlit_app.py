import streamlit as st
import pandas as pd
import numpy as np
from statsmodels.nonparametric.smoothers_lowess import lowess
from io import StringIO
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import re
from datetime import datetime, timedelta

# -------------------------------
# Page Config
# -------------------------------
st.set_page_config(
    page_title="Trading Dashboard", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------------------
# App Title
# -------------------------------
st.markdown("<h1 style='text-align: center; color: #fdd835;'>📊 Advanced LOWESS + RSI Trading Dashboard</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #888;'>Professional TradingView-style interactive charts with technical analysis</p>", unsafe_allow_html=True)
st.markdown("---")

# -------------------------------
# Sidebar Configuration
# -------------------------------
with st.sidebar:
    st.header("🔧 Dashboard Settings")
    
    # File Upload Section
    st.subheader("📁 Data Upload")
    uploaded_file = st.file_uploader(
        "Upload Historical Data (CSV)", 
        type=["csv"],
        help="Upload your historical trading data in CSV format"
    )
    
    # Show sample format
    with st.expander("📋 Required CSV Format"):
        st.code("""
Required columns:
- date (DD-MM-YYYY or YYYY-MM-DD)
- time (HH:MM:SS)
- open, high, low, close (price data)
- volume (trading volume)

Optional VIX columns:
- vix_open, vix_high, vix_low, vix_close
        """)
    
    # Download sample file
    sample_data = """date,time,open,high,low,close,volume,vix_open,vix_high,vix_low,vix_close
01-01-2024,09:00:00,4500.0,4520.0,4495.0,4510.0,1000000,18.5,19.0,18.2,18.8
01-01-2024,09:01:00,4510.0,4525.0,4505.0,4515.0,1200000,18.8,19.2,18.5,18.9"""
    
    st.download_button(
        label="📥 Download Sample CSV",
        data=sample_data,
        file_name="sample_trading_data.csv",
        mime="text/csv"
    )

# -------------------------------
# Enhanced Data Loading Functions
# -------------------------------

@st.cache_data
def load_data_from_upload(uploaded_file):
    """
    Enhanced function to load data from uploaded CSV file.
    Supports multiple CSV formats and provides detailed error handling.
    """
    try:
        # Read the uploaded file
        content = uploaded_file.getvalue()
        text = content.decode('utf-8', errors='ignore')
        
        # Try reading as standard CSV first
        try:
            df = pd.read_csv(StringIO(text))
            st.success(f"✅ Successfully loaded {len(df)} rows of data")
        except Exception as e:
            st.error(f"❌ Error reading CSV: {str(e)}")
            return None
        
        # Normalize column names (convert to lowercase and strip whitespace)
        df.columns = [col.lower().strip() for col in df.columns]
        
        # Check for required columns
        required_columns = ['date', 'time', 'open', 'high', 'low', 'close', 'volume']
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            st.error(f"❌ Missing required columns: {missing_columns}")
            st.info("Available columns: " + ", ".join(df.columns))
            return None
        
        # Clean and convert data types
        df['close'] = pd.to_numeric(df['close'], errors='coerce')
        df['open'] = pd.to_numeric(df['open'], errors='coerce')
        df['high'] = pd.to_numeric(df['high'], errors='coerce')
        df['low'] = pd.to_numeric(df['low'], errors='coerce')
        df['volume'] = pd.to_numeric(df['volume'], errors='coerce')
        
        # Remove rows with invalid price data
        initial_rows = len(df)
        df = df.dropna(subset=['close', 'open', 'high', 'low'])
        if len(df) < initial_rows:
            st.warning(f"⚠️ Removed {initial_rows - len(df)} rows with invalid price data")
        
        # Create datetime column
        try:
            # Try different date formats
            df['datetime_str'] = df['date'].astype(str) + ' ' + df['time'].astype(str)
            
            # Try DD-MM-YYYY format first
            try:
                df['Datetime'] = pd.to_datetime(df['datetime_str'], format='%d-%m-%Y %H:%M:%S')
            except:
                # Try YYYY-MM-DD format
                try:
                    df['Datetime'] = pd.to_datetime(df['datetime_str'], format='%Y-%m-%d %H:%M:%S')
                except:
                    # Try automatic parsing
                    df['Datetime'] = pd.to_datetime(df['datetime_str'], errors='coerce')
            
            df = df.dropna(subset=['Datetime'])
            if df.empty:
                st.error("❌ Could not parse any valid dates")
                return None
                
        except Exception as e:
            st.error(f"❌ Error parsing datetime: {str(e)}")
            return None
        
        # Sort by datetime
        df = df.sort_values('Datetime').reset_index(drop=True)
        
        # Validate price data
        invalid_prices = df[(df['high'] < df['low']) | (df['close'] < 0) | (df['volume'] < 0)]
        if not invalid_prices.empty:
            st.warning(f"⚠️ Found {len(invalid_prices)} rows with invalid price data (high < low or negative values)")
            df = df[~df.index.isin(invalid_prices.index)]
        
        # Display data summary
        with st.expander("📊 Data Summary"):
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Records", len(df))
                st.metric("Date Range", f"{df['Datetime'].min().date()} to {df['Datetime'].max().date()}")
            with col2:
                st.metric("Price Range", f"{df['close'].min():.2f} - {df['close'].max():.2f}")
                st.metric("Avg Volume", f"{df['volume'].mean():,.0f}")
            with col3:
                st.metric("Data Quality", f"{(1-df.isnull().sum().sum()/(len(df)*len(df.columns)))*100:.1f}%")
        
        return df
        
    except Exception as e:
        st.error(f"❌ Unexpected error loading data: {str(e)}")
        return None

def create_sample_data():
    """
    Create sample data for demonstration when no file is uploaded
    """
    np.random.seed(42)
    
    # Generate sample datetime range
    start_date = datetime.now() - timedelta(days=30)
    dates = pd.date_range(start=start_date, periods=500, freq='1min')
    
    # Generate realistic price data using random walk
    initial_price = 4500
    returns = np.random.normal(0, 0.002, len(dates))
    prices = [initial_price]
    
    for return_val in returns[1:]:
        new_price = prices[-1] * (1 + return_val)
        prices.append(new_price)
    
    # Create OHLC data
    df = pd.DataFrame({
        'Datetime': dates,
        'close': prices
    })
    
    # Generate open, high, low from close prices
    df['open'] = df['close'].shift(1).fillna(df['close'].iloc[0])
    df['high'] = df[['open', 'close']].max(axis=1) * np.random.uniform(1.0, 1.005, len(df))
    df['low'] = df[['open', 'close']].min(axis=1) * np.random.uniform(0.995, 1.0, len(df))
    
    # Generate volume
    df['volume'] = np.random.randint(500000, 2000000, len(df))
    
    return df

# -------------------------------
# Data Loading Logic
# -------------------------------

# Load data based on file upload
if uploaded_file is not None:
    df = load_data_from_upload(uploaded_file)
    data_source = "Uploaded File"
else:
    st.info("👆 Please upload a CSV file to get started, or use the sample data below")
    if st.button("🎲 Use Sample Data for Demo", type="secondary"):
        df = create_sample_data()
        data_source = "Sample Data"
        st.success("✅ Sample data loaded for demonstration")
    else:
        st.stop()

# If data loading failed, stop execution
if df is None:
    st.stop()

# -------------------------------
# Enhanced Date Filter
# -------------------------------
st.subheader("📅 Date Range Filter")

# Ensure datetime column exists
if 'Datetime' not in df.columns:
    st.error("❌ No datetime column found in the data")
    st.stop()

# Get date range
min_date = df['Datetime'].min().date()
max_date = df['Datetime'].max().date()

col1, col2 = st.columns(2)
with col1:
    from_date = st.date_input(
        "From Date", 
        value=max_date - timedelta(days=7),  # Default to last 7 days
        min_value=min_date, 
        max_value=max_date
    )
with col2:
    to_date = st.date_input(
        "To Date", 
        value=max_date,
        min_value=min_date, 
        max_value=max_date
    )

# Validate date range
if from_date > to_date:
    st.error("❌ 'From Date' cannot be after 'To Date'")
    st.stop()

# Filter data
mask = (df['Datetime'] >= pd.Timestamp(from_date)) & (df['Datetime'] <= pd.Timestamp(to_date) + pd.Timedelta(days=1))
df_filtered = df[mask].copy()

if df_filtered.empty:
    st.warning(f"⚠️ No data found between {from_date} and {to_date}")
    st.stop()

df_filtered = df_filtered.sort_values('Datetime').reset_index(drop=True)
df_filtered['TimeLabel'] = df_filtered['Datetime'].dt.strftime('%Y-%m-%d %H:%M')

# -------------------------------
# Technical Indicators Configuration
# -------------------------------
st.subheader("⚙️ Technical Indicators Settings")

col1, col2, col3 = st.columns(3)
with col1:
    rsi_period = st.slider("RSI Period", min_value=5, max_value=50, value=14, help="Period for RSI calculation")
with col2:
    lowess_frac = st.slider("LOWESS Smoothing", min_value=0.05, max_value=0.5, value=0.1, step=0.05, help="Fraction of data used for LOWESS smoothing")
with col3:
    band_window = st.slider("Band Window", min_value=20, max_value=100, value=50, help="Window for volatility bands calculation")

# -------------------------------
# Enhanced RSI Calculation
# -------------------------------
def calculate_rsi(prices, period=14):
    """Calculate RSI with improved handling of edge cases"""
    delta = prices.diff()
    gain = delta.where(delta > 0, 0)
    loss = (-delta).where(delta < 0, 0)
    
    # Use exponential moving average for better responsiveness
    alpha = 1.0 / period
    avg_gain = gain.ewm(alpha=alpha, adjust=False).mean()
    avg_loss = loss.ewm(alpha=alpha, adjust=False).mean()
    
    rs = avg_gain / (avg_loss + 1e-10)  # Avoid division by zero
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50)  # Fill NaN with neutral RSI value

df_filtered['RSI'] = calculate_rsi(df_filtered['close'], period=rsi_period)

# -------------------------------
# Enhanced LOWESS Calculation
# -------------------------------
def calculate_lowess_bands(prices, frac=0.1, band_window=50):
    """Calculate LOWESS trend with dynamic volatility bands"""
    x = np.arange(len(prices))
    y = prices.values
    
    # Calculate LOWESS trend
    lowess_result = lowess(y, x, frac=frac, it=3, return_sorted=False)
    trend = lowess_result
    
    # Calculate residuals and dynamic bands
    residuals = y - trend
    
    # Use rolling standard deviation for dynamic bands
    window = min(band_window, len(prices))
    rolling_std = pd.Series(residuals).rolling(window=window, center=True).std()
    rolling_std = rolling_std.fillna(method='bfill').fillna(method='ffill')
    
    bands = {
        'trend': trend,
        'upper_1': trend + rolling_std,
        'upper_2': trend + 2 * rolling_std,
        'lower_1': trend - rolling_std,
        'lower_2': trend - 2 * rolling_std,
    }
    
    return bands

# Calculate LOWESS bands
bands = calculate_lowess_bands(df_filtered['close'], frac=lowess_frac, band_window=band_window)
for key, values in bands.items():
    df_filtered[f'LOWESS_{key}'] = values

# -------------------------------
# Enhanced Interactive Chart
# -------------------------------
fig = make_subplots(
    rows=3, cols=1,
    shared_xaxes=True,
    vertical_spacing=0.03,
    row_heights=[0.6, 0.2, 0.2],
    subplot_titles=(
        f"💹 Price Analysis with LOWESS Channel ({data_source}: {from_date} to {to_date})", 
        "📊 Trading Volume", 
        f"📈 RSI Indicator ({rsi_period}-period)"
    )
)

# Enhanced Price Chart with better styling
fig.add_trace(go.Candlestick(
    x=df_filtered['TimeLabel'],
    open=df_filtered['open'],
    high=df_filtered['high'],
    low=df_filtered['low'],
    close=df_filtered['close'],
    name='Price',
    increasing_line_color='#00ff88',
    decreasing_line_color='#ff4444',
    increasing_fillcolor='rgba(0, 255, 136, 0.8)',
    decreasing_fillcolor='rgba(255, 68, 68, 0.8)',
    line=dict(width=1)
), row=1, col=1)

# LOWESS trend and bands with improved styling
fig.add_trace(go.Scatter(
    x=df_filtered['TimeLabel'], 
    y=df_filtered['LOWESS_trend'],
    mode='lines', 
    name='LOWESS Trend', 
    line=dict(color='#fdd835', width=3),
    hovertemplate='Trend: %{y:.2f}<extra></extra>'
), row=1, col=1)

# Volatility bands with fill
fig.add_trace(go.Scatter(
    x=df_filtered['TimeLabel'], 
    y=df_filtered['LOWESS_upper_2'], 
    mode='lines', 
    name='Upper Band 2σ', 
    line=dict(color='rgba(239, 83, 80, 0.6)', width=1, dash='dash'),
    fill=None
), row=1, col=1)

fig.add_trace(go.Scatter(
    x=df_filtered['TimeLabel'], 
    y=df_filtered['LOWESS_lower_2'], 
    mode='lines', 
    name='Lower Band 2σ', 
    line=dict(color='rgba(38, 166, 154, 0.6)', width=1, dash='dash'),
    fill='tonexty',
    fillcolor='rgba(100, 100, 100, 0.1)'
), row=1, col=1)

fig.add_trace(go.Scatter(
    x=df_filtered['TimeLabel'], 
    y=df_filtered['LOWESS_upper_1'], 
    mode='lines', 
    name='Upper Band 1σ', 
    line=dict(color='rgba(239, 83, 80, 0.8)', width=1, dash='dot')
), row=1, col=1)

fig.add_trace(go.Scatter(
    x=df_filtered['TimeLabel'], 
    y=df_filtered['LOWESS_lower_1'], 
    mode='lines', 
    name='Lower Band 1σ', 
    line=dict(color='rgba(38, 166, 154, 0.8)', width=1, dash='dot')
), row=1, col=1)

# Enhanced Volume Chart
colors = ['#00ff88' if close >= open else '#ff4444' 
          for close, open in zip(df_filtered['close'], df_filtered['open'])]

fig.add_trace(go.Bar(
    x=df_filtered['TimeLabel'],
    y=df_filtered['volume'],
    name='Volume',
    marker_color=colors,
    opacity=0.7,
    hovertemplate='Volume: %{y:,.0f}<extra></extra>'
), row=2, col=1)

# Enhanced RSI Chart with colored zones
fig.add_trace(go.Scatter(
    x=df_filtered['TimeLabel'], 
    y=df_filtered['RSI'],
    mode='lines+markers', 
    name='RSI', 
    line=dict(color='#ab47bc', width=2),
    marker=dict(size=3),
    hovertemplate='RSI: %{y:.1f}<extra></extra>'
), row=3, col=1)

# RSI reference lines with colored zones
fig.add_hrect(y0=70, y1=100, fillcolor="rgba(255, 68, 68, 0.2)", layer="below", line_width=0, row=3, col=1)
fig.add_hrect(y0=0, y1=30, fillcolor="rgba(0, 255, 136, 0.2)", layer="below", line_width=0, row=3, col=1)
fig.add_hline(y=70, line_dash="dash", line_color="#ff4444", annotation_text="Overbought (70)", row=3, col=1)
fig.add_hline(y=50, line_dash="dot", line_color="#888888", row=3, col=1)
fig.add_hline(y=30, line_dash="dash", line_color="#00ff88", annotation_text="Oversold (30)", row=3, col=1)

# Enhanced Layout
fig.update_layout(
    title=dict(
        text="Advanced Trading Dashboard with Technical Analysis",
        x=0.5,
        font=dict(size=20, color='#fdd835')
    ),
    hovermode="x unified",
    hoverlabel=dict(
        bgcolor="rgba(0,0,0,0.9)",
        font_size=13,
        font_color="white",
        bordercolor="white",
        align="left"
    ),
    height=1000,
    legend=dict(
        orientation="h",
        yanchor="top",
        y=-0.12,
        xanchor="center",
        x=0.5,
        font=dict(size=11)
    ),
    margin=dict(l=10, r=10, t=60, b=80),
    template="plotly_dark",
    uirevision='constant',
    plot_bgcolor='rgba(0,0,0,0)',
    paper_bgcolor='rgba(0,0,0,0)'
)

# Style individual subplots
fig.update_xaxes(
    type='category',
    showgrid=True,
    gridwidth=1,
    gridcolor='rgba(128,128,128,0.2)',
    showline=True,
    linewidth=1,
    linecolor='rgba(128,128,128,0.5)'
)

fig.update_yaxes(
    showgrid=True,
    gridwidth=1,
    gridcolor='rgba(128,128,128,0.2)',
    showline=True,
    linewidth=1,
    linecolor='rgba(128,128,128,0.5)'
)

# Display the chart
st.plotly_chart(fig, use_container_width=True, config={
    "displayModeBar": True,
    "modeBarButtonsToRemove": ['pan2d', 'lasso2d'],
    "displaylogo": False
})

# -------------------------------
# Data Analysis Summary
# -------------------------------
st.subheader("📊 Technical Analysis Summary")

col1, col2, col3, col4 = st.columns(4)

current_price = df_filtered['close'].iloc[-1]
current_rsi = df_filtered['RSI'].iloc[-1]
price_change = ((current_price - df_filtered['close'].iloc[0]) / df_filtered['close'].iloc[0]) * 100
volume_avg = df_filtered['volume'].mean()

with col1:
    st.metric(
        label="Current Price",
        value=f"{current_price:.2f}",
        delta=f"{price_change:.2f}%"
    )

with col2:
    rsi_status = "Overbought" if current_rsi > 70 else "Oversold" if current_rsi < 30 else "Neutral"
    rsi_color = "🔴" if current_rsi > 70 else "🟢" if current_rsi < 30 else "🟡"
    st.metric(
        label=f"RSI {rsi_color}",
        value=f"{current_rsi:.1f}",
        delta=rsi_status
    )

with col3:
    trend_direction = "↗️ Bullish" if df_filtered['close'].iloc[-1] > df_filtered['LOWESS_trend'].iloc[-1] else "↘️ Bearish"
    st.metric(
        label="Trend Status",
        value=trend_direction,
        delta=f"vs LOWESS"
    )

with col4:
    st.metric(
        label="Avg Volume",
        value=f"{volume_avg:,.0f}",
        delta=f"Current: {df_filtered['volume'].iloc[-1]:,.0f}"
    )

# -------------------------------
# Export Data Option
# -------------------------------
st.subheader("💾 Export Data")

col1, col2 = st.columns(2)
with col1:
    # Export filtered data
    csv_data = df_filtered.to_csv(index=False)
    st.download_button(
        label="📥 Download Filtered Data (CSV)",
        data=csv_data,
        file_name=f"trading_data_{from_date}_to_{to_date}.csv",
        mime="text/csv"
    )

with col2:
    # Export technical indicators
    indicators_df = df_filtered[['Datetime', 'close', 'RSI', 'LOWESS_trend', 'LOWESS_upper_1', 'LOWESS_lower_1']].copy()
    indicators_csv = indicators_df.to_csv(index=False)
    st.download_button(
        label="📈 Download Technical Indicators (CSV)",
        data=indicators_csv,
        file_name=f"technical_indicators_{from_date}_to_{to_date}.csv",
        mime="text/csv"
    )

# -------------------------------
# Footer
# -------------------------------
st.markdown("---")
st.markdown(
    "<p style='text-align: center; color: #666;'>Advanced Trading Dashboard • Built with Streamlit & Plotly • Technical Analysis Tools</p>", 
    unsafe_allow_html=True
)