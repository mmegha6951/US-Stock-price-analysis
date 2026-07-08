# ============================================================
#         US STOCK PRICES - COMPLETE DATA ANALYSIS
#         20 Visualizations | Google Colab Ready
# ============================================================

# ── STEP 1: Install / import libraries ──────────────────────
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as mticker
import matplotlib.dates as mdates
from matplotlib.patches import FancyBboxPatch
import seaborn as sns
from scipy import stats

# ── STEP 2: Load dataset ─────────────────────────────────────
# 🔽 UPDATE this path to your uploaded CSV file in Colab
CSV_PATH = "/content/your_file.csv"          # <-- change filename here

df = pd.read_csv(CSV_PATH)
print("✅ Dataset loaded:", df.shape)

# ── STEP 3: Data Cleaning & Preprocessing ────────────────────

# --- Robust date parsing (handles timezone-aware strings like 2020-01-03 00:00:00-05:00) ---
# utc=True normalises all tz-aware / tz-naive strings into a single UTC datetime
df['Date'] = pd.to_datetime(df['Date'], utc=True, errors='coerce')
# Remove timezone info so the column becomes plain datetime64[ns]
df['Date'] = df['Date'].dt.tz_localize(None)

# Drop rows where Date could not be parsed
before = len(df)
df.dropna(subset=['Date'], inplace=True)
print(f"  Dropped {before - len(df)} rows with unparseable dates.")

# Confirm dtype
print(f"  Date dtype after parsing: {df['Date'].dtype}")
assert pd.api.types.is_datetime64_any_dtype(df['Date']), \
    "❌ Date column is still not datetime! Check your CSV date format."

# Fill missing Sector / Industry with mode
df['Sector']   = df['Sector'].fillna(df['Sector'].mode()[0])
df['Industry'] = df['Industry'].fillna(df['Industry'].mode()[0])

# Replace 0 prices/volume with NaN, then forward/back-fill within each ticker
price_cols = ['Open', 'High', 'Low', 'Close', 'Adj_Close', 'Volume']
df[price_cols] = df[price_cols].replace(0, np.nan)
df.sort_values(['Ticker', 'Date'], inplace=True)

# ffill / bfill compatible with all pandas versions
df[price_cols] = (
    df.groupby('Ticker')[price_cols]
    .transform(lambda x: x.ffill().bfill())
)

# Drop any remaining NaN rows in numeric cols
df.dropna(subset=price_cols, inplace=True)
df.reset_index(drop=True, inplace=True)

# Derived features  (Date is guaranteed datetime here)
df['Daily_Return']    = df.groupby('Ticker')['Close'].pct_change()
df['Price_Range']     = df['High'] - df['Low']
df['Price_Range_Pct'] = (df['Price_Range'] / df['Close']) * 100
df['Year']            = df['Date'].dt.year
df['Month']           = df['Date'].dt.month
df['Month_Name']      = df['Date'].dt.strftime('%b')
df['DayOfWeek']       = df['Date'].dt.day_name()

print("✅ Cleaning done. Final shape:", df.shape)
print(df.dtypes)
print("\nNull counts:\n", df[price_cols].isnull().sum())

# ── STEP 4: Helper aggregates (computed once, reused) ─────────
sector_avg_close   = df.groupby('Sector')['Close'].mean().sort_values(ascending=False)
sector_avg_volume  = df.groupby('Sector')['Volume'].mean().sort_values(ascending=False)
sector_avg_return  = df.groupby('Sector')['Daily_Return'].mean().sort_values(ascending=False)
sector_volatility  = df.groupby('Sector')['Daily_Return'].std().sort_values(ascending=False)

top5_tickers_vol   = df.groupby('Ticker')['Volume'].mean().nlargest(5).index.tolist()
top5_tickers_close = df.groupby('Ticker')['Close'].mean().nlargest(5).index.tolist()

monthly_avg = (
    df.groupby(['Year', 'Month'])['Close']
    .mean()
    .reset_index()
    .sort_values(['Year', 'Month'])
)
monthly_avg['Period'] = pd.to_datetime(
    monthly_avg[['Year', 'Month']].assign(day=1)
)

# ── STEP 5: Global plot style ─────────────────────────────────
plt.rcParams.update({
    'figure.facecolor'  : '#0d1117',
    'axes.facecolor'    : '#161b22',
    'axes.edgecolor'    : '#30363d',
    'axes.labelcolor'   : '#e6edf3',
    'xtick.color'       : '#8b949e',
    'ytick.color'       : '#8b949e',
    'text.color'        : '#e6edf3',
    'grid.color'        : '#21262d',
    'grid.linestyle'    : '--',
    'grid.linewidth'    : 0.6,
    'font.family'       : 'monospace',
    'axes.titlesize'    : 13,
    'axes.labelsize'    : 10,
})

PALETTE   = sns.color_palette("plasma",  12)
PALETTE2  = sns.color_palette("coolwarm", 12)
ACCENT    = '#58a6ff'
ACCENT2   = '#f78166'
ACCENT3   = '#3fb950'


# ╔══════════════════════════════════════════════════════════════╗
# ║              18 VISUALIZATIONS                              ║
# ╚══════════════════════════════════════════════════════════════╝

# ─────────────────────────────────────────────────────────────
# VIZ 1 ▸ Average Closing Price by Sector (Horizontal Bar)
# ─────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(12, 6))
colors = sns.color_palette("plasma", len(sector_avg_close))
bars = ax.barh(sector_avg_close.index, sector_avg_close.values,
               color=colors, edgecolor='none', height=0.65)
for bar, val in zip(bars, sector_avg_close.values):
    ax.text(val + 1, bar.get_y() + bar.get_height() / 2,
            f'${val:,.1f}', va='center', fontsize=9, color='#e6edf3')
ax.set_xlabel("Average Close Price (USD)")
ax.set_title("📊 VIZ 1 — Average Closing Price by Sector", fontsize=14, pad=12, color=ACCENT)
ax.grid(axis='x', alpha=0.4)
ax.invert_yaxis()
plt.tight_layout()
plt.show()

# ─────────────────────────────────────────────────────────────
# VIZ 2 ▸ Market-Wide Daily Return Distribution (KDE + Hist)
# ─────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(12, 5))
returns = df['Daily_Return'].dropna()
returns_clipped = returns.clip(-0.15, 0.15)
ax.hist(returns_clipped, bins=200, color=ACCENT, alpha=0.4,
        density=True, label='Histogram')
kde_x = np.linspace(-0.15, 0.15, 500)
kde = stats.gaussian_kde(returns_clipped)
ax.plot(kde_x, kde(kde_x), color=ACCENT2, lw=2, label='KDE')
ax.axvline(returns.mean(), color=ACCENT3, lw=1.5, linestyle='--', label=f'Mean={returns.mean():.4f}')
ax.set_xlabel("Daily Return")
ax.set_ylabel("Density")
ax.set_title("📊 VIZ 2 — Market-Wide Daily Return Distribution", fontsize=14, pad=12, color=ACCENT)
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# ─────────────────────────────────────────────────────────────
# VIZ 3 ▸ Monthly Average Close Price Over Time (Line)
# ─────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(monthly_avg['Period'], monthly_avg['Close'],
        color=ACCENT, lw=1.8, marker='o', markersize=3, label='Avg Close')
ax.fill_between(monthly_avg['Period'], monthly_avg['Close'],
                alpha=0.15, color=ACCENT)
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.set_xlabel("Date")
ax.set_ylabel("Avg Close Price (USD)")
ax.set_title("📊 VIZ 3 — Monthly Average Close Price Over Time", fontsize=14, pad=12, color=ACCENT)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# ─────────────────────────────────────────────────────────────
# VIZ 4 ▸ Sector-wise Volatility (Std of Daily Returns)
# ─────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(12, 6))
colors = sns.color_palette("magma", len(sector_volatility))
ax.barh(sector_volatility.index, sector_volatility.values * 100,
        color=colors, edgecolor='none', height=0.65)
ax.set_xlabel("Volatility — Std Dev of Daily Return (%)")
ax.set_title("📊 VIZ 4 — Sector-wise Volatility", fontsize=14, pad=12, color=ACCENT)
ax.invert_yaxis()
ax.grid(axis='x', alpha=0.4)
plt.tight_layout()
plt.show()

# ─────────────────────────────────────────────────────────────
# VIZ 5 ▸ Top-5 Tickers by Average Volume (Bar)
# ─────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
vol_data = df.groupby('Ticker')['Volume'].mean().nlargest(10)
colors = sns.color_palette("viridis", 10)
bars = ax.bar(vol_data.index, vol_data.values / 1e6, color=colors, edgecolor='none', width=0.6)
for bar, val in zip(bars, vol_data.values):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
            f'{val/1e6:.1f}M', ha='center', va='bottom', fontsize=8)
ax.set_ylabel("Avg Daily Volume (Millions)")
ax.set_xlabel("Ticker")
ax.set_title("📊 VIZ 5 — Top 10 Tickers by Average Trading Volume", fontsize=14, pad=12, color=ACCENT)
ax.grid(axis='y', alpha=0.4)
plt.tight_layout()
plt.show()

# ─────────────────────────────────────────────────────────────
# VIZ 6 ▸ Correlation Heatmap of Numeric Columns
# ─────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 7))
corr_cols = ['Open', 'High', 'Low', 'Close', 'Adj_Close', 'Volume',
             'Daily_Return', 'Price_Range', 'Price_Range_Pct']
corr = df[corr_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
            linewidths=0.5, ax=ax, cbar_kws={'shrink': 0.8},
            annot_kws={'size': 8})
ax.set_title("📊 VIZ 6 — Correlation Heatmap", fontsize=14, pad=12, color=ACCENT)
plt.tight_layout()
plt.show()

# ─────────────────────────────────────────────────────────────
# VIZ 7 ▸ Number of Companies per Sector (Pie)
# ─────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 7))
sector_count = df.groupby('Sector')['Ticker'].nunique().sort_values(ascending=False)
wedges, texts, autotexts = ax.pie(
    sector_count.values,
    labels=sector_count.index,
    autopct='%1.1f%%',
    colors=sns.color_palette("plasma", len(sector_count)),
    startangle=140,
    pctdistance=0.82,
    wedgeprops=dict(edgecolor='#0d1117', linewidth=1.5)
)
for t in texts:    t.set_fontsize(8);  t.set_color('#e6edf3')
for a in autotexts: a.set_fontsize(7); a.set_color('#0d1117')
ax.set_title("📊 VIZ 7 — Companies per Sector", fontsize=14, pad=12, color=ACCENT)
plt.tight_layout()
plt.show()

# ─────────────────────────────────────────────────────────────
# VIZ 8 ▸ Price Range % (Intra-day Volatility) by Sector — Box
# ─────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 6))
sector_order = df.groupby('Sector')['Price_Range_Pct'].median().sort_values(ascending=False).index
sns.boxplot(data=df, x='Sector', y='Price_Range_Pct',
            order=sector_order, palette='plasma',
            fliersize=1.5, linewidth=0.8, ax=ax)
ax.set_xlabel("Sector")
ax.set_ylabel("Price Range %")
ax.set_title("📊 VIZ 8 — Intra-day Price Range % by Sector", fontsize=14, pad=12, color=ACCENT)
ax.set_ylim(0, df['Price_Range_Pct'].quantile(0.99))
plt.xticks(rotation=35, ha='right')
ax.grid(axis='y', alpha=0.4)
plt.tight_layout()
plt.show()

# ─────────────────────────────────────────────────────────────
# VIZ 9 ▸ Yearly Average Close Price (Grouped Bar by Year)
# ─────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(12, 5))
yearly_avg = df.groupby('Year')['Close'].mean()
colors = sns.color_palette("viridis", len(yearly_avg))
bars = ax.bar(yearly_avg.index.astype(str), yearly_avg.values,
              color=colors, edgecolor='none', width=0.6)
for bar, val in zip(bars, yearly_avg.values):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
            f'${val:.1f}', ha='center', va='bottom', fontsize=8)
ax.set_xlabel("Year")
ax.set_ylabel("Avg Close Price (USD)")
ax.set_title("📊 VIZ 9 — Yearly Average Close Price", fontsize=14, pad=12, color=ACCENT)
ax.grid(axis='y', alpha=0.4)
plt.tight_layout()
plt.show()

# ─────────────────────────────────────────────────────────────
# VIZ 10 ▸ Top-5 Tickers Closing Price Over Time (Multi-Line)
# ─────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 6))
palette_top5 = sns.color_palette("tab10", 5)
for ticker, color in zip(top5_tickers_close, palette_top5):
    sub = df[df['Ticker'] == ticker].sort_values('Date')
    ax.plot(sub['Date'], sub['Close'], lw=1.4, label=ticker, color=color)
ax.set_xlabel("Date")
ax.set_ylabel("Close Price (USD)")
ax.set_title("📊 VIZ 10 — Top-5 Tickers Closing Price Over Time",
             fontsize=14, pad=12, color=ACCENT)
ax.legend(loc='upper left', fontsize=9)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# ─────────────────────────────────────────────────────────────
# VIZ 11 ▸ Average Monthly Return Heatmap (Month × Year)
# ─────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 6))
pivot = df.pivot_table(values='Daily_Return', index='Year',
                        columns='Month', aggfunc='mean') * 100
month_labels = ['Jan','Feb','Mar','Apr','May','Jun',
                'Jul','Aug','Sep','Oct','Nov','Dec']
pivot.columns = [month_labels[m-1] for m in pivot.columns]
sns.heatmap(pivot, cmap='RdYlGn', center=0, annot=True, fmt='.2f',
            linewidths=0.5, ax=ax, cbar_kws={'label': 'Avg Daily Return (%)'},
            annot_kws={'size': 7})
ax.set_title("📊 VIZ 11 — Avg Daily Return Heatmap (Year × Month)",
             fontsize=14, pad=12, color=ACCENT)
plt.tight_layout()
plt.show()

# ─────────────────────────────────────────────────────────────
# VIZ 12 ▸ Volume vs Close Price — Scatter (sampled)
# ─────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 6))
sample = df.dropna(subset=['Volume', 'Close']).sample(
    min(8000, len(df)), random_state=42)
sc = ax.scatter(sample['Volume'] / 1e6, sample['Close'],
                c=sample['Daily_Return'].clip(-0.05, 0.05),
                cmap='RdYlGn', alpha=0.4, s=8, linewidths=0)
cbar = plt.colorbar(sc, ax=ax)
cbar.set_label('Daily Return (clipped ±5%)', fontsize=9)
ax.set_xlabel("Volume (Millions)")
ax.set_ylabel("Close Price (USD)")
ax.set_title("📊 VIZ 12 — Volume vs Close Price (colored by Daily Return)",
             fontsize=14, pad=12, color=ACCENT)
ax.set_xlim(0, sample['Volume'].quantile(0.97) / 1e6)
ax.set_ylim(0, sample['Close'].quantile(0.99))
ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# ─────────────────────────────────────────────────────────────
# VIZ 13 ▸ Day-of-Week Average Return (Bar)
# ─────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 5))
dow_order = ['Monday','Tuesday','Wednesday','Thursday','Friday']
dow_return = df.groupby('DayOfWeek')['Daily_Return'].mean().reindex(dow_order) * 100
colors = [ACCENT3 if v >= 0 else ACCENT2 for v in dow_return.values]
bars = ax.bar(dow_return.index, dow_return.values, color=colors,
              edgecolor='none', width=0.5)
ax.axhline(0, color='#8b949e', lw=1, linestyle='--')
for bar, val in zip(bars, dow_return.values):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + (0.0002 if val >= 0 else -0.0004),
            f'{val:.4f}%', ha='center', va='bottom', fontsize=8)
ax.set_ylabel("Avg Daily Return (%)")
ax.set_title("📊 VIZ 13 — Average Return by Day of Week",
             fontsize=14, pad=12, color=ACCENT)
ax.grid(axis='y', alpha=0.4)
plt.tight_layout()
plt.show()

# ─────────────────────────────────────────────────────────────
# VIZ 14 ▸ Sector Average Daily Return (Horizontal Bar)
# ─────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(12, 6))
colors = [ACCENT3 if v >= 0 else ACCENT2 for v in sector_avg_return.values]
ax.barh(sector_avg_return.index, sector_avg_return.values * 100,
        color=colors, edgecolor='none', height=0.65)
ax.axvline(0, color='#8b949e', lw=1, linestyle='--')
ax.set_xlabel("Avg Daily Return (%)")
ax.set_title("📊 VIZ 14 — Sector Average Daily Return",
             fontsize=14, pad=12, color=ACCENT)
ax.invert_yaxis()
ax.grid(axis='x', alpha=0.4)
plt.tight_layout()
plt.show()

# ─────────────────────────────────────────────────────────────
# VIZ 15 ▸ Top-5 Tickers 30-Day Rolling Avg Volume
# ─────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 6))
palette_vol5 = sns.color_palette("Set2", 5)
for ticker, color in zip(top5_tickers_vol, palette_vol5):
    sub = df[df['Ticker'] == ticker].sort_values('Date').copy()
    sub['Roll_Vol'] = sub['Volume'].rolling(30).mean()
    ax.plot(sub['Date'], sub['Roll_Vol'] / 1e6, lw=1.5,
            label=ticker, color=color)
ax.set_xlabel("Date")
ax.set_ylabel("30-Day Avg Volume (Millions)")
ax.set_title("📊 VIZ 15 — Top-5 Tickers 30-Day Rolling Average Volume",
             fontsize=14, pad=12, color=ACCENT)
ax.legend(fontsize=9)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# ─────────────────────────────────────────────────────────────
# VIZ 16 ▸ Risk vs Return Scatter by Sector (Bubble)
# ─────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(11, 7))
risk_return = pd.DataFrame({
    'Return'    : sector_avg_return * 100,
    'Volatility': sector_volatility * 100,
    'Avg_Vol'   : df.groupby('Sector')['Volume'].mean()
}).dropna()

sizes  = (risk_return['Avg_Vol'] / risk_return['Avg_Vol'].max() * 800).values
colors = sns.color_palette("plasma", len(risk_return))

sc = ax.scatter(risk_return['Volatility'], risk_return['Return'],
                s=sizes, c=colors, alpha=0.85, edgecolors='white', lw=0.6)
for idx, row in risk_return.iterrows():
    ax.annotate(idx, (row['Volatility'], row['Return']),
                textcoords='offset points', xytext=(6, 4),
                fontsize=8, color='#e6edf3')
ax.axhline(0, color='#8b949e', lw=1, linestyle='--')
ax.set_xlabel("Volatility — Std Dev of Daily Return (%)")
ax.set_ylabel("Avg Daily Return (%)")
ax.set_title("📊 VIZ 16 — Risk vs Return by Sector (bubble = avg volume)",
             fontsize=14, pad=12, color=ACCENT)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# ─────────────────────────────────────────────────────────────
# VIZ 17 ▸ High-Low Price Band for Top-5 Tickers (Area)
# ─────────────────────────────────────────────────────────────
fig, axes = plt.subplots(len(top5_tickers_close), 1,
                          figsize=(14, 3 * len(top5_tickers_close)),
                          sharex=False)
palette_band = sns.color_palette("tab10", len(top5_tickers_close))

for i, (ticker, color) in enumerate(zip(top5_tickers_close, palette_band)):
    ax = axes[i]
    sub = df[df['Ticker'] == ticker].sort_values('Date')
    ax.fill_between(sub['Date'], sub['Low'], sub['High'],
                    alpha=0.3, color=color, label='High-Low Band')
    ax.plot(sub['Date'], sub['Close'], color=color, lw=1.2, label='Close')
    ax.set_ylabel("Price (USD)", fontsize=8)
    ax.set_title(f"{ticker}", fontsize=10, color=color)
    ax.legend(fontsize=7, loc='upper left')
    ax.grid(alpha=0.3)

fig.suptitle("📊 VIZ 17 — High-Low Band for Top-5 Tickers",
             fontsize=14, color=ACCENT, y=1.01)
plt.tight_layout()
plt.show()

# ─────────────────────────────────────────────────────────────
# VIZ 18 ▸ Cumulative Return for Top-5 Tickers (Multi-Line)
# ─────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 6))
palette_cum = sns.color_palette("tab10", 5)

for ticker, color in zip(top5_tickers_close, palette_cum):
    sub = df[df['Ticker'] == ticker].sort_values('Date').copy()
    sub['Cum_Return'] = (1 + sub['Daily_Return'].fillna(0)).cumprod() - 1
    ax.plot(sub['Date'], sub['Cum_Return'] * 100,
            lw=1.6, label=ticker, color=color)

ax.axhline(0, color='#8b949e', lw=1, linestyle='--')
ax.yaxis.set_major_formatter(mticker.PercentFormatter())
ax.set_xlabel("Date")
ax.set_ylabel("Cumulative Return (%)")
ax.set_title("📊 VIZ 18 — Cumulative Return for Top-5 Tickers",
             fontsize=14, pad=12, color=ACCENT)
ax.legend(fontsize=9)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# ─────────────────────────────────────────────────────────────
# VIZ 19 ▸ Candlestick Chart — Most Traded Ticker (Last 90 days)
# ─────────────────────────────────────────────────────────────
# NOTE: Uses pure matplotlib — no extra library needed.
# Shows the single highest-volume ticker for the most recent 90 trading days.

def draw_candlestick(ax, sub_df, up_color='#3fb950', down_color='#f78166'):
    """Draw OHLC candlesticks on a matplotlib axis."""
    sub_df = sub_df.copy().reset_index(drop=True)
    width_candle = 0.6
    width_wick   = 0.08

    for i, row in sub_df.iterrows():
        color = up_color if row['Close'] >= row['Open'] else down_color
        # Wick (High - Low)
        ax.bar(i, row['High'] - row['Low'], width_wick,
               bottom=row['Low'], color=color, linewidth=0)
        # Body (Open - Close)
        body_bottom = min(row['Open'], row['Close'])
        body_height = abs(row['Close'] - row['Open'])
        ax.bar(i, body_height if body_height > 0 else 0.01,
               width_candle, bottom=body_bottom,
               color=color, linewidth=0)

    # X-axis: show ~10 date labels evenly spaced
    n = len(sub_df)
    step = max(1, n // 10)
    tick_positions = list(range(0, n, step))
    tick_labels    = [sub_df.loc[p, 'Date'].strftime('%d %b') for p in tick_positions]
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(tick_labels, rotation=35, ha='right', fontsize=8)


# ── Pick ticker: highest average volume in the dataset ──────
top_ticker_candle = df.groupby('Ticker')['Volume'].mean().idxmax()
candle_df = (
    df[df['Ticker'] == top_ticker_candle]
    .sort_values('Date')
    .tail(90)          # last 90 trading days
    .reset_index(drop=True)
)
company = candle_df['Company_Name'].iloc[0]

fig, (ax1, ax2) = plt.subplots(
    2, 1, figsize=(16, 9),
    gridspec_kw={'height_ratios': [3, 1]},
    sharex=False
)

# ── Upper panel: candlestick + 20-day MA ────────────────────
draw_candlestick(ax1, candle_df)

ma20 = candle_df['Close'].rolling(20).mean()
ax1.plot(range(len(candle_df)), ma20, color='#e3b341',
         lw=1.5, linestyle='--', label='20-Day MA', zorder=5)

ax1.set_ylabel("Price (USD)")
ax1.set_title(
    f"📊 VIZ 19 — Candlestick Chart  |  {top_ticker_candle} ({company})  |  Last 90 Trading Days",
    fontsize=13, pad=10, color='#58a6ff'
)
ax1.legend(fontsize=9, loc='upper left')
ax1.grid(alpha=0.25)

# Subtle green/red background bands
for i, row in candle_df.iterrows():
    color = '#3fb95012' if row['Close'] >= row['Open'] else '#f7816612'
    ax1.axvspan(i - 0.5, i + 0.5, color=color, linewidth=0)

# ── Lower panel: volume bars ─────────────────────────────────
vol_colors = [
    '#3fb950' if candle_df.loc[i, 'Close'] >= candle_df.loc[i, 'Open']
    else '#f78166'
    for i in range(len(candle_df))
]
ax2.bar(range(len(candle_df)), candle_df['Volume'] / 1e6,
        color=vol_colors, width=0.7, linewidth=0, alpha=0.85)
ax2.set_ylabel("Volume (M)", fontsize=9)
ax2.set_xlabel("Date")
ax2.grid(alpha=0.25)

# Sync x-ticks on volume panel
n = len(candle_df)
step = max(1, n // 10)
tick_positions = list(range(0, n, step))
tick_labels    = [candle_df.loc[p, 'Date'].strftime('%d %b') for p in tick_positions]
ax2.set_xticks(tick_positions)
ax2.set_xticklabels(tick_labels, rotation=35, ha='right', fontsize=8)

plt.tight_layout()
plt.show()


# ─────────────────────────────────────────────────────────────
# VIZ 20 ▸ Candlestick Grid — Top-4 Tickers by Volume (Last 60 days)
# ─────────────────────────────────────────────────────────────
top4_candle = df.groupby('Ticker')['Volume'].mean().nlargest(4).index.tolist()

fig, axes = plt.subplots(2, 2, figsize=(18, 10))
axes = axes.flatten()

for ax, ticker in zip(axes, top4_candle):
    sub = (
        df[df['Ticker'] == ticker]
        .sort_values('Date')
        .tail(60)
        .reset_index(drop=True)
    )
    company_name = sub['Company_Name'].iloc[0]
    draw_candlestick(ax, sub)

    # 10-day & 20-day moving averages
    ax.plot(range(len(sub)), sub['Close'].rolling(10).mean(),
            color='#e3b341', lw=1.3, linestyle='--', label='MA10')
    ax.plot(range(len(sub)), sub['Close'].rolling(20).mean(),
            color='#58a6ff', lw=1.3, linestyle=':', label='MA20')

    ax.set_title(f"{ticker} — {company_name[:28]}", fontsize=10,
                 color='#58a6ff', pad=6)
    ax.set_ylabel("Price (USD)", fontsize=8)
    ax.legend(fontsize=7, loc='upper left')
    ax.grid(alpha=0.25)

fig.suptitle(
    "📊 VIZ 20 — Candlestick Grid | Top-4 Tickers by Volume | Last 60 Trading Days",
    fontsize=14, color='#58a6ff', y=1.01
)
plt.tight_layout()
plt.show()


# ─────────────────────────────────────────────────────────────
# Summary Statistics Table (bonus printout)
# ─────────────────────────────────────────────────────────────
print("\n" + "="*55)
print("   US STOCK PRICES — SUMMARY STATISTICS")
print("="*55)
print(f"  Total Records   : {len(df):,}")
print(f"  Unique Tickers  : {df['Ticker'].nunique():,}")
print(f"  Unique Sectors  : {df['Sector'].nunique()}")
print(f"  Date Range      : {df['Date'].min().date()} → {df['Date'].max().date()}")
print(f"  Avg Close Price : ${df['Close'].mean():,.2f}")
print(f"  Max Close Price : ${df['Close'].max():,.2f}  ({df.loc[df['Close'].idxmax(),'Ticker']})")
print(f"  Min Close Price : ${df['Close'].min():,.2f}  ({df.loc[df['Close'].idxmin(),'Ticker']})")
print(f"  Avg Daily Return: {df['Daily_Return'].mean()*100:.4f}%")
print(f"  Avg Volatility  : {df['Daily_Return'].std()*100:.4f}%")
print("="*55)
print("\n✅ All 20 visualizations rendered successfully!")
