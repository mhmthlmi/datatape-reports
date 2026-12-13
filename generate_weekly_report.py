import os
import time
from html import escape as h_esc
from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd
import requests
import yfinance as yf

FRED_API_KEY = os.environ.get("FRED_API_KEY", "").strip()

GREEN = "#10B981"
BLUE = "#38BDF8"
RED = "#EF4444"
GOLD = "#F59E0B"
PURPLE = "#A855F7"

CROSS_ASSET_UNIVERSE = [
    ("S&P 500 (SPY)", "SPY", "$", "Equities"),
    ("Nasdaq 100 (QQQ)", "QQQ", "$", "Equities"),
    ("Small Caps (IWM)", "IWM", "$", "Equities"),
    ("Emerging Mkts (EEM)", "EEM", "$", "Global Equity"),
    ("Bitcoin (BTC)", "BTC-USD", "$", "Crypto"),
    ("Ethereum (ETH)", "ETH-USD", "$", "Crypto"),
    ("Gold (XAU)", "GC=F", "$", "Commodities"),
    ("Silver (XAG)", "SI=F", "$", "Commodities"),
    ("Crude Oil (WTI)", "CL=F", "$", "Energy"),
    ("Copper (HG)", "HG=F", "$", "Metals"),
    ("20Y US Bonds (TLT)", "TLT", "$", "Fixed Income"),
    ("US Dollar (DXY)", "DX-Y.NYB", "", "FX"),
]

ANOMALY_SCAN_UNIVERSE = CROSS_ASSET_UNIVERSE + [
    ("Nvidia (NVDA)", "NVDA", "$", "AI & Chips"),
    ("Apple (AAPL)", "AAPL", "$", "Mega-Cap Tech"),
    ("Microsoft (MSFT)", "MSFT", "$", "Mega-Cap Tech"),
    ("Tesla (TSLA)", "TSLA", "$", "Auto & AI"),
    ("Volatility (VIX)", "^VIX", "", "Volatility"),
    ("Real Estate (VNQ)", "VNQ", "$", "Real Estate"),
]


def clean_index(series: pd.Series) -> pd.Series:
    s = series.copy()
    s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
    return s[~s.index.duplicated(keep="last")].sort_index()


def _format_val(val: float, prefix: str, ticker: str) -> str:
    if ticker == "^VIX":
        return f"{val:.2f}"
    if abs(val) >= 1000:
        return f"{prefix}{val:,.0f}"
    if abs(val) >= 10:
        return f"{prefix}{val:,.2f}"
    return f"{prefix}{val:,.3f}"


def _regime_label_and_color(score: float):
    if score >= 76:
        return "EUPHORIC RISK-ON", GREEN
    if score >= 56:
        return "RISK-ON", GREEN
    if score >= 45:
        return "NEUTRAL", BLUE
    if score >= 25:
        return "DEFENSIVE", GOLD
    return "RISK-OFF", RED


def _download_with_retry(tickers: list, period: str = "15mo", retries: int = 3) -> pd.DataFrame:
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            raw = yf.download(
                tickers,
                period=period,
                interval="1d",
                auto_adjust=True,
                progress=False,
                threads=False,
            )
            if raw is not None and not raw.empty:
                close_df = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
                if isinstance(close_df, pd.Series):
                    close_df = close_df.to_frame(name=tickers[0])
                if not close_df.empty:
                    print(f"Yahoo Finance veri çekildi (deneme {attempt}, satır: {len(close_df)}).")
                    return close_df
        except Exception as exc:
            last_err = exc
            print(f"Yahoo Finance deneme {attempt} uyarısı: {exc}")
        if attempt < retries:
            time.sleep(2 * attempt)
    raise RuntimeError(f"Yahoo Finance verileri çekilemedi. Son hata: {last_err}")


def fetch_fred_series(series_id: str, years_back: int = 3) -> pd.Series:
    if not FRED_API_KEY:
        raise RuntimeError("FRED_API_KEY ortam değişkeni tanımlı değil.")
    start_str = (datetime.now(timezone.utc) - timedelta(days=365 * years_back)).strftime("%Y-%m-%d")
    url = (
        f"https://api.stlouisfed.org/fred/series/observations"
        f"?series_id={series_id}&api_key={FRED_API_KEY}&file_type=json&observation_start={start_str}"
    )
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    obs = resp.json().get("observations", [])
    dates = [pd.to_datetime(o["date"]) for o in obs if o.get("value") not in (None, ".")]
    vals = [float(o["value"]) for o in obs if o.get("value") not in (None, ".")]
    return clean_index(pd.Series(vals, index=dates))


def compute_regime_data(close_df: pd.DataFrame) -> dict:
    cols = {}
    for tk in ["SPY", "^VIX", "DX-Y.NYB", "GC=F", "HG=F", "HYG", "TLT"]:
        if tk in close_df.columns:
            s = clean_index(close_df[tk].dropna())
            if len(s) >= 60:
                cols[tk] = s

    df = pd.DataFrame(cols).ffill().dropna()
    if len(df) < 60:
        return {
            "score_int": 50,
            "delta_1w": 0.0,
            "label": "NEUTRAL",
            "color": BLUE,
            "components": [],
        }

    pillars = {}
    weights = {}

    if "SPY" in df.columns:
        sma200 = df["SPY"].rolling(200, min_periods=100).mean()
        dist = ((df["SPY"] / sma200) - 1.0) * 100.0
        pillars["S&P 500 Trend"] = np.clip(50.0 + dist * 4.5, 0.0, 100.0)
        weights["S&P 500 Trend"] = 0.25

    if "^VIX" in df.columns:
        pillars["Volatility (VIX)"] = np.clip(100.0 - (df["^VIX"] - 11.0) * 3.8, 0.0, 100.0)
        weights["Volatility (VIX)"] = 0.25

    if "HG=F" in df.columns and "GC=F" in df.columns:
        cg = df["HG=F"] / df["GC=F"]
        cg_sma = cg.rolling(50, min_periods=20).mean()
        cg_dist = ((cg / cg_sma) - 1.0) * 100.0
        pillars["Copper / Gold"] = np.clip(50.0 + cg_dist * 5.0, 0.0, 100.0)
        weights["Copper / Gold"] = 0.20

    if "DX-Y.NYB" in df.columns:
        dxy_sma = df["DX-Y.NYB"].rolling(50, min_periods=20).mean()
        dxy_dist = ((df["DX-Y.NYB"] / dxy_sma) - 1.0) * 100.0
        pillars["US Dollar (DXY)"] = np.clip(50.0 - dxy_dist * 12.0, 0.0, 100.0)
        weights["US Dollar (DXY)"] = 0.15

    if "HYG" in df.columns and "TLT" in df.columns:
        cr = df["HYG"] / df["TLT"]
        cr_sma = cr.rolling(50, min_periods=20).mean()
        cr_dist = ((cr / cr_sma) - 1.0) * 100.0
        pillars["Bond Credit (HYG/TLT)"] = np.clip(50.0 + cr_dist * 8.0, 0.0, 100.0)
        weights["Bond Credit (HYG/TLT)"] = 0.15
    elif "TLT" in df.columns:
        tlt_sma = df["TLT"].rolling(50, min_periods=20).mean()
        tlt_dist = ((df["TLT"] / tlt_sma) - 1.0) * 100.0
        pillars["US Bonds (TLT)"] = np.clip(50.0 - tlt_dist * 6.0, 0.0, 100.0)
        weights["US Bonds (TLT)"] = 0.15

    total_w = sum(weights.values())
    composite = sum(pillars[k] * (weights[k] / total_w) for k in pillars).dropna()
    score = float(composite.iloc[-1])
    prev_1w = float(composite.iloc[-6]) if len(composite) >= 6 else float(composite.iloc[0])
    delta_1w = round(score - prev_1w, 1)
    label, color = _regime_label_and_color(score)

    components = [
        {
            "name": k,
            "score": round(float(pillars[k].iloc[-1]), 1),
            "weight": int(round((weights[k] / total_w) * 100)),
        }
        for k in pillars
    ]

    return {
        "score_int": int(round(score)),
        "delta_1w": delta_1w,
        "label": label,
        "color": color,
        "components": components,
    }


def compute_cross_asset_and_anomalies(close_df: pd.DataFrame):
    cross_rows = []
    for name, tk, prefix, cat in CROSS_ASSET_UNIVERSE:
        if tk not in close_df.columns:
            continue
        s = clean_index(close_df[tk].dropna())
        if len(s) < 2:
            continue
        last_p = float(s.iloc[-1])
        p_5d = float(s.iloc[-6]) if len(s) >= 6 else float(s.iloc[0])
        p_21d = float(s.iloc[-22]) if len(s) >= 22 else float(s.iloc[0])
        ret_5d = ((last_p / p_5d) - 1.0) * 100.0
        ret_1m = ((last_p / p_21d) - 1.0) * 100.0
        cross_rows.append({
            "name": name,
            "ticker": tk,
            "category": cat,
            "price_str": _format_val(last_p, prefix, tk),
            "ret_5d": round(ret_5d, 2),
            "ret_1m": round(ret_1m, 2),
        })

    cross_rows.sort(key=lambda r: r["ret_5d"], reverse=True)

    anomalies = []
    seen_tickers = set()
    for name, tk, prefix, cat in ANOMALY_SCAN_UNIVERSE:
        if tk in seen_tickers or tk not in close_df.columns:
            continue
        seen_tickers.add(tk)
        s = clean_index(close_df[tk].dropna())
        if len(s) < 55:
            continue
        ret_5d = ((float(s.iloc[-1]) / float(s.iloc[-6])) - 1.0) * 100.0
        roll_5d = (s.pct_change(5).dropna() * 100.0).tail(65)
        std_5d = float(roll_5d.std())
        mean_5d = float(roll_5d.mean())
        if not np.isfinite(std_5d) or std_5d < 0.08:
            continue
        z_score = (ret_5d - mean_5d) / std_5d
        sma50 = float(s.rolling(50).mean().iloc[-1])
        vs_sma50 = ((float(s.iloc[-1]) / sma50) - 1.0) * 100.0
        if np.isfinite(z_score):
            anomalies.append({
                "name": name,
                "ticker": tk,
                "category": cat,
                "price_str": _format_val(float(s.iloc[-1]), prefix, tk),
                "ret_5d": round(ret_5d, 2),
                "z_score": round(z_score, 2),
                "abs_z": abs(z_score),
                "vs_sma50": round(vs_sma50, 1),
            })

    anomalies.sort(key=lambda a: a["abs_z"], reverse=True)
    return cross_rows, anomalies[:6]


def compute_macro_snapshot() -> dict:
    if not FRED_API_KEY:
        print("FRED_API_KEY tanımlı değil, makro bölümü yedek değerle geçiliyor.")
        return {
            "available": False,
            "cpi_yoy": "N/A",
            "fed_funds": "N/A",
            "real_rate": "N/A",
            "cpi_date": "-",
            "fed_date": "-",
        }
    try:
        cpi_raw = fetch_fred_series("CPIAUCSL", years_back=3)
        cpi_yoy = (cpi_raw.pct_change(12) * 100.0).dropna()
        fed = fetch_fred_series("FEDFUNDS", years_back=3)
        cpi_val = float(cpi_yoy.iloc[-1])
        fed_val = float(fed.iloc[-1])
        real_rate = round(fed_val - cpi_val, 2)
        return {
            "available": True,
            "cpi_yoy": f"{cpi_val:.2f}%",
            "fed_funds": f"{fed_val:.2f}%",
            "real_rate": f"{real_rate:+.2f}%",
            "cpi_date": cpi_yoy.index[-1].strftime("%b %Y"),
            "fed_date": fed.index[-1].strftime("%b %Y"),
        }
    except Exception as exc:
        print("FRED makro verisi alınamadı, yedek özet kullanılıyor:", exc)
        return {
            "available": False,
            "cpi_yoy": "N/A",
            "fed_funds": "N/A",
            "real_rate": "N/A",
            "cpi_date": "-",
            "fed_date": "-",
        }


def build_report_html(regime: dict, cross_rows: list, anomalies: list, macro: dict) -> str:
    now_utc = datetime.now(timezone.utc)
    issue_date = now_utc.strftime("%B %d, %Y")
    week_str = f"WK {now_utc.isocalendar()[1]}  •  {now_utc.strftime('%Y')}"

    comp_cards = ""
    for c in regime["components"]:
        sc = c["score"]
        _, c_col = _regime_label_and_color(sc)
        comp_cards += f"""
        <div class="comp-card">
          <div class="comp-top">
            <span class="comp-name">{h_esc(c["name"])}</span>
            <span class="comp-w">{c["weight"]}% WT</span>
          </div>
          <div class="comp-val" style="color:{c_col};">{sc:.0f}<span>/100</span></div>
          <div class="bar-bg"><div class="bar-fill" style="width:{min(100, max(0, sc))}%; background:{c_col};"></div></div>
        </div>"""

    anomaly_rows_html = ""
    for a in anomalies:
        is_pos = a["ret_5d"] >= 0
        col = GREEN if is_pos else RED
        sign = "+" if a["ret_5d"] > 0 else ""
        anomaly_rows_html += f"""
        <tr>
          <td><strong>{h_esc(a["name"])}</strong> <span class="muted">({h_esc(a["category"])})</span></td>
          <td class="mono">{h_esc(a["price_str"])}</td>
          <td class="mono" style="color:{col}; font-weight:700;">{sign}{a["ret_5d"]:.2f}%</td>
          <td class="mono" style="color:{GOLD}; font-weight:700;">{abs(a["z_score"]):.1f}σ</td>
          <td class="mono">{a["vs_sma50"]:+.1f}%</td>
        </tr>"""

    cross_rows_html = ""
    for r in cross_rows:
        col_5d = GREEN if r["ret_5d"] >= 0 else RED
        col_1m = GREEN if r["ret_1m"] >= 0 else RED
        s_5d = "+" if r["ret_5d"] > 0 else ""
        s_1m = "+" if r["ret_1m"] > 0 else ""
        cross_rows_html += f"""
        <tr>
          <td><strong>{h_esc(r["name"])}</strong></td>
          <td><span class="pill">{h_esc(r["category"])}</span></td>
          <td class="mono">{h_esc(r["price_str"])}</td>
          <td class="mono" style="color:{col_5d}; font-weight:700;">{s_5d}{r["ret_5d"]:.2f}%</td>
          <td class="mono" style="color:{col_1m}; font-weight:700;">{s_1m}{r["ret_1m"]:.2f}%</td>
        </tr>"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;600;700&family=Plus+Jakarta+Sans:wght@400;600;700;800&display=swap" rel="stylesheet" />
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      background: #060B14;
      background-image:
        radial-gradient(circle at 85% 8%, rgba(16, 185, 129, 0.16), transparent 42%),
        radial-gradient(circle at 12% 20%, rgba(56, 189, 248, 0.14), transparent 44%),
        linear-gradient(rgba(148, 163, 184, 0.04) 1px, transparent 1px),
        linear-gradient(90deg, rgba(148, 163, 184, 0.04) 1px, transparent 1px);
      background-size: 100% 100%, 100% 100%, 48px 48px, 48px 48px;
      color: #F8FAFC;
      font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
      padding: 36px 42px;
      line-height: 1.45;
    }}
    .mono {{ font-family: 'JetBrains Mono', monospace; }}
    .muted {{ color: #94A3B8; font-size: 12px; }}
    .header {{
      display: flex; justify-content: space-between; align-items: flex-end;
      padding-bottom: 20px; border-bottom: 1.5px solid rgba(148, 163, 184, 0.18);
      margin-bottom: 24px;
    }}
    .tag {{
      display: inline-block; font-family: 'JetBrains Mono', monospace;
      font-size: 12px; font-weight: 700; letter-spacing: 1.2px;
      color: #10B981; background: rgba(16, 185, 129, 0.14);
      border: 1px solid rgba(16, 185, 129, 0.4); padding: 5px 12px;
      border-radius: 999px; margin-bottom: 10px;
    }}
    h1 {{ font-size: 32px; font-weight: 800; letter-spacing: -0.8px; color: #FFFFFF; }}
    h1 span {{ color: #38BDF8; }}
    .sub {{ color: #94A3B8; font-size: 14px; margin-top: 4px; }}
    .h-right {{ text-align: right; font-family: 'JetBrains Mono', monospace; font-size: 12.5px; color: #94A3B8; }}
    .section {{
      background: rgba(13, 22, 38, 0.88);
      border: 1px solid rgba(148, 163, 184, 0.16);
      border-radius: 20px; padding: 22px 24px; margin-bottom: 20px;
      break-inside: avoid;
    }}
    .sec-title {{
      font-family: 'JetBrains Mono', monospace; font-size: 12.5px; font-weight: 700;
      letter-spacing: 1px; text-transform: uppercase; color: #38BDF8; margin-bottom: 14px;
    }}
    .regime-top {{
      display: flex; justify-content: space-between; align-items: center;
      gap: 16px; margin-bottom: 16px;
    }}
    .regime-score {{
      font-family: 'JetBrains Mono', monospace; font-size: 42px; font-weight: 700;
      color: {regime["color"]}; line-height: 1;
    }}
    .regime-score span {{ font-size: 20px; color: #64748B; }}
    .regime-label {{ font-size: 22px; font-weight: 800; color: {regime["color"]}; }}
    .macro-grid {{
      display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-bottom: 16px;
    }}
    .kpi-box {{
      background: rgba(6, 11, 20, 0.72);
      border: 1px solid rgba(148, 163, 184, 0.14);
      border-radius: 14px; padding: 12px 14px;
    }}
    .kpi-box .k {{ font-family: 'JetBrains Mono', monospace; font-size: 11px; color: #94A3B8; }}
    .kpi-box .v {{ font-family: 'JetBrains Mono', monospace; font-size: 20px; font-weight: 700; margin-top: 3px; }}
    .comp-grid {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 10px; }}
    .comp-card {{
      background: rgba(6, 11, 20, 0.65);
      border: 1px solid rgba(148, 163, 184, 0.14);
      border-radius: 12px; padding: 10px 12px;
    }}
    .comp-top {{ display: flex; justify-content: space-between; font-size: 11px; color: #94A3B8; margin-bottom: 4px; }}
    .comp-w {{ font-family: 'JetBrains Mono', monospace; color: #64748B; }}
    .comp-val {{ font-family: 'JetBrains Mono', monospace; font-size: 18px; font-weight: 700; margin-bottom: 6px; }}
    .comp-val span {{ font-size: 11px; color: #64748B; }}
    .bar-bg {{ height: 5px; border-radius: 999px; background: #1E293B; overflow: hidden; }}
    .bar-fill {{ height: 100%; border-radius: 999px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13.5px; }}
    th {{
      text-align: left; font-family: 'JetBrains Mono', monospace; font-size: 11px;
      color: #94A3B8; text-transform: uppercase; padding: 8px 10px;
      border-bottom: 1px solid rgba(148, 163, 184, 0.18);
    }}
    td {{ padding: 9px 10px; border-bottom: 1px solid rgba(148, 163, 184, 0.08); }}
    .pill {{
      font-family: 'JetBrains Mono', monospace; font-size: 11px; color: #CBD5E1;
      background: rgba(148, 163, 184, 0.1); padding: 3px 8px; border-radius: 6px;
    }}
    .footer {{
      display: flex; justify-content: space-between; font-family: 'JetBrains Mono', monospace;
      font-size: 11.5px; color: #64748B; padding-top: 8px;
    }}
  </style>
</head>
<body>
  <div class="header">
    <div>
      <div class="tag">DATATAPE RESEARCH  •  WEEKLY MARKET BRIEF</div>
      <h1>Weekly <span>Market</span> &amp; Quant Digest</h1>
      <div class="sub">Compiled from Yahoo Finance &amp; FRED macroeconomic series  •  @datatape.official</div>
    </div>
    <div class="h-right">
      <div>{h_esc(week_str)}</div>
      <div style="margin-top:4px; color:#F8FAFC; font-weight:700;">{h_esc(issue_date)}</div>
    </div>
  </div>

  <div class="section">
    <div class="sec-title">01  •  DataTape Market Regime Index &amp; US Macro Backdrop</div>
    <div class="regime-top">
      <div>
        <div style="font-size:12px; color:#94A3B8; font-weight:700; text-transform:uppercase;">Composite Regime Score</div>
        <div class="regime-label">{h_esc(regime["label"])}</div>
      </div>
      <div class="regime-score">{regime["score_int"]}<span>/100</span> <span style="font-size:14px; color:#94A3B8;">(1W {regime["delta_1w"]:+.1f})</span></div>
    </div>
    <div class="macro-grid">
      <div class="kpi-box">
        <div class="k">US CPI INFLATION (YoY)</div>
        <div class="v" style="color:{GOLD};">{h_esc(macro["cpi_yoy"])} <span class="muted">({h_esc(macro["cpi_date"])})</span></div>
      </div>
      <div class="kpi-box">
        <div class="k">FED FUNDS RATE</div>
        <div class="v" style="color:{BLUE};">{h_esc(macro["fed_funds"])} <span class="muted">({h_esc(macro["fed_date"])})</span></div>
      </div>
      <div class="kpi-box">
        <div class="k">IMPLIED REAL RATE</div>
        <div class="v" style="color:{GREEN};">{h_esc(macro["real_rate"])}</div>
      </div>
    </div>
    <div class="comp-grid">{comp_cards}</div>
  </div>

  <div class="section">
    <div class="sec-title">02  •  5-Day Statistical Anomaly Scan (Z-Score Outliers)</div>
    <table>
      <thead>
        <tr>
          <th>Asset</th>
          <th>Latest</th>
          <th>5D Move</th>
          <th>Z-Score</th>
          <th>Vs. 50-SMA</th>
        </tr>
      </thead>
      <tbody>{anomaly_rows_html}</tbody>
    </table>
  </div>

  <div class="section">
    <div class="sec-title">03  •  Cross-Asset Performance Matrix</div>
    <table>
      <thead>
        <tr>
          <th>Instrument</th>
          <th>Class</th>
          <th>Latest</th>
          <th>5D Return</th>
          <th>1M Return</th>
        </tr>
      </thead>
      <tbody>{cross_rows_html}</tbody>
    </table>
  </div>

  <div class="footer">
    <span>@datatape.official  •  weekly_report.pdf</span>
    <span>RESEARCH &amp; DATA ONLY  •  NOT FINANCIAL ADVICE</span>
  </div>
</body>
</html>"""


def generate_weekly_pdf(output_path: str = "weekly_report.pdf") -> str:
    from playwright.sync_api import sync_playwright

    all_tickers = sorted({tk for _, tk, _, _ in ANOMALY_SCAN_UNIVERSE} | {"DX-Y.NYB", "GC=F", "HG=F", "HYG", "TLT", "SPY", "^VIX"})
    close_df = _download_with_retry(all_tickers, period="15mo", retries=3)
    regime = compute_regime_data(close_df)
    cross_rows, anomalies = compute_cross_asset_and_anomalies(close_df)
    macro = compute_macro_snapshot()
    html_doc = build_report_html(regime, cross_rows, anomalies, macro)

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1240, "height": 1754}, device_scale_factor=1)
        page.set_content(html_doc, wait_until="load", timeout=45000)
        try:
            page.evaluate("document.fonts.ready", timeout=10000)
        except Exception as font_exc:
            print("Font beklemesi yedeğe düştü:", font_exc)
        page.pdf(
            path=output_path,
            format="A4",
            print_background=True,
            margin={"top": "10mm", "bottom": "10mm", "left": "10mm", "right": "10mm"},
        )
        browser.close()

    size_kb = os.path.getsize(output_path) / 1024.0 if os.path.exists(output_path) else 0.0
    print(f"Haftalık PDF rapor üretildi: {output_path} ({size_kb:.1f} KB)")
    return output_path


if __name__ == "__main__":
    generate_weekly_pdf("weekly_report.pdf")
