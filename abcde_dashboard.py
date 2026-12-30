"""ABCDE Sentiment Dashboard (condensed Python port of ABCDE V4.1: Sniper and Daily setups).

Install:  pip install streamlit pandas numpy plotly yfinance pillow rapidocr-onnxruntime
Run:      streamlit run abcde_dashboard.py
"""
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

SYMBOLS = {"Gold futures (GC=F)": "GC=F", "Bitcoin (BTC-USD)": "BTC-USD", "EUR/USD": "EURUSD=X"}
AGG = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
# Entry timeframe -> (download interval, download period, entry rule, zone rule, bias rule)
FRAMES = {
    "15m": ("15m", "60d", "15min", "4h", "1D"),
    "30m": ("30m", "60d", "30min", "4h", "1D"),
    "1H": ("1h", "700d", "1h", "4h", "1D"),
    "4H": ("1h", "700d", "4h", "1D", "W-MON"),
    "1D": ("1d", "10y", "1D", "W-MON", "MS"),
}
STEP = {"15min": pd.DateOffset(minutes=15), "30min": pd.DateOffset(minutes=30), "1h": pd.DateOffset(hours=1),
        "4h": pd.DateOffset(hours=4), "1D": pd.DateOffset(days=1), "W-MON": pd.DateOffset(weeks=1),
        "MS": pd.DateOffset(months=1)}
NAMES = {"15min": "15m", "30min": "30m", "1h": "1H", "4h": "4H", "1D": "Daily", "W-MON": "Weekly", "MS": "Monthly"}


# ───── Data ─────
def clean(df):
    df.index = pd.to_datetime(df.index, utc=True)
    return df[list(AGG)].astype(float).dropna().sort_index()


@st.cache_data(ttl=300)
def download(ticker, interval, period):
    import yfinance as yf
    df = yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [c.lower() for c in df.columns]
    return clean(df).iloc[:-1]  # drop the candle that is still forming


def read_csv(file):
    """Accepts candle files, including MT5 history exports."""
    df = pd.read_csv(file, sep=None, engine="python")
    df.columns = [c.strip("<> ").lower() for c in df.columns]
    if "date" in df and "time" in df:
        df["time"] = df["date"].astype(str) + " " + df["time"].astype(str)
    elif "date" in df:
        df["time"] = df["date"]
    if "volume" not in df or ("tickvol" in df and df["volume"].sum() == 0):
        df["volume"] = df.get("tickvol", 0)
    return clean(df.set_index("time"))


def base_step(df):
    return df.index.to_series().diff().median()


def resample(df, rule, step):
    """Build candles for `rule` from finer ones, keeping closed candles only."""
    out = df.resample(rule, closed="left", label="left").agg(AGG).dropna()
    return out[out.index + STEP[rule] <= df.index[-1] + step]


# ───── Indicators ─────
def rma(s, n=14):
    return s.ewm(alpha=1 / n, adjust=False).mean()


def atr(df):
    prev = df.close.shift()
    tr = pd.concat([df.high - df.low, (df.high - prev).abs(), (df.low - prev).abs()], axis=1).max(axis=1)
    return rma(tr)


# ───── Structure engine ─────
def structure(df, n=3, disp=0.8):
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    a, t = atr(df).to_numpy(), df.index
    s = dict(trend=0, sh=np.nan, sl=np.nan, atr=a[-1], up=None, down=None, demand=None,
             supply=None, sweep_lo=np.nan, sweep_hi=np.nan, bull_fvg=None, bear_fvg=None, pivots=[])
    sh_used = sl_used = False

    def pivot(price, kind):
        p = s["pivots"]
        if p and p[-1][1] == kind:
            if kind * (price - p[-1][0]) > 0:
                p[-1] = (price, kind)
        else:
            p.append((price, kind))
        del p[:-4]

    for i in range(2 * n, len(df)):
        j = i - n
        if h[j] == h[j - n:i + 1].max():
            s["sh"], sh_used = h[j], False
            pivot(h[j], 1)
        if l[j] == l[j - n:i + 1].min():
            s["sl"], sl_used = l[j], False
            pivot(l[j], -1)
        if l[i] < s["sl"] < c[i]:
            s["sweep_lo"] = l[i]
        if h[i] > s["sh"] > c[i]:
            s["sweep_hi"] = h[i]
        if s["demand"] and c[i] < s["demand"][1]:
            s["demand"] = None
        if s["supply"] and c[i] > s["supply"][0]:
            s["supply"] = None
        strong = max(abs(c[k] - o[k]) for k in (i, i - 1, i - 2)) > a[i] * disp
        closed_at = t[i] + (t[i] - t[i - 1])
        for side, broke in ((1, c[i] > s["sh"] and not sh_used), (-1, c[i] < s["sl"] and not sl_used)):
            if not broke:
                continue
            s["trend"] = side
            s["up" if side == 1 else "down"] = closed_at
            sh_used, sl_used = sh_used or side == 1, sl_used or side == -1
            if strong:
                for k in range(i - 1, max(i - 21, -1), -1):
                    if side * (c[k] - o[k]) < 0:
                        s["demand" if side == 1 else "supply"] = (h[k], l[k], closed_at)
                        break
        # Fair value gaps
        if s["bull_fvg"] and l[i] <= s["bull_fvg"][1]:
            s["bull_fvg"] = None
        if s["bear_fvg"] and h[i] >= s["bear_fvg"][0]:
            s["bear_fvg"] = None
        if abs(c[i - 1] - o[i - 1]) > a[i] * disp:
            if l[i] > h[i - 2]:
                s["bull_fvg"] = (l[i], h[i - 2])
            if h[i] < l[i - 2]:
                s["bear_fvg"] = (l[i - 2], h[i])
    return s


# ───── Sentiment ─────
def sentiment(df, d, h4, h1, names):
    c = df.close
    fast, slow = c.ewm(span=50).mean().iloc[-1], c.ewm(span=200).mean().iloc[-1]
    move = c.diff()
    rsi = (100 - 100 / (1 + rma(move.clip(lower=0)) / rma((-move).clip(lower=0)))).iloc[-1]
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    hist = (macd - macd.ewm(span=9, adjust=False).mean()).iloc[-1]
    up, dn = df.high.diff(), -df.low.diff()
    plus = rma(up.where((up > dn) & (up > 0), 0.0)) / atr(df)
    minus = rma(dn.where((dn > up) & (dn > 0), 0.0)) / atr(df)
    adx = rma(100 * (plus - minus).abs() / (plus + minus)).iloc[-1] * 1
    last = df.tail(20)
    up_vol = last.volume[last.close > last.open].sum()
    dn_vol = last.volume[last.close < last.open].sum()
    price = c.iloc[-1]
    factors = {
        f"{names[0]} trend": (d["trend"], 20),
        f"{names[1]} trend": (h4["trend"], 20),
        f"{names[2]} trend": (h1["trend"], 15),
        "EMA 50/200": (1 if price > fast > slow else -1 if price < fast < slow else 0, 15),
        "RSI": (1 if rsi > 55 else -1 if rsi < 45 else 0, 10),
        "MACD": (int(np.sign(hist)), 10),
        "DMI": (int(np.sign(plus.iloc[-1] - minus.iloc[-1])) if adx > 20 else 0, 5),
        "Volume": (1 if up_vol > dn_vol * 1.2 else -1 if dn_vol > up_vol * 1.2 else 0, 5),
    }
    return sum(v * w for v, w in factors.values()), factors


# ───── Entry setup (d = bias, h4 = zone, h1 = entry timeframe) ─────
def setup(df, d, h4, h1, min_score, min_rr, need_shift=True):
    side = d["trend"] if d["trend"] == h4["trend"] else 0
    zone = h4["demand"] if side == 1 else h4["supply"] if side == -1 else None
    if not zone:
        return None
    top, bot, born = zone
    entry, confluence = (top + bot) / 2, False
    fvg = "bull_fvg" if side == 1 else "bear_fvg"
    for area in (h1[fvg], h1["demand" if side == 1 else "supply"], h4[fvg]):
        if area and min(top, area[0]) > max(bot, area[1]):
            entry, confluence = (min(top, area[0]) + max(bot, area[1])) / 2, True
            break
    a = h4["atr"]
    sweep = h4["sweep_lo" if side == 1 else "sweep_hi"]
    swept = bool(bot - a <= sweep <= top) if side == 1 else bool(bot <= sweep <= top + a)
    edge = bot if side == 1 else top
    if swept:
        edge = min(edge, sweep) if side == 1 else max(edge, sweep)
    stop = edge - side * a * 0.25
    risk = abs(entry - stop)

    targets = [entry + side * risk * r for r in (1.5, 2.5, 3.5)]
    p = h4["pivots"]
    if len(p) == 4 and p[3][1] == -side:
        b, c, dd = p[1][0], p[2][0], p[3][0]
        bc = abs(c - b)
        if side * (dd - b) > 0 and side * (c - b) > 0 and side * (dd + side * bc - entry) > 0:
            targets = [dd + side * bc * r for r in (1, 1.272, 1.618)]
            if side * (targets[0] - entry) < risk:
                targets[0] = entry + side * risk * 1.5

    after = df[df.index >= born]
    hits = after[after.low <= top] if side == 1 else after[after.high >= bot]
    touch = hits.index[0] if len(hits) else None
    broke = h1["up" if side == 1 else "down"]
    shift = bool(touch is not None and broke is not None and broke > touch and h1["trend"] == side)
    fresh = touch is None or len(df[df.index >= touch]) <= 24
    mid = (h4["sh"] + h4["sl"]) / 2
    score = 25 + 20 + 15 * confluence + 10 * (side * (mid - entry) > 0) + 10 * swept + 10 * shift + 10 * fresh

    last, prev = df.iloc[-1], df.iloc[-2]
    candle = (last.close > last.open and last.close > prev.high) if side == 1 else (
        last.close < last.open and last.close < prev.low)
    rr = side * (targets[1] - last.close) / (side * (last.close - stop)) if side * (last.close - stop) > 0 else 0
    other = h4["supply" if side == 1 else "demand"]
    blocked = False
    if other:
        level = other[1] if side == 1 else other[0]
        blocked = 0 < side * (level - last.close) < side * (last.close - stop) * min_rr
    signal = bool((shift if need_shift else touch is not None) and fresh and candle and score >= min_score and rr >= min_rr and not blocked)
    if signal:
        entry = last.close
    return dict(side=side, entry=entry, stop=stop, targets=targets, score=int(score), zone=zone,
                signal=signal, invalid=side * (last.close - stop) <= 0)


# ───── Daily setup (V4.1: 4H trend with a 1H-style zone on the entry timeframe) ─────
def daily_setup(df, d, h4, h1, min_rr):
    trend = h4["trend"]
    plan = setup(df, dict(trend=trend), dict(h1, trend=trend), h1, 0, min_rr, need_shift=False)
    if plan and d["trend"] != plan["side"]:
        plan["score"] -= 25  # no points when the higher bias disagrees
    return plan


def show_daily(plan):
    st.subheader("Daily setup")
    if not plan or plan["invalid"]:
        st.write("No live zone in the direction of the middle timeframe trend. Wait.")
        return
    word = "BUY" if plan["side"] == 1 else "SELL"
    st.write(f"{word} {'signal' if plan['signal'] else 'plan, waiting for a signal'}. Score {plan['score']} / 100.")
    rows = [("Entry", plan["entry"]), ("Stop", plan["stop"])]
    rows += [(f"TP{i}", v) for i, v in enumerate(plan["targets"], 1)]
    st.table(pd.DataFrame([(n, f"{v:,.5g}") for n, v in rows], columns=["Level", "Price"]).set_index("Level"))


# ───── Chart image analysis (rule-based, no AI) ─────
def read_candles(image):
    """Find green and red candles in a screenshot. Returns pixel rows, left to right.

    Buttons, icons, price tags and text that share the candle colours are thrown away:
    a real candle has the normal candle width and sits close to the candles next to it.
    """
    rgb = np.asarray(image.convert("RGB")).astype(int)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    found = []
    for colour, mask in ((1, (g - r > 60) & (g > 100)), (-1, (r - g > 80) & (r - b > 60) & (r > 150))):
        # keep vertical strokes only, which removes thin horizontal price lines
        core = mask[:-2] & mask[1:-1] & mask[2:]
        tall = np.zeros_like(mask)
        for k in range(3):
            tall[k:k + len(core)] |= core
        cols = np.flatnonzero(tall.any(axis=0))
        if not len(cols):
            continue
        for run in np.split(cols, np.flatnonzero(np.diff(cols) > 1) + 1):
            block = tall[:, run]
            rows = np.flatnonzero(block.any(axis=1))
            # split the column into separate pieces, so a button above a candle is not joined to it
            for seg in np.split(rows, np.flatnonzero(np.diff(rows) > 2) + 1):
                part = block[seg[0]:seg[-1] + 1]
                body = np.flatnonzero(part.sum(axis=1) >= max(1, 0.7 * len(run))) + seg[0]
                if len(body) and seg[-1] - seg[0] >= 2:
                    found.append((run[0], len(run), colour, seg[0], seg[-1], body[0], body[-1]))
    if not found:
        return []
    width = np.median([f[1] for f in found])
    found = sorted(f for f in found if 0.6 * width <= f[1] <= 2.5 * width)
    # drop pieces that sit far away from their neighbours (icons, buttons, labels)
    for _ in range(3):
        if len(found) < 10:
            break
        x = np.array([f[0] for f in found], float)
        mid = np.array([(f[3] + f[4]) / 2 for f in found], float)
        size = np.array([f[4] - f[3] for f in found], float)
        reach = 12 * max(width, 2)
        gap = np.empty(len(found))
        for i in range(len(found)):
            near = (np.abs(x - x[i]) <= reach) & (np.arange(len(found)) != i)
            gap[i] = abs(mid[i] - np.median(mid[near])) if near.sum() >= 3 else np.inf
        limit = max(4 * np.median(gap[np.isfinite(gap)]), 3 * np.median(size), 10)
        keep = gap <= limit
        if keep.all():
            break
        found = [f for f, k in zip(found, keep) if k]
    return found


def to_prices(candles, highest, lowest):
    top, bottom = min(c[3] for c in candles), max(c[4] for c in candles)
    price = lambda y: highest - (y - top) / (bottom - top) * (highest - lowest)
    rows = [dict(open=price(b1 if col == 1 else b0), high=price(hi), low=price(lo),
                 close=price(b0 if col == 1 else b1), volume=0.0)
            for _, _, col, hi, lo, b0, b1 in candles]
    return pd.DataFrame(rows, index=pd.date_range("2000-01-01", periods=len(rows), freq="1h", tz="UTC"))


def find_chart(image):
    """Return the box of the chart area: the biggest block of plain background."""
    rgb = np.asarray(image.convert("RGB")).astype(int) // 8
    codes = rgb[..., 0] * 1024 + rgb[..., 1] * 32 + rgb[..., 2]
    values, counts = np.unique(codes, return_counts=True)
    plain = codes == values[counts.argmax()]

    def longest(flags):
        edges = np.flatnonzero(np.diff(np.r_[0, flags.astype(int), 0]))
        if not len(edges):
            return 0, len(flags)
        runs = edges.reshape(-1, 2)
        return tuple(runs[np.argmax(runs[:, 1] - runs[:, 0])])

    top, bottom = longest(plain.mean(axis=1) > 0.4)
    left, right = longest(plain[top:bottom].mean(axis=0) > 0.5)
    top += (bottom - top) // 10  # skip the symbol name and Buy/Sell buttons
    return int(left), int(top), int(right), int(bottom)


# ───── Reading the price scale (so you don't type the high and low) ─────
@st.cache_resource
def ocr_engine():
    try:
        from rapidocr_onnxruntime import RapidOCR
        return RapidOCR()
    except Exception:
        return None


def read_numbers(image):
    """Every number written on the picture, with its centre point."""
    engine = ocr_engine()
    if engine is None:
        return None
    result, _ = engine(np.asarray(image.convert("RGB")))
    out = []
    for box, text, _conf in result or []:
        t = text.replace(",", "").replace(" ", "").replace("\u2212", "-").upper()
        m = re.fullmatch(r"-?\d+(\.\d+)?([KM])?", t)
        if not m:
            continue
        value = float(t.rstrip("KM")) * {"K": 1e3, "M": 1e6}.get(m.group(2), 1)
        xs, ys = [p[0] for p in box], [p[1] for p in box]
        out.append((float(np.mean(xs)), float(np.mean(ys)), value))
    return out


def price_scale(image):
    """Fit price = a * row + b from the labels on the right-hand price axis."""
    nums = read_numbers(image)
    if not nums:
        return None
    w = image.size[0]
    nums = [n for n in nums if n[0] > w * 0.55]  # the price axis sits on the right
    best = None
    for i in range(len(nums)):
        for j in range(i + 1, len(nums)):
            (_, y1, p1), (_, y2, p2) = nums[i], nums[j]
            if abs(y2 - y1) < 10 or p1 == p2:
                continue
            a = (p2 - p1) / (y2 - y1)
            if a >= 0:  # higher on screen must mean higher price
                continue
            b = p1 - a * y1
            tol = abs(a) * 4  # within 4 pixels
            inl = [n for n in nums if abs(a * n[1] + b - n[2]) <= tol]
            if best is None or len(inl) > len(best):
                best = inl
    if not best or len(best) < 3:
        return None
    a, b = np.polyfit([n[1] for n in best], [n[2] for n in best], 1)
    return a, b, len(best)


def auto_high_low(image, candles, y_offset):
    """Highest and lowest wick prices, read from the price axis of the full screenshot."""
    scale = price_scale(image)
    if scale is None:
        return None
    a, b, _ = scale
    top = min(c[3] for c in candles) + y_offset
    bottom = max(c[4] for c in candles) + y_offset
    return a * top + b, a * bottom + b


def candle_box(image):
    """Chart area = the box around the candles found on the whole picture."""
    candles = read_candles(image)
    if len(candles) < 10:
        return None
    w, h = image.size
    x0 = min(c[0] for c in candles)
    x1 = max(c[0] + c[1] for c in candles)
    y0 = min(c[3] for c in candles)
    y1 = max(c[4] for c in candles)
    pad = 6
    return int(max(0, x0 - pad)), int(max(0, y0 - pad)), int(min(w, x1 + pad)), int(min(h, y1 + pad))


def image_panel(frame, account, risk_pct, contract, min_score, min_rr):
    from PIL import Image
    shot = st.file_uploader("Upload a chart screenshot", type=["png", "jpg", "jpeg", "webp"])
    if not shot:
        st.info("Use a clear chart with green and red candles, at least 40 of them, and no indicators on top.")
        return
    image = Image.open(shot)
    w, h = image.size
    x0, y0, x1, y1 = candle_box(image) or find_chart(image)
    with st.expander("Chart area found wrongly? Trim it yourself"):
        manual = st.checkbox("Use my own trim")
        left, right = st.slider("Keep from left to right (%)", 0, 100, (x0 * 100 // w, x1 * 100 // w))
        top, bottom = st.slider("Keep from top to bottom (%)", 0, 100, (y0 * 100 // h, y1 * 100 // h))
    if manual:
        x0, y0, x1, y1 = w * left // 100, h * top // 100, w * right // 100, h * bottom // 100
    if x1 - x0 < 100 or y1 - y0 < 80:
        st.warning("The chart area is too small. Trim it yourself or upload a larger screenshot.")
        return
    crop = image.crop((x0, y0, x1, y1))
    st.image(crop, caption="Chart area being read")
    candles = read_candles(crop)
    if len(candles) < 40:
        st.warning(f"Only {len(candles)} candles found. Zoom so more candles are clearly separated.")
        return

    # Read the highest and lowest wick prices from the price axis by itself
    found = auto_high_low(image, candles, y0)
    if found:
        st.success(f"Read from the price scale: highest {found[0]:,.2f}, lowest {found[1]:,.2f}. "
                   "Change them below only if they look wrong.")
    elif ocr_engine() is None:
        st.warning("Automatic price reading is off. Run  pip install rapidocr-onnxruntime  and restart, "
                   "or type the two prices below.")
    else:
        st.warning("Could not read the price scale. Keep the right-hand price axis in the screenshot, "
                   "or type the two prices below.")
    auto_hi, auto_lo = found or (0.0, 0.0)

    names = {"15m": ["Daily", "4H", "15m"], "30m": ["Daily", "4H", "30m"], "1H": ["Daily", "4H", "1H"],
             "4H": ["Weekly", "Daily", "4H"], "1D": ["Monthly", "Weekly", "Daily"]}[frame]
    choice = {"Auto (from picture)": None, "Bullish": 1, "Bearish": -1}
    key = f"{shot.name}-{shot.size}-{x0}-{y0}-{x1}-{y1}"  # new picture -> new prefilled prices
    with st.form("options"):
        a, b = st.columns(2)
        highest = a.number_input("Highest price on the candles", 0.0, value=float(round(auto_hi, 2)),
                                 format="%.2f", key="hi" + key,
                                 help="Filled in from the price axis. In TradingView, the H of the tallest wick.")
        lowest = b.number_input("Lowest price on the candles", 0.0, value=float(round(auto_lo, 2)),
                                format="%.2f", key="lo" + key,
                                help="Filled in from the price axis. In TradingView, the L of the lowest wick.")
        bias = choice[a.selectbox(f"{names[0]} trend", list(choice))]
        zone = choice[b.selectbox(f"{names[1]} trend", list(choice))]
        clicked = st.form_submit_button("Analyze chart", type="primary")
    if not clicked:
        st.info("Press Analyze chart to get the setup." if found else
                "Fill in the two prices, then press Analyze chart.")
        return
    if highest <= lowest:
        st.error("The highest price must be bigger than the lowest.")
        return

    df = to_prices(candles, highest, lowest)
    entry_s = structure(df)
    # "Auto" reads the wider trend from the same picture by joining every 4 candles
    wide = structure(df.resample("4h").agg(AGG).dropna())["trend"] or entry_s["trend"]
    auto = bias is None or zone is None
    bias_s = dict(entry_s, trend=wide if bias is None else bias)
    zone_s = dict(entry_s, trend=wide if zone is None else zone)
    score, factors = sentiment(df, bias_s, zone_s, entry_s, names)
    factors.pop("Volume")
    plan = setup(df, bias_s, zone_s, entry_s, min_score, min_rr)

    if plan and not plan["invalid"] and plan["side"] * score >= 25:
        word = "BUY" if plan["side"] == 1 else "SELL"
        title = f"Confirmed {word} entry" if plan["signal"] else f"{word} setup: wait for price to confirm"
    elif score:
        # No zone-based setup: show reference levels from the latest swing, clearly marked
        side, price = 1 if score > 0 else -1, df.close.iloc[-1]
        swing = df.low.tail(20).min() if side == 1 else df.high.tail(20).max()
        stop = swing - side * entry_s["atr"] * 0.25
        risk = abs(price - stop)
        plan = dict(side=side, entry=price, stop=stop, zone=None, invalid=False,
                    targets=[price + side * risk * r for r in (1.5, 2.5, 3.5)])
        title = f"Not confirmed by your rules. {'BUY' if side == 1 else 'SELL'} levels are for reference only"
    else:
        plan, title = None, "Neutral. No setup, wait."

    st.metric(f"Sentiment from {len(df)} candles", f"{score:+d} / 100")
    st.subheader(title)
    if auto:
        st.caption(f"Auto trends come from this picture only, not real {names[0]} and {names[1]} charts.")

    fig = go.Figure(go.Candlestick(x=list(range(len(df))), open=df.open, high=df.high, low=df.low, close=df.close,
                                   increasing_line_color="#089981", decreasing_line_color="#F23645"))
    if plan and not plan["invalid"]:
        if plan["zone"]:
            fig.add_hrect(y0=plan["zone"][1], y1=plan["zone"][0], fillcolor="#2962FF", opacity=0.2, line_width=0)
        levels = [("Entry", plan["entry"], "#2962FF"), ("Stop", plan["stop"], "#F23645")]
        levels += [(f"TP{i}", v, "#089981") for i, v in enumerate(plan["targets"], 1)]
        for label, value, color in levels:
            fig.add_hline(y=value, line_color=color, annotation_text=f"{label} {value:,.5g}")
    fig.update_layout(height=520, xaxis_rangeslider_visible=False, showlegend=False, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig)

    left_col, right_col = st.columns(2)
    left_col.subheader("What drives the score")
    left_col.table(pd.DataFrame(
        [(k, "Bullish" if v > 0 else "Bearish" if v < 0 else "Flat", v * w) for k, (v, w) in factors.items()],
        columns=["Factor", "Reading", "Points"]).set_index("Factor"))
    right_col.subheader("Entry setup")
    if plan and not plan["invalid"]:
        lots = account * risk_pct / 100 / (abs(plan["entry"] - plan["stop"]) * contract)
        rows = [("Direction", "Buy" if plan["side"] == 1 else "Sell")]
        rows += [(n, f"{v:,.5g}") for n, v, _ in levels] + [("Lot size estimate", f"{lots:.3f}")]
        right_col.table(pd.DataFrame(rows, columns=["Level", "Value"]).set_index("Level"))
    else:
        right_col.write("No levels while the reading is neutral.")
    show_daily(daily_setup(df, bias_s, zone_s, entry_s, min_rr))
    st.caption("Prices are estimated from pixels, so compare these candles with your chart. "
               "Volume is not read. Not financial advice.")


# ───── Screen ─────
def main():
    st.set_page_config(page_title="ABCDE Sentiment Dashboard", layout="wide")
    st.title("ABCDE sentiment dashboard")
    with st.sidebar:
        name = st.selectbox("Market", list(SYMBOLS))
        frame = st.selectbox("Entry timeframe", list(FRAMES), index=2)
        file = st.file_uploader("Or upload candles (CSV, same or lower timeframe)", type="csv")
        account = st.number_input("Account size (USD)", 10.0, value=1000.0)
        risk_pct = st.slider("Risk per trade %", 0.1, 5.0, 1.0, 0.1)
        contract = st.number_input("Units per 1 lot (gold 100, BTC usually 1, forex 100000)", 1.0, value=100.0)
        min_score = st.slider("Minimum setup score", 50, 100, 80, 5)
        min_rr = st.slider("Minimum reward to risk", 1.0, 5.0, 2.0, 0.5)
        if st.button("Refresh data"):
            st.cache_data.clear()
    image_tab, data_tab = st.tabs(["Upload chart image", "Market data"])
    with image_tab:
        image_panel(frame, account, risk_pct, contract, min_score, min_rr)
    with data_tab:
        data_panel(name, frame, file, account, risk_pct, contract, min_score, min_rr)


def data_panel(name, frame, file, account, risk_pct, contract, min_score, min_rr):
    interval, period, entry_rule, zone_rule, bias_rule = FRAMES[frame]
    names = [NAMES[bias_rule], NAMES[zone_rule], NAMES[entry_rule]]
    try:
        raw = read_csv(file) if file else download(SYMBOLS[name], interval, period)
        step = base_step(raw)
        if entry_rule == "1D" and step > pd.Timedelta(days=1):
            raise ValueError("the candles are higher than Daily")
        if entry_rule != "1D" and step > pd.Timedelta(entry_rule):
            raise ValueError(f"the candles are higher than {frame}. Choose a higher timeframe")
        df = resample(raw, entry_rule, step)
        daily, four = resample(raw, bias_rule, step), resample(raw, zone_rule, step)
    except Exception as err:
        st.error(f"Could not load data: {err}.")
        return
    if len(daily) < 30 or len(four) < 30 or len(df) < 250:
        st.warning(f"Not enough history for {frame}. Load a longer file.")
        return

    d, h4, h1 = structure(daily), structure(four), structure(df)
    score, factors = sentiment(df, d, h4, h1, names)
    plan = setup(df, d, h4, h1, min_score, min_rr)
    st.caption(f"Bias {names[0]}, zone {names[1]}, entry {names[2]}")
    mood = ("Strongly bullish" if score >= 60 else "Bullish" if score >= 25 else
            "Strongly bearish" if score <= -60 else "Bearish" if score <= -25 else "Neutral")

    if not plan or plan["invalid"]:
        verdict = "No valid setup. Wait."
    elif plan["side"] * score <= -25:
        verdict = "Conflict: sentiment is against the setup. Avoid."
    elif plan["side"] * score < 25:
        verdict = "Mixed sentiment. Wait."
    else:
        word = "BUY" if plan["side"] == 1 else "SELL"
        verdict = f"Confirmed {word} entry" if plan["signal"] else f"{word} plan: wait for the {names[2]} signal"

    a, b, c = st.columns(3)
    a.metric("Last closed price", f"{df.close.iloc[-1]:,.5g}")
    b.metric(f"Sentiment: {mood}", f"{score:+d} / 100")
    c.metric("Setup score", f"{plan['score']} / 100" if plan else "-")
    st.subheader(verdict)
    st.caption(f"Data up to {df.index[-1]:%d %b %Y %H:%M} UTC (candle open time)")

    view = df.tail(200)
    fig = go.Figure(go.Candlestick(x=view.index, open=view.open, high=view.high, low=view.low, close=view.close,
                                   increasing_line_color="#089981", decreasing_line_color="#F23645"))
    if plan and not plan["invalid"]:
        fig.add_hrect(y0=plan["zone"][1], y1=plan["zone"][0], fillcolor="#2962FF", opacity=0.15, line_width=0)
        levels = [("Entry", plan["entry"], "#2962FF"), ("Stop", plan["stop"], "#F23645")]
        levels += [(f"TP{i}", v, "#089981") for i, v in enumerate(plan["targets"], 1)]
        for label, value, color in levels:
            fig.add_hline(y=value, line_color=color, annotation_text=f"{label} {value:,.5g}")
    fig.update_layout(height=520, xaxis_rangeslider_visible=False, showlegend=False, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig)

    left, right = st.columns(2)
    left.subheader("What drives the score")
    left.table(pd.DataFrame(
        [(k, "Bullish" if v > 0 else "Bearish" if v < 0 else "Flat", v * w) for k, (v, w) in factors.items()],
        columns=["Factor", "Reading", "Points"]).set_index("Factor"))
    right.subheader("Entry setup")
    if plan and not plan["invalid"]:
        dist = abs(plan["entry"] - plan["stop"])
        rows = [("Direction", "Buy" if plan["side"] == 1 else "Sell"), ("Entry", f"{plan['entry']:,.5g}"),
                ("Stop", f"{plan['stop']:,.5g}")]
        rows += [(f"TP{i}", f"{v:,.5g}") for i, v in enumerate(plan["targets"], 1)]
        rows.append(("Lot size estimate", f"{account * risk_pct / 100 / (dist * contract):.3f}"))
        right.table(pd.DataFrame(rows, columns=["Level", "Value"]).set_index("Level"))
    else:
        right.write(f"{names[0]} and {names[1]} trends must agree and have a live zone before levels appear.")
    show_daily(daily_setup(df, d, h4, h1, min_rr))
    st.caption("Rule-based reading of price and volume, not financial advice. Test on a demo account first.")


if __name__ == "__main__":
    main()