"""S&P500(約503銘柄)の直近終値時点のMACDおよび前日比・前々日比を計算し data.json に出力する。
GitHub Actions から米国市場の引け後に毎営業日実行する想定。
MACD = 12日EMA - 26日EMA、ヒストグラム = MACD - シグナル(9日EMA)。
"""
import io
import json
import math
import time
import datetime as dt
import urllib.request
from pathlib import Path

import pandas as pd
import yfinance as yf

EX_CACHE = Path("exchanges.json")  # 取引所コードのキャッシュ(初回のみ全件取得)
EX_NAME = {"NYQ": "NYSE", "NMS": "NASDAQ", "NGM": "NASDAQ", "NCM": "NASDAQ"}


def load_constituents(retries: int = 3) -> pd.DataFrame:
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (macd-screener)"})
    last_err = None
    for i in range(retries):
        try:
            html = urllib.request.urlopen(req, timeout=30).read().decode("utf-8")
            df = pd.read_html(io.StringIO(html))[0]
            df["yf"] = df["Symbol"].astype(str).str.replace(".", "-", regex=False)  # BRK.B -> BRK-B
            return df
        except Exception as e:
            last_err = e
            print(f"[WARN] Wikipedia取得リトライ ({i + 1}/{retries}): {e}")
            time.sleep(3 * (i + 1))
    raise SystemExit(f"構成銘柄の取得に失敗しました: {last_err}")


def download_prices(tickers: list[str], retries: int = 3) -> pd.DataFrame:
    last_err = None
    for i in range(retries):
        try:
            data = yf.download(
                tickers,
                period="1y",
                auto_adjust=True,
                progress=False,
                group_by="column",
                threads=True,
            )
            if data is None or data.empty or "Close" not in data:
                raise ValueError("Close列が取得できませんでした。")
            px = data["Close"]
            # 万が一1銘柄のみ取得された場合は DataFrame に揃える
            if isinstance(px, pd.Series):
                px = px.to_frame(name=tickers[0])
            return px
        except Exception as e:
            last_err = e
            print(f"[WARN] 株価ダウンロードリトライ ({i + 1}/{retries}): {e}")
            time.sleep(5 * (i + 1))
    raise SystemExit(f"株価データの取得に失敗しました: {last_err}")


def macd_metrics(close: pd.Series) -> tuple[float, float, float, int]:
    """直近MACD, 直近ヒストグラム, 前日ヒストグラム, クロス判定(1:GC, -1:DC, 0:なし)を返す。"""
    e12 = close.ewm(span=12, adjust=False).mean()
    e26 = close.ewm(span=26, adjust=False).mean()
    m = e12 - e26
    s = m.ewm(span=9, adjust=False).mean()
    h = m - s

    m_now = float(m.iloc[-1])
    h_now = float(h.iloc[-1])
    h_prev = float(h.iloc[-2])

    # ゴールデンクロス / デッドクロス判定
    if h_prev <= 0 and h_now > 0:
        cross = 1
    elif h_prev >= 0 and h_now < 0:
        cross = -1
    else:
        cross = 0

    return m_now, h_now, h_prev, cross


def main() -> None:
    cons = load_constituents()
    tickers = cons["yf"].tolist()

    # 取引所キャッシュの読み込み（UTF-8明示）
    if EX_CACHE.exists():
        try:
            ex = json.loads(EX_CACHE.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"[WARN] exchanges.json の読み込みに失敗したため再構築します: {e}")
            ex = {}
    else:
        ex = {}

    updated_ex = False
    for t in tickers:
        if t in ex and ex[t]:
            continue
        try:
            val = yf.Ticker(t).fast_info.get("exchange", "")
            ex[t] = val or ""
            updated_ex = True
        except Exception as e:
            print(f"[WARN] 取引所取得失敗 ({t}): {e}")
            ex[t] = ex.get(t, "")

    if updated_ex or not EX_CACHE.exists():
        EX_CACHE.write_text(json.dumps(ex, ensure_ascii=False, indent=0), encoding="utf-8")

    px = download_prices(tickers)

    rows = []
    skipped = 0
    for _, r in cons.iterrows():
        t = r["yf"]
        if t not in px.columns:
            skipped += 1
            continue
        s = px[t].dropna()
        if len(s) < 60:
            skipped += 1
            continue

        try:
            c_now = float(s.iloc[-1])
            c_prev = float(s.iloc[-2])
            c_prev2 = float(s.iloc[-3])
            m, h, h_prev, cross = macd_metrics(s)
        except Exception as e:
            print(f"[WARN] 計算スキップ ({t}): {e}")
            skipped += 1
            continue

        # ゼロ除算・NaN・無限大を除外（JSON破損防止）
        if c_prev == 0 or c_prev2 == 0 or not all(
            math.isfinite(v) for v in (c_now, c_prev, c_prev2, m, h, h_prev)
        ):
            skipped += 1
            continue

        # 前日比 (p) と 2営業日前比 (p2)
        p = round((c_now - c_prev) / c_prev * 100, 2)
        p2 = round((c_now - c_prev2) / c_prev2 * 100, 2)

        rows.append({
            "t": t,
            "n": str(r["Security"]),
            "s": str(r["GICS Sector"]),
            "e": EX_NAME.get(ex.get(t, ""), ex.get(t, "") or "不明"),
            "c": round(c_now, 2),
            "p": p,                # 前日比 (%)
            "p2": p2,              # 2営業日前比 (%) ※1日前の前日比にする場合は (c_prev - c_prev2) / c_prev2
            "m": round(m, 4),      # 当日MACD
            "h": round(h, 4),      # 当日ヒストグラム
            "hp": round(h_prev, 4),# 前日ヒストグラム
            "x": cross,            # 1: ゴールデンクロス, -1: デッドクロス, 0: なし
            "d": s.index[-1].strftime("%Y-%m-%d"),
        })

    # 取得失敗で大量欠損したデータで上書きしない
    if len(rows) < 450:
        raise SystemExit(
            f"取得できた銘柄が少なすぎます({len(rows)}件 / スキップ{skipped}件)。data.json は更新しません。"
        )

    out = {
        "updated": dt.datetime.now(dt.timezone.utc).isoformat(timespec="minutes"),
        "asof": max(r["d"] for r in rows),
        "count": len(rows),
        "rows": rows,
    }
    Path("data.json").write_text(
        json.dumps(out, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    print(f"{len(rows)}銘柄を出力しました(スキップ {skipped}件 / 基準日 {out['asof']})")


if __name__ == "__main__":
    main()
