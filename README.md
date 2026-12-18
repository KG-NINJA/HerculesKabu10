# NOROSHI / HerculesKabu10

Auditable next-session stock direction research pipeline for five US and five Japanese equities.

- Status: **healthy**
- Generated: **2026-12-18T15:43:40.978569Z**
- Expanding time-series validation accuracy: **50.0%**
- Persistence baseline: **49.8%**
- Live 90-day direction accuracy: **48.3%** (586 evaluated)
- Dashboard: <https://kg-ninja.github.io/HerculesKabu10/>

## Latest official forecast

| Ticker | Data as-of | Direction | Estimated return | Model confidence | Walk-forward | Baseline | Research signal |
|---|---:|---:|---:|---:|---:|---:|---:|
| 6758.T | 2026-12-18 | UP | +0.16% | 55.7% | 53.5% | 51.5% | HOLD |
| 6861.T | 2026-12-18 | UP | +0.72% | 74.1% | 56.5% | 48.0% | BUY |
| 7203.T | 2026-12-18 | UP | +0.31% | 58.1% | 46.0% | 52.0% | HOLD |
| 8035.T | 2026-12-18 | UP | +0.42% | 53.6% | 49.5% | 48.0% | HOLD |
| 9984.T | 2026-12-18 | DOWN | -0.75% | 59.7% | 47.0% | 47.5% | HOLD |
| AAPL | 2026-12-17 | UP | +0.15% | 54.1% | 51.0% | 45.5% | HOLD |
| GOOGL | 2026-12-17 | DOWN | -0.06% | 53.7% | 51.0% | 48.5% | HOLD |
| MSFT | 2026-12-17 | DOWN | -0.13% | 50.8% | 49.5% | 48.0% | HOLD |
| NVDA | 2026-12-17 | DOWN | -1.45% | 60.7% | 47.0% | 55.0% | HOLD |
| TSLA | 2026-12-17 | DOWN | -0.78% | 63.5% | 49.5% | 54.0% | HOLD |

## Reliability policy

- Refresh OHLCV data before every forecast and reject stale downloaded data before it can overwrite cache.
- Exclude an unfinished same-day bar.
- Retrain deterministic LightGBM models on every run; legacy pickle files are ignored.
- Validate with expanding time-series splits and a one-session gap, against a persistence baseline.
- Archive predictions immutably and score them only after the next completed session is available.
- Treat `confidence` as a model class probability, not a historical hit rate.
- Exclude legacy stale-cache predictions from live accuracy.

This repository is research software. It does not provide investment advice, profit guarantees, or automatic trading.
