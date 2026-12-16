# NOROSHI / HerculesKabu10

Auditable next-session stock direction research pipeline for five US and five Japanese equities.

- Status: **healthy**
- Generated: **2026-12-16T19:25:40.503806Z**
- Expanding time-series validation accuracy: **49.1%**
- Persistence baseline: **49.8%**
- Live 90-day direction accuracy: **48.3%** (586 evaluated)
- Dashboard: <https://kg-ninja.github.io/HerculesKabu10/>

## Latest official forecast

| Ticker | Data as-of | Direction | Estimated return | Model confidence | Walk-forward | Baseline | Research signal |
|---|---:|---:|---:|---:|---:|---:|---:|
| 6758.T | 2026-12-16 | DOWN | -0.22% | 51.1% | 51.0% | 52.0% | HOLD |
| 6861.T | 2026-12-16 | DOWN | -0.13% | 54.6% | 54.0% | 48.5% | HOLD |
| 7203.T | 2026-12-16 | UP | +0.18% | 56.4% | 45.0% | 51.5% | HOLD |
| 8035.T | 2026-12-16 | DOWN | -0.27% | 53.8% | 50.0% | 47.0% | HOLD |
| 9984.T | 2026-12-16 | DOWN | -0.54% | 65.7% | 45.0% | 47.0% | HOLD |
| AAPL | 2026-12-15 | DOWN | -0.08% | 62.4% | 52.5% | 45.5% | SELL |
| GOOGL | 2026-12-15 | DOWN | -0.09% | 56.6% | 46.5% | 49.0% | HOLD |
| MSFT | 2026-12-15 | UP | +0.72% | 63.2% | 50.0% | 48.5% | BUY |
| NVDA | 2026-12-15 | DOWN | -0.42% | 52.4% | 46.5% | 54.5% | HOLD |
| TSLA | 2026-12-15 | UP | +0.12% | 50.6% | 50.5% | 54.0% | HOLD |

## Reliability policy

- Refresh OHLCV data before every forecast and reject stale downloaded data before it can overwrite cache.
- Exclude an unfinished same-day bar.
- Retrain deterministic LightGBM models on every run; legacy pickle files are ignored.
- Validate with expanding time-series splits and a one-session gap, against a persistence baseline.
- Archive predictions immutably and score them only after the next completed session is available.
- Treat `confidence` as a model class probability, not a historical hit rate.
- Exclude legacy stale-cache predictions from live accuracy.

This repository is research software. It does not provide investment advice, profit guarantees, or automatic trading.
