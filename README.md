# NOROSHI / HerculesKabu10

Auditable next-session stock direction research pipeline for five US and five Japanese equities.

- Status: **healthy**
- Generated: **2026-12-10T00:00:51.365774Z**
- Expanding time-series validation accuracy: **49.2%**
- Persistence baseline: **49.5%**
- Live 90-day direction accuracy: **48.4%** (583 evaluated)
- Dashboard: <https://kg-ninja.github.io/HerculesKabu10/>

## Latest official forecast

| Ticker | Data as-of | Direction | Estimated return | Model confidence | Walk-forward | Baseline | Research signal |
|---|---:|---:|---:|---:|---:|---:|---:|
| 6758.T | 2026-12-09 | UP | +0.05% | 54.7% | 49.5% | 52.0% | HOLD |
| 6861.T | 2026-12-09 | DOWN | -0.14% | 54.8% | 52.5% | 49.5% | HOLD |
| 7203.T | 2026-12-09 | UP | +0.13% | 51.3% | 47.0% | 52.0% | HOLD |
| 8035.T | 2026-12-09 | UP | +1.02% | 60.1% | 50.5% | 47.0% | BUY |
| 9984.T | 2026-12-09 | DOWN | -0.84% | 62.4% | 49.0% | 47.5% | HOLD |
| AAPL | 2026-12-09 | UP | +0.14% | 54.2% | 49.0% | 44.5% | HOLD |
| GOOGL | 2026-12-09 | DOWN | -0.19% | 53.3% | 50.5% | 47.0% | HOLD |
| MSFT | 2026-12-09 | DOWN | -0.35% | 59.9% | 44.5% | 47.5% | HOLD |
| NVDA | 2026-12-09 | UP | +2.00% | 66.4% | 46.5% | 55.0% | HOLD |
| TSLA | 2026-12-09 | DOWN | -0.18% | 52.5% | 53.5% | 53.5% | HOLD |

## Reliability policy

- Refresh OHLCV data before every forecast and reject stale downloaded data before it can overwrite cache.
- Exclude an unfinished same-day bar.
- Retrain deterministic LightGBM models on every run; legacy pickle files are ignored.
- Validate with expanding time-series splits and a one-session gap, against a persistence baseline.
- Archive predictions immutably and score them only after the next completed session is available.
- Treat `confidence` as a model class probability, not a historical hit rate.
- Exclude legacy stale-cache predictions from live accuracy.

This repository is research software. It does not provide investment advice, profit guarantees, or automatic trading.
