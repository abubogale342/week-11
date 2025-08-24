# Financial Portfolio Analysis Report

## Overview
This report summarizes the analysis of three financial assets: Tesla (TSLA), SPDR S&P 500 ETF (SPY), and Vanguard Total Bond Market ETF (BND) from August 2020 to August 2025.

## Data Summary
- **Analysis Period**: 2020-08-25 to 2025-08-24
- **Number of Tickers**: 3 (TSLA, SPY, BND)
- **Data Points per Ticker**: 1,255 days
- **Total Observations**: 3,765 data points

## Key Metrics

### 1. Stationarity Analysis (ADF Test)
| Ticker | p-value | Is Stationary |
|--------|---------|---------------|
| BND    | 0.4122  | False         |
| SPY    | 0.9455  | False         |
| TSLA   | 0.0325  | True          |

### 2. Risk Metrics

#### Value at Risk (95% Confidence)
| Ticker | Daily VaR | Mean Return | Std Dev |
|--------|-----------|-------------|----------|
| BND    | 0.63%     | -0.01%      | 0.38%    |
| SPY    | 1.71%     | 0.06%       | 1.11%    |
| TSLA   | 6.10%     | 0.16%       | 3.98%    |

#### Annualized Sharpe Ratio (Risk-free rate = 0%)
| Ticker | Sharpe Ratio | Annualized Return | Annualized Volatility |
|--------|--------------|-------------------|------------------------|
| BND    | -0.58        | -3.43%            | 6.02%                 |
| SPY    | 0.82         | 15.45%            | 17.59%                |
| TSLA   | 0.63         | 48.66%            | 63.16%                |

## Correlation Analysis
| Ticker | BND    | SPY    | TSLA   |
|--------|--------|--------|--------|
| BND    | 1.0000 | 0.1780 | 0.0996 |
| SPY    | 0.1780 | 1.0000 | 0.5542 |
| TSLA   | 0.0996 | 0.5542 | 1.0000 |

## Outlier Analysis (Z-score > 3)
- **BND**: 9 significant outliers detected
- **SPY**: 15 significant outliers detected
- **TSLA**: 17 significant outliers detected

Most significant outlier events:
1. **TSLA**: +22.69% on 2025-04-09
2. **SPY**: +10.50% on 2025-04-09
3. **BND**: +2.07% on 2022-11-10

## Key Observations
1. **Volatility**: TSLA shows the highest volatility (3.98% daily), while BND is the most stable (0.38% daily).
2. **Returns**: TSLA has the highest average daily return (0.16%) but also the highest risk.
3. **Diversification**: Low correlation between BND and TSLA (0.10) suggests good diversification potential.
4. **Risk-Adjusted Returns**: SPY shows the best risk-adjusted returns among the three assets.

## Recommendations
1. **Diversification**: Consider combining BND with TSLA for a balanced risk-return profile.
2. **Risk Management**: Implement stop-loss strategies for TSLA due to its high volatility.
3. **Further Analysis**: Investigate the impact of adding more asset classes to improve portfolio diversification.

## Visualizations
Please refer to the following visualizations in the `output` directory:
- `price_movement.png`: Price trends over time
- `daily_returns.png`: Distribution of daily returns
- `correlation_heatmap.png`: Correlation matrix heatmap
- `returns_distribution.png`: Distribution of returns for each asset
