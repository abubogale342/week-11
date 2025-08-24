# GMF Investments - Portfolio Analysis Tool

A comprehensive tool for analyzing financial assets and building optimal portfolios using modern portfolio theory and time series analysis.

## Project Overview

This project provides a framework for fetching, processing, and analyzing financial market data to support investment decision-making. It includes modules for data fetching, cleaning, feature engineering, and visualization, with a focus on time series analysis and portfolio optimization.

## Features

- **Data Collection**: Fetch historical market data for multiple assets using Yahoo Finance API
- **Data Processing**: Clean and preprocess financial time series data
- **Feature Engineering**: Calculate technical indicators and risk metrics
- **Time Series Analysis**: Perform stationarity tests and decomposition
- **Portfolio Analysis**: Calculate risk/return metrics and correlations
- **Visualization**: Generate insightful plots for decision-making

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/your-username/gmf-investments.git
   cd gmf-investments
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

Run the main analysis script:
```bash
python analyze_portfolio.py
```

This will:
1. Fetch historical data for TSLA, BND, and SPY
2. Perform data cleaning and feature engineering
3. Generate visualizations in the `output/` directory
4. Display key statistics and analysis results

## Project Structure

```
gmf-investments/
├── src/                     # Source code
│   └── data/                # Data processing modules
│       ├── __init__.py
│       ├── fetcher.py       # Data fetching from Yahoo Finance
│       └── processor.py     # Data processing and analysis
├── notebooks/               # Jupyter notebooks for exploration
├── output/                  # Generated visualizations and reports
├── tests/                   # Unit tests
├── analyze_portfolio.py     # Main analysis script
├── requirements.txt         # Project dependencies
└── README.md               # This file
```

## Dependencies

- Python 3.8+
- pandas
- numpy
- yfinance
- matplotlib
- seaborn
- scikit-learn
- statsmodels
- PyPortfolioOpt

## License

MIT
- **Regulatory Non-Compliance:** Regulators may scrutinize the choice and validation of proxy variables, and a poorly justified proxy could lead to regulatory sanctions or increased capital requirements if it's deemed to not adequately reflect true credit risk.

---

### What are the key trade-offs between using a simple, interpretable model (like Logistic Regression with WoE) versus a complex, high-performance model (like Gradient Boosting) in a regulated financial context?

In a regulated financial context, the choice between simple, interpretable models (such as **Logistic Regression with Weight of Evidence (WoE)** transformations) and complex, high-performance models (such as **Gradient Boosting** or other machine learning algorithms) involves significant trade-offs:

**Simple, Interpretable Models (e.g., Logistic Regression with WoE):**

- **Advantages:**

  - **Interpretability and Explainability:** These models offer clear, intuitive insights into how each input variable contributes to the credit decision. The WoE transformation makes the relationship between categorical variables and the log-odds of default easily understandable and monotonic, facilitating business reasoning and validation. This is highly valued by regulators, auditors, and business users.
  - **Regulatory Acceptance:** Historically, simpler models like logistic regression have been widely accepted by financial regulators due to their transparency and ease of validation. They make it straightforward to demonstrate compliance with fair lending practices and provide clear reasons for credit decisions to consumers.
  - **Stability and Robustness:** Simpler models tend to be less prone to overfitting, especially with smaller datasets, and can be more stable over time, reducing the need for frequent re-calibration.
  - **Ease of Implementation and Monitoring:** They are generally easier to implement in production systems and monitor for performance degradation.
  - **Resource Efficiency:** Typically require less computational power and potentially fewer highly specialized data science skills compared to complex models.

- **Disadvantages:**
  - **Lower Predictive Performance:** Simple models may not capture complex, non-linear relationships and interactions within the data as effectively as more sophisticated algorithms, potentially leading to lower predictive accuracy.
  - **Limited Capacity for Complex Data:** They might struggle to effectively utilize vast and diverse datasets, including unstructured or alternative data sources, which could offer additional predictive power.
  - **Feature Engineering Dependency:** Often require extensive manual feature engineering (like WoE) to transform variables into a suitable format, which can be time-consuming and require domain expertise.

**Complex, High-Performance Models (e.g., Gradient Boosting, Neural Networks):**

- **Advantages:**

  - **Higher Predictive Performance:** These models can learn intricate patterns and non-linear relationships in large and diverse datasets, often leading to superior predictive accuracy and better discrimination between good and bad borrowers.
  - **Automated Feature Learning:** Some complex models, especially deep learning, can automatically learn relevant features from raw data, reducing the need for extensive manual feature engineering.
  - **Capacity for Large and Varied Data:** Well-suited for handling high-dimensional data, including alternative data sources, which can provide a richer view of creditworthiness.

- **Disadvantages:**
  - **Lack of Interpretability ("Black Box"):** The primary drawback is their inherent opaqueness. It can be very difficult, if not impossible, to understand precisely _why_ a particular decision was made or how specific features influenced the outcome. This "black box" nature poses significant challenges in a regulated environment.
  - **Regulatory Challenges:** Regulators often express concerns about the lack of transparency in complex models, making validation, auditing, and ensuring compliance with fair lending laws more difficult.
  - **Overfitting Risk:** More complex models are highly susceptible to overfitting, especially with limited data, leading to poor generalization on new, unseen data if not properly regularized and validated.
  - **Resource Intensive:** Typically require significant computational resources for training and deployment, as well as highly specialized data science and machine learning expertise for development, validation, and ongoing maintenance.
  - **Difficulty in Troubleshooting:** When complex models produce unexpected results, diagnosing the root cause can be very challenging due to their intricate internal workings.
  - **Trust and Acceptance:** Business stakeholders may have less trust in models they cannot understand or explain, hindering adoption and effective use.

In summary, the trade-off in a regulated financial context is often between **predictive accuracy** and **model interpretability/explainability, regulatory acceptance, and ease of governance**. While complex models might offer higher performance, the stringent requirements for transparency, validation, and accountability in finance often favor more interpretable models, or at least necessitate the use of interpretability techniques (e.g., LIME, SHAP) to explain the outputs of complex models. The growing trend is to seek a balance, perhaps using complex models for prediction but employing robust explainable AI (XAI) techniques to meet regulatory and business needs for interpretability.
