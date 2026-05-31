# Credit Risk Probability Model for Alternative Data

An end-to-end implementation for building, deploying, and automating a credit risk model for Bati Bank's buy-now-pay-later service, powered by transaction data from an eCommerce partner.

---

## Credit Scoring Business Understanding

### 1. How does the Basel II Accord's emphasis on risk measurement influence the need for an interpretable and well-documented model?

The Basel II Capital Accord requires financial institutions to hold capital reserves proportional to their credit risk exposure. To calculate this exposure using internal models (the Internal Ratings-Based approach), regulators demand that the bank can **demonstrate, explain, and validate** every component of its risk measurement process.

This regulatory requirement directly shapes our modeling choices in the following ways:

- **Interpretability is mandatory, not optional.** Regulators and internal risk committees must be able to understand *why* a customer received a particular score. Black-box models that cannot explain individual predictions are difficult to defend during audits and supervisory reviews. Models such as Logistic Regression with Weight of Evidence (WoE) transformations are often preferred precisely because each coefficient has a clear, directional business meaning.

- **Documentation must be comprehensive.** Basel II mandates documented model validation, back-testing, and stress-testing procedures. Every feature, transformation, and modeling decision must be traceable and reproducible. This drives practices like versioned data pipelines, experiment tracking (MLflow), and written justification for all variable choices.

- **Model governance and auditability.** The Accord requires banks to have processes for ongoing model monitoring (population stability checks, score drift detection) and periodic re-validation. A well-documented pipeline makes these processes feasible and defensible to auditors.

- **Pillar 3 disclosure.** Banks must publicly disclose their risk management approaches. A model built on explainable features with documented assumptions is far easier to disclose than one relying on opaque embeddings or ensemble interactions.

In short, Basel II transforms model interpretability from a technical nicety into a compliance necessity. The model is not only a prediction tool — it is also a regulatory artifact.

---

### 2. Without a direct "default" label, why is a proxy variable necessary, and what business risks does proxy-based prediction introduce?

**Why a proxy is necessary:**

The Xente dataset contains transaction-level behavioral data but no explicit "default" label — there is no field recording whether a customer failed to repay a loan. Since supervised classification requires a target variable, we must construct one from observable behavior. A **proxy variable** is an engineered label that serves as a substitute for the true outcome we cannot directly observe.

In this project, we derive the proxy using **RFM (Recency, Frequency, Monetary) analysis**:
- **Recency** — how recently a customer transacted (inactive customers may signal disengagement or financial stress).
- **Frequency** — how often a customer transacts (low engagement can indicate risk).
- **Monetary** — total or average transaction value (low-value or declining monetary behavior may correlate with repayment difficulty).

Customers are segmented via clustering (e.g., K-Means on RFM scores), and the cluster with the lowest engagement and lowest monetary value is labeled as **high risk (bad)**, while active, high-value customers are labeled **low risk (good)**.

**Business risks introduced by proxy-based prediction:**

| Risk | Description |
|---|---|
| **Label noise** | The proxy may misclassify customers — a low-frequency customer might simply be new, not risky. This injects noise into training, degrading model precision. |
| **Construct validity** | RFM captures spending behavior, not repayment behavior. A customer who spends infrequently may still repay reliably. The proxy conflates two distinct concepts. |
| **Feedback loops** | If the model trained on this proxy systematically denies credit to a segment, those customers have no opportunity to demonstrate repayment ability, making the proxy self-fulfilling. |
| **Regulatory scrutiny** | Without a true default label, model validation is harder. Regulators may require additional evidence that the proxy is a credible substitute, increasing compliance burden. |
| **Disparate impact** | If RFM patterns correlate with protected demographic characteristics (age, gender, region), the proxy-based model may produce biased credit decisions, exposing the bank to legal risk. |

Mitigating these risks requires careful proxy design, bias audits, conservative score thresholds, and a plan to replace the proxy with true default labels as loan performance data accumulates.

---

### 3. What are the key trade-offs between a simple, interpretable model (e.g., Logistic Regression with WoE) and a high-performance model (e.g., Gradient Boosting) in a regulated financial context?

| Dimension | Logistic Regression + WoE | Gradient Boosting (XGBoost / LightGBM) |
|---|---|---|
| **Interpretability** | High — each coefficient maps directly to a log-odds contribution per variable. WoE bins make variable impact explicit and monotonic. | Low — predictions result from hundreds of trees; individual feature contributions require post-hoc tools (SHAP) to approximate. |
| **Regulatory acceptance** | Well-established in credit scoring; easily audited and validated. Aligns naturally with scorecard-style reporting required by Basel II. | Harder to defend in regulatory submissions without extensive documentation of SHAP explanations and stability tests. |
| **Predictive performance** | Moderate — assumes log-linear relationships; may underfit when interactions and non-linearities are important. | Higher — captures complex interactions, non-linearities, and missing-value patterns; typically wins on AUC/KS metrics. |
| **Feature engineering burden** | High — requires manual binning, WoE transformation, and Information Value (IV) screening. Skill-intensive but produces robust, stable features. | Lower — can handle raw features, missing values, and mixed types with minimal preprocessing. |
| **Overfitting risk** | Lower — fewer parameters; regularization is straightforward (L1/L2 penalty). | Higher — requires careful tuning of depth, learning rate, and subsampling to prevent overfitting on small or noisy datasets. |
| **Score stability** | High — linear model produces smooth, monotonic scores that are predictable under population shift. | Variable — ensemble scores can shift significantly when input distributions change, requiring more frequent monitoring. |
| **Deployment complexity** | Low — a scorecard can be implemented as a simple lookup table; no ML runtime required. | Moderate-to-high — requires serialized model artifact and inference runtime (e.g., ONNX, pickle) in production. |
| **Time to production** | Faster once features are engineered — model is simple to validate and sign off. | Slower due to extended validation, explainability documentation, and monitoring setup. |

**Recommendation for this context:** Given Basel II's interpretability requirements and the fact that this is a greenfield credit product with limited true default history, we begin with **Logistic Regression + WoE** as the primary regulatory model. A **Gradient Boosting model** is trained in parallel as a challenger model to benchmark predictive lift. The final deployment decision will be guided by the Information Value of features, model stability tests, and regulatory review.

---

## Project Structure

```
credit-risk-model/
├── .github/workflows/ci.yml      # CI/CD pipeline
├── data/                          # git-ignored
│   ├── raw/                       # Raw input data
│   └── processed/                 # Processed features for training
├── notebooks/
│   └── eda.ipynb                  # Exploratory data analysis
├── src/
│   ├── __init__.py
│   ├── data_processing.py         # Feature engineering pipeline
│   ├── train.py                   # Model training and MLflow tracking
│   ├── predict.py                 # Inference utilities
│   └── api/
│       ├── main.py                # FastAPI application
│       └── pydantic_models.py     # Request/response schemas
├── tests/
│   └── test_data_processing.py    # Unit tests
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup

```bash
# Clone the repository
git clone https://github.com/<org>/credit-risk-model.git
cd credit-risk-model

# Install dependencies
pip install -r requirements.txt

# Place raw data
cp /path/to/data.csv data/raw/data.csv
```

## Running the API

```bash
docker-compose up --build
# API available at http://localhost:8000
# Docs at http://localhost:8000/docs
```

## Team

- Kerod
- Mahbubah
- Feven
