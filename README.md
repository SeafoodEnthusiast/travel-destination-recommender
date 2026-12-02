# Travel Destination Recommender & Budget Classifier

A multi-part machine learning and NLP project on 560 global tourist cities that combines travel budget classification, preference-based destination recommendation, semantic clustering with multilingual text embeddings, and LLM-assisted data exploration.

---

## Problem

Travel platforms face two connected problems: setting realistic budget expectations for a destination, and matching travellers to cities that fit their preferences without relying solely on manual tags.

This project explores how structured city attributes (climate, culture, nature, nightlife, wellness) and unstructured text descriptions can be combined to:
1. Classify a city's travel budget tier (`Budget`, `Mid-range`, or `Luxury`).
2. Recommend top destinations based on a user's multi-attribute preference profile.
3. Group destinations into semantic travel archetypes using dense text embeddings.

## Dataset

[Worldwide Travel Cities Dataset (Ratings and Climate)](https://www.kaggle.com/datasets/aadhavvignesh/travel-destinations-dataset) — **560 cities** across **167 countries** and **7 world regions**, with no missing values:

| Category | Features |
|---|---|
| Geography | `region`, `latitude`, `longitude` |
| Experience Ratings (1–5) | `culture`, `adventure`, `nature`, `beaches`, `nightlife`, `cuisine`, `wellness`, `urban`, `seclusion` |
| Climate & Stay | `avg_temp_monthly` (JSON), `ideal_durations` (list) |
| Text | `short_description` |

**Classification target (`budget_level`):** imbalanced across three tiers — **Mid-range** (339), **Budget** (145), and **Luxury** (76).

## Approach

**Exploratory data analysis & LLM agent**
- Inspected data types, category cardinality, missing values, and IQR outliers (flagging `wellness` as the main skewed feature).
- Experimented with a LangChain Pandas DataFrame Agent backed by **IBM Granite (via Replicate)** to run natural-language queries over the dataset.

**Feature engineering & preprocessing**
- Parsed the 12-month JSON strings in `avg_temp_monthly` into a single annual mean temperature (`avg_temp_year`).
- Converted `ideal_durations` into `ideal_durations_len` representing stay-length flexibility.
- Label-encoded `region` and `budget_level`, scaled numerical features with `StandardScaler`, and split 80/20 (`n_test = 112`, `random_state = 42`).

**Budget classification**
- Trained a `RandomForestClassifier` (`n_estimators = 100`) to predict `budget_level` from structured city ratings, climate, and coordinates.

**Preference-based recommendation**
- Built `recommend_city(preference_dict, top_n=5)`, a content-based recommender that computes the L1 (Manhattan) distance between a user's target scores (e.g. `culture: 5, adventure: 4, nature: 4, nightlife: 3`) and every city in the catalogue, ranking the closest matches.

**Semantic clustering with LLM embeddings**
- Encoded all 560 `short_description` texts into dense vectors using `distiluse-base-multilingual-cased-v1` (Sentence Transformers).
- Clustered the embeddings with **K-Means (`k = 4`)** and projected them into 2D using **PCA** to inspect semantic groupings (historical/cultural cities, tropical/beach destinations, nature/adventure hubs, and modern urban centres).

## Results

### Budget Classification (Random Forest, Test Set = 112)

| Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| Budget (`0`) | 0.70 | 0.83 | 0.76 | 23 |
| Luxury (`1`) | 0.67 | **0.25** | 0.36 | 16 |
| Mid-range (`2`) | 0.81 | 0.88 | 0.84 | 73 |
| **Overall Accuracy** | — | — | **0.78** | **112** |
| **Weighted Avg** | 0.77 | 0.78 | 0.76 | 112 |

The headline 78% accuracy hides a clear minority-class weakness: **Luxury** makes up only 13.6% of the dataset (16 test samples), so the model only recalls 25% of Luxury cities and often misclassifies them as Mid-range.

### Key Findings
- Cities scoring high on `culture`, `urban`, and `wellness` lean heavily toward the **Luxury** tier.
- Cities characterised by high `nature` and `seclusion` tend to fall into **Budget** or **Mid-range** tiers.
- Multilingual text embeddings separate cities into coherent thematic clusters even without structured rating columns.

## Repository Structure

```text
├── SDI_CAPSTONE_PROJECT_Alessandro_Moreno_Lawadinata.ipynb   # EDA, LLM agent, RF classification, recommender, embedding clustering
└── README.md
```

## Running Locally

1. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/aadhavvignesh/travel-destinations-dataset).
2. Install dependencies:
```bash
pip install pandas numpy scikit-learn matplotlib seaborn sentence-transformers langchain-experimental
```
3. Open `SDI_CAPSTONE_PROJECT_Alessandro_Moreno_Lawadinata.ipynb` and update the dataset path before running the cells. *(Optional: set a Replicate API token if running the IBM Granite LangChain agent cells.)*

## What I Would Change

- **Fix scaling leakage.** `StandardScaler` was fitted on the entire feature matrix before `train_test_split`. While tree-based models like Random Forest do not require feature scaling in the first place, any scaler should always be fitted strictly on the training split inside a `Pipeline`.
- **Handle class imbalance on `Luxury`.** Using stratified splitting (`stratify=y`) and `class_weight="balanced"` (or comparing Gradient Boosting models like LightGBM/XGBoost) would directly address the 0.25 recall on Luxury destinations.
- **Upgrade the recommender to a hybrid model.** Currently `recommend_city()` matches structured ratings with L1 distance and returns encoded `region` integers rather than city names. Combining structured preference similarity with **cosine similarity** over the Sentence Transformer embeddings—and joining back city/country names—would produce much stronger, human-readable recommendations.
- **Validate cluster count quantitatively.** `k = 4` was chosen heuristically; evaluating silhouette scores across a range of `k` values would better justify the number of semantic clusters.

## Tech Stack

`Python` · `pandas` · `NumPy` · `scikit-learn` · `Sentence Transformers` · `LangChain` · `IBM Granite (Replicate)` · `Matplotlib` · `Seaborn`

## Context

Built as a data science capstone project exploring structured ML, recommender systems, and LLM embeddings — June 2025.

---

**Alessandro Moreno Lawadinata**
[LinkedIn](https://linkedin.com/in/alessandro-moreno-lawadinata) · [GitHub](https://github.com/SeafoodEnthusiast)
