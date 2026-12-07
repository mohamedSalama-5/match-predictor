# ⚽ Football Match Outcome Predictor

A Multi-Class Classification application that predicts football match results (**Home Win**, **Draw**, or **Away Win**) across 4 European leagues (**Premier League**, **La Liga**, **Bundesliga**, and **Serie A**) using classical machine learning models (`scikit-learn`).

☁️ **Deployment:** Deployed and hosted on **Microsoft Azure**.

## 🔄 How It Works
1. **Input:** Select a league, choose the **HOME** and **AWAY** teams, and click **Predict**.
2. **Processing:** Teams are One-Hot Encoded and passed to the league's best-performing model saved in `best_model.pkl`.
3. **Output:** Displays the predicted outcome (`HOME Win`, `DRAW`, `AWAY Win`) along with probability percentages for each result.

## 🧠 Models Evaluated
Trained on the last 5 complete seasons per league (80/20 stratified split). The script automatically selects and saves the highest-accuracy model for each league:
- **Logistic Regression:** `max_iter=1000`, `C=1.0`
- **Random Forest:** `n_estimators=200`, `max_depth=10`
- **Gradient Boosting:** `n_estimators=150`, `learning_rate=0.05`, `max_depth=4`

| League | Seasons | Logistic Regression | Random Forest | Gradient Boosting | Selected Model | Best Accuracy |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: |
| **Premier League** | 2020-21 to 2024-25 | **53.42%** | 51.32% | 51.32% | Logistic Regression | **53.42%** |
| **La Liga** | 2020-21 to 2024-25 | 48.16% | 48.95% | **49.21%** | Gradient Boosting | **49.21%** |
| **Bundesliga** | 2018 to 2022 | **50.33%** | 48.69% | 47.71% | Logistic Regression | **50.33%** |
| **Serie A** | 2020-21 to 2024-25 | **50.13%** | 47.77% | 45.14% | Logistic Regression | **50.13%** |

> **Note:** Classical machine learning models outperformed neural networks on this tabular dataset (notably improving Bundesliga accuracy from 43.46% to 50.33%). The original Deep Learning (`MLPClassifier`) implementation is preserved in the [`deep-learning`](https://github.com/mohamedSalama-5/match-predictor/tree/deep-learning) branch for comparison.

## 🚀 Setup & Training

```bash
# 1. Install dependencies
pip install numpy pandas scikit-learn joblib

# 2. Clean raw datasets
python prepare_data.py

# 3. Train models and export best_model.pkl
python train.py