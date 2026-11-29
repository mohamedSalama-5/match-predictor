import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# 1. قراءة الداتا
df = pd.read_csv("PremierLeague.csv")

# تنظيف أسماء الأعمدة من أي مسافات زيادة
df.columns = df.columns.str.strip()

# اختيار الأعمدة المهمة وحذف الصفوف الفاضية
df = df[["Season", "HomeTeam", "AwayTeam", "FullTimeResult"]].dropna()

# 2. فلترة آخر 5 مواسم بس عشان التوقعات تعبر عن قوة الفرق الحديثة
recent_seasons = sorted(df["Season"].unique())[-5:]
df_recent = df[df["Season"].isin(recent_seasons)].copy()
print(f"Training on recent seasons: {recent_seasons}")

# أسماء الفرق الموجودة في أحدث موسم في الداتا (عشان الـ Flutter يعرض الفرق الحالية)
latest_season = recent_seasons[-1]
current_teams = sorted(
    df_recent[df_recent["Season"] == latest_season]["HomeTeam"]
    .unique()
    .tolist()
)

# 3. تجهيز المدخلات والمخرجات
result_mapping = {"H": 0, "D": 1, "A": 2}
y = df_recent["FullTimeResult"].map(result_mapping)
X = pd.get_dummies(df_recent[["HomeTeam", "AwayTeam"]])

# تقسيم الداتا زمنياً (80% للتدريب و 20% للاختبار)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

# 4. تعريف وتدريب الـ 3 موديلز
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
}

best_model = None
best_name = ""
best_acc = 0.0

print("\n--- Training & Evaluating Models ---")
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"{name} Accuracy: {acc:.4f}")

    if acc > best_acc:
        best_acc = acc
        best_name = name
        best_model = model

# 5. حفظ الموديل الأفضل فقط مع بيانات الأعمدة والفرق الحالية
artifact = {
    "model": best_model,
    "model_name": best_name,
    "columns": X.columns.tolist(),
    "teams": current_teams,
}

joblib.dump(artifact, "best_model.pkl")
print(
    f"\n✅ Winner: {best_name} (Accuracy: {best_acc:.4f}) -> Saved to best_model.pkl"
)