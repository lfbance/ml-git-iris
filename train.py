# Importations essentielles
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# 1. Charger les données
iris = load_iris()
X = iris.data  # Caractéristiques
y = iris.target  # Labels

# 2. Séparer les données (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Créer et entraîner le modèle
model = RandomForestClassifier(n_estimators = 100, random_state = 42)
model.fit(X_train, y_train)

# 4. Faire des prédictions
y_pred = model.predict(X_test)

# 5. Évaluer le modèle
accuracy = accuracy_score(y_test, y_pred)
print(f"Précision du modèle Random Forest: {accuracy:.3f}")
