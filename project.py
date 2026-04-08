import pandas as pd
import numpy as np
import antigravity  # Easter Egg: Opens a comic in your browser!
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import confusion_matrix, precision_score, recall_score, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Charger les données
# Le fichier spam.csv semble avoir des colonnes vides et un encodage spécifique (souvent latin-1)
try:
    df = pd.read_csv('spam.csv', encoding='latin-1')
except FileNotFoundError:
    print("Erreur : Le fichier spam.csv n'a pas été trouvé.")
    exit()

# Nettoyage des colonnes inutiles (v3, v4, v5)
df = df.drop(columns=['Unnamed: 2', 'Unnamed: 3', 'Unnamed: 4'], errors='ignore')
df.columns = ['label', 'message']

# 2. Prétraitement
# Transformer les labels en valeurs numériques (ham=0, spam=1)
df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})

# Diviser les données en train et test
X_train, X_test, y_train, y_test = train_test_split(df['message'], df['label_num'], test_size=0.2, random_state=42)

# 3. Vectorisation (BoW - Bag of Words)
vectorizer = CountVectorizer(stop_words='english')
X_train_count = vectorizer.fit_transform(X_train)
X_test_count = vectorizer.transform(X_test)

# 4. Modèle Naive Bayes
model = MultinomialNB()
model.fit(X_train_count, y_train)

# 5. Évaluation
y_pred = model.predict(X_test_count)

# Matrice de confusion
cm = confusion_matrix(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)

print("-" * 30)
print("ÉVALUATION DU MODÈLE NAIVE BAYES")
print("-" * 30)
print(f"Précision : {precision:.4f}")
print(f"Rappel (Recall) : {recall:.4f}")
print("\nMatrice de Confusion :")
print(cm)
print("\nRapport Complet :")
print(classification_report(y_test, y_pred, target_names=['Ham', 'Spam']))

# 6. Fonction de prédiction pour de nouveaux messages
def predict_sms(message):
    # Transformer le message avec le vectoriseur déjà entraîné
    message_count = vectorizer.transform([message])
    # Faire la prédiction
    prediction = model.predict(message_count)
    return "SPAM" if prediction[0] == 1 else "HAM"

# 7. Interface interactive (Optionnelle)
print("\n" + "="*40)
print("TESTER VOTRE PROPRE MESSAGE")
print("="*40)

while True:
    user_input = input("\nEntrez un SMS à tester (ou 'exit' pour quitter) : ")
    if user_input.lower() == 'exit':
        break
    
    result = predict_sms(user_input)
    print(f"Résultat : Ce message est un {result}")
