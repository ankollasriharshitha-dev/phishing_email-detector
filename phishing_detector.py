import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import re

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix



# Load dataset
data = pd.read_csv("phishing_email.csv")

# Convert labels
data['label'] = data['label'].map({
    'safe': 0,
    'phishing': 1
})

# Features and target
X = data['text']
y = data['label']

def count_urls(text):
    urls = re.findall(r'https?://\S+|www\.\S+', text)
    return len(urls)

# Create a new feature
data['url_count'] = data['text'].apply(count_urls)

print(data[['text', 'url_count']].head())

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# TF-IDF
vectorizer = TfidfVectorizer()

X_train_features = vectorizer.fit_transform(X_train)
X_test_features = vectorizer.transform(X_test)

# Train model
model = LogisticRegression()

model.fit(X_train_features, y_train)

# Predictions
predictions = model.predict(X_test_features)

# Accuracy
accuracy = accuracy_score(y_test, predictions)

print("Accuracy:", accuracy)

# Confusion Matrix
cm = confusion_matrix(y_test, predictions)

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues'
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

# Test new email
email_text = input("Enter email text: ")

email_features = vectorizer.transform([email_text])

prediction = model.predict(email_features)

if prediction[0] == 1:
    print("Phishing Email")
else:
    print("Safe Email")

email_features = vectorizer.transform(email)

prediction = model.predict(email_features)

if prediction[0] == 1:
    print("Phishing Email")
else:
    print("Safe Email")