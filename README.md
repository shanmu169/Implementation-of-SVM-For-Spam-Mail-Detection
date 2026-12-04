# Implementation-of-SVM-For-Spam-Mail-Detection

## AIM:
To write a program to implement the SVM For Spam Mail Detection.

## Equipments Required:
1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter notebook

## Algorithm
1.Import the spam dataset, detect file encoding, and separate message text and labels.

2.Use CountVectorizer to transform text messages into numerical vectors.

3.Split the dataset into training and testing sets and train the Support Vector Machine classifier.

4.Predict spam/ham messages, calculate accuracy score, and generate the classification report.

## Program:
```
Program to implement the SVM For Spam Mail Detection..
Developed by: Shanmuga priya K
RegisterNumber: 212225040401 
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

df = pd.read_csv("/spam.csv", encoding="latin-1")

df = df[['v1', 'v2']]
df.columns = ['label', 'message']

df = df.dropna()

df['label'] = df['label'].map({'ham': 0, 'spam': 1})

X = df['message']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

vectorizer = CountVectorizer(stop_words='english')

X_train = vectorizer.fit_transform(X_train)
X_test = vectorizer.transform(X_test)

model = SVC(kernel='linear')

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))

print("Classification Report:")
print(classification_report(y_test, y_pred))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

test_mail = ["Congratulations! You have won a free prize"]

test_vector = vectorizer.transform(test_mail)

prediction = model.predict(test_vector)

if prediction[0] == 1:
    print("Spam Mail")
else:
    print("Ham Mail")

```

## Output:
<img width="1775" height="430" alt="image" src="https://github.com/user-attachments/assets/f2ef6189-a3ae-4554-b379-dab3af2e0da7" />


## Result:
Thus the program to implement the SVM For Spam Mail Detection is written and verified using python programming.
