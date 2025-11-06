from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import pickle

class QueryClassifier:
    def __init__(self):
        self.vectorizer = TfidfVectorizer()
        self.model = LogisticRegression()

    def train(self, texts, labels):
        X = self.vectorizer.fit_transform(texts)
        self.model.fit(X, labels)
        with open("classifier.pkl", "wb") as f:
            pickle.dump((self.vectorizer, self.model), f)

    def predict(self, text):
        X = self.vectorizer.transform([text])
        return self.model.predict(X)[0]
