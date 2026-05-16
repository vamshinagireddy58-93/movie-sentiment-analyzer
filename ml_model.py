import nltk
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from nltk.corpus import movie_reviews
import random

nltk.download('movie_reviews')

def train_model():
    documents = [(list(movie_reviews.words(fileid)), category)
                 for category in movie_reviews.categories()
                 for fileid in movie_reviews.fileids(category)]
    random.shuffle(documents)

    texts = [" ".join(words) for words, _ in documents]
    labels = [label for _, label in documents]

    vectorizer = TfidfVectorizer(max_features=5000)
    X = vectorizer.fit_transform(texts)

    model = LogisticRegression()
    model.fit(X, labels)

    with open('sentiment_app/model.pkl', 'wb') as f:
        pickle.dump(model, f)
    with open('sentiment_app/vectorizer.pkl', 'wb') as f:
        pickle.dump(vectorizer, f)

    print("Model trained and saved!")

if __name__ == "__main__":
    train_model()