import pickle
import os
from django.shortcuts import render

def predict(request):
    result = None
    review = ""
    if request.method == "POST":
        review = request.POST.get("review")
        base_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(base_dir, 'model.pkl')
        vec_path = os.path.join(base_dir, 'vectorizer.pkl')
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        with open(vec_path, 'rb') as f:
            vectorizer = pickle.load(f)
        X = vectorizer.transform([review])
        prediction = model.predict(X)[0]
        result = "😊 Positive" if prediction == "pos" else "😞 Negative"
    return render(request, 'index.html', {'result': result, 'review': review})