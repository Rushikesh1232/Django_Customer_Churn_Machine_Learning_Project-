from django.shortcuts import render

# Create your views here.
import os
import joblib
from django.shortcuts import render

# Load model
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model_path = os.path.join(BASE_DIR, "model.pkl")
model = joblib.load(model_path)


def home(request):
    return render(request, "form.html")


def predict(request):
    if request.method == "POST":
        age = int(request.POST["age"])
        charges = float(request.POST["charges"])
        contract = int(request.POST["contract"])

        data = [[age, charges, contract]]

        prediction = model.predict(data)[0]

        if prediction == 1:
            result = "Customer will Churn ❌"
        else:
            result = "Customer will Stay ✅"

        return render(request, "result.html", {"result": result})