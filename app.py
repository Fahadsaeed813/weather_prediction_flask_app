import pickle
import os
from flask import Flask, render_template, request
import pandas as pd
from jinja2.exceptions import TemplateNotFound

app = Flask(__name__)

# Load your data
try:
    data = pd.read_csv("seattle-weather.csv")  # Replace "seattle-weather.csv" with the actual file path
except FileNotFoundError:
    print("Error: Dataset file not found!")
    exit()

# Load the trained model from the pickle file
try:
    with open("model.pickle", "rb") as file:
        classifier = pickle.load(file)
except FileNotFoundError:
    print("Error: Model file not found!")
    exit()

# Load your label encoder from the pickle file
try:
    with open("label_encoder.pickle", "rb") as file:
        label_encoder = pickle.load(file)
except FileNotFoundError:
    print("Error: Label encoder file not found!")
    exit()

# Function to predict weather category given input data
def predict_weather(precipitation, temp_max, temp_min, wind):
    # Create a dataframe with input data
    input_data = pd.DataFrame({
        "precipitation": [precipitation],
        "temp_max": [temp_max],
        "temp_min": [temp_min],
        "wind": [wind]
    })
    # Predict weather category
    prediction = classifier.predict(input_data)
    # Decode the predicted label
    predicted_weather_label = label_encoder.inverse_transform(prediction)[0]
    # Map the numeric label to the actual weather category name
    predicted_weather_class = {
        1: "Drizzle",
        2: "Rain",
        3: "Sun",
        4: "Snow",
        5: "Fog",
        # Add more mappings as needed
    }.get(predicted_weather_label, "Unknown")  # Default to "Unknown" if label not found
    # Return the predicted weather category name
    return predicted_weather_class

# Render the result page with the actual weather category name
@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        try:
            precipitation = float(request.form["precipitation"])
            temp_max = float(request.form["temp_max"])
            temp_min = float(request.form["temp_min"])
            wind = float(request.form["wind"])
        except ValueError:
            return render_template("error.html", message="Invalid input! Please enter numeric values.")
        
        prediction = predict_weather(precipitation, temp_max, temp_min, wind)
        return render_template("result.html", prediction=prediction)
    
    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)
