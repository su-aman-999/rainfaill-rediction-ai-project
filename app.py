from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np

app = Flask(__name__)

# Load trained model
model = pickle.load(open("model/model.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    data = request.json

    features = np.array([[
        data["pressure"],
        data["dewpoint"],
        data["humidity"],
        data["cloud"],
        data["sunshine"],
        data["winddirection"],
        data["windspeed"]
    ]])

    prediction = model.predict(features)[0]

    return jsonify({
        "prediction": int(prediction)
    })


# if __name__ == "__main__":
#     app.run(debug=True)

# if __name__ == "__main__":
#     app.run(host="0.0.0.0", port=10000)

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=10000)