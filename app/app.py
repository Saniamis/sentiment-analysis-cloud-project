from flask import Flask, request, render_template_string
import pickle

# Load model
model = pickle.load(open("model/model.pkl", "rb"))
vectorizer = pickle.load(open("model/vectorizer.pkl", "rb"))

app = Flask(__name__)

HTML = """
<h2>Sentiment Analysis</h2>
<form method="post">
<input name="text" style="width:300px">
<button type="submit">Predict</button>
</form>
{% if prediction %}
<h3>Prediction: {{prediction}}</h3>
{% endif %}
"""

@app.route("/", methods=["GET","POST"])
def home():
    prediction=None
    if request.method=="POST":
        text=request.form["text"]
        vect=vectorizer.transform([text])
        result=model.predict(vect)[0]
        prediction="Positive 😊" if result==4 else "Negative 😡"
    return render_template_string(HTML,prediction=prediction)

if __name__=="__main__":
    app.run(debug=True)