from flask import Flask, request, render_template_string
import numpy as np, joblib

app = Flask(__name__)

clf = joblib.load("model/savedmodel.pth")["model"]

HTML = """<h2>Predict Olivetti Class</h2>
<form method='POST'>
<textarea name='arr' rows=10 cols=80></textarea><br>
<button>Predict</button>
</form>
{% if p %}<h3>Prediction: {{p}}</h3>{% endif %}"""

@app.route("/", methods=["GET", "POST"])
def index():
    pred = None
    if request.method == "POST":
        try:
            arr = np.fromstring(request.form["arr"], sep=",").reshape(1, -1)
            pred = int(clf.predict(arr)[0])
        except Exception as e:
            pred = str(e)
    return render_template_string(HTML, p=pred)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)