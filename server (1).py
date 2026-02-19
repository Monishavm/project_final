from flask import Flask, request, jsonify, render_template
import uuid

app = Flask(__name__)

alerts = []


@app.route("/")
def dashboard():
    return render_template("index.html")

@app.route("/alert", methods=["POST"])
def receive_alert():
    alert = {
        "id": str(uuid.uuid4())[:8],
        "time": request.form.get("time"),
        "location": request.form.get("location"),
        "message": request.form.get("message"),
        "status": "NEW"
    }
    alerts.append(alert)
    print("🚨 Alert received:", alert)
    return "OK", 200

@app.route("/get_alerts")
def get_alerts():
    return jsonify(alerts)

@app.route("/take_alert/<alert_id>", methods=["POST"])
def take_alert(alert_id):
    for alert in alerts:
        if alert["id"] == alert_id:
            alert["status"] = "TAKEN"
            return jsonify(alert), 200
    return "Not Found", 404


if __name__ == "__main__":
    app.run(debug=True)
