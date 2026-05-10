from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import joblib
import os

app = Flask(__name__)
CORS(app)

model = joblib.load('model.pkl')
scaler = joblib.load('scaler.pkl')
le = joblib.load('label_encoder.pkl')

@app.route('/', methods=['GET'])
def home():
    return render_template("proindex.html")

@app.route('/analyze-land', methods=['POST'])
def analyze_land():
    try:
        data = request.get_json()

        if not data:
            return jsonify({"error": "No JSON data received"}), 400

        required_fields = ['lat', 'lng', 'area']
        for field in required_fields:
            if field not in data:
                return jsonify({"error": f"Missing field: {field}"}), 400

        lat = float(data['lat'])
        lng = float(data['lng'])
        area = float(data['area'])

        # -----------------------------
        # بيانات تجريبية مبدئية مبنية على الموقع
        # لاحقًا نستبدلها بـ APIs / GIS / Remote Sensing
        # -----------------------------
        temperature = 28.0
        humidity = 25.0
        rainfall = 80.0
        ph = 7.8

        # قيم تقديرية مؤقتة للموديل
        N = 90
        P = 40
        K = 40

        features = [[N, P, K, temperature, humidity, ph, rainfall]]
        scaled_features = scaler.transform(features)
        prediction = model.predict(scaled_features)
        crop = le.inverse_transform(prediction)[0]

        result = {
            "location": {
                "lat": lat,
                "lng": lng,
                "area_hectare": area
            },
            "soil": {
                "soil_type": "Aridisol",
                "texture": "Sandy Loam",
                "salinity": "Moderate",
                "ph": ph,
                "drainage": "Good"
            },
            "climate": {
                "climate_zone": "BWh",
                "avg_temperature": temperature,
                "min_temperature": 18,
                "max_temperature": 36,
                "avg_humidity": humidity,
                "annual_rainfall": rainfall
            },
            "irrigation": {
                "source": "Possible groundwater / nearby canal",
                "distance_to_water_km": 0.5,
                "recommended_method": "Drip irrigation"
            },
            "vegetation": {
                "cover_status": "Sparse vegetation"
            },
            "recommendation": {
                "best_crop": crop,
                "alternatives": ["olive", "barley", "wheat"],
                "suitability_score": 53,
                "open_field_or_greenhouse": "Open-field preferred"
            }
        }

        return jsonify(result)

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port, debug=True)