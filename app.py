from flask import Flask, jsonify, request
from util.preprocessor import prediction
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

@app.route('/predict' , methods=['POST'])
def predict():
    data = request.json
    prediction_data, confidence_data = prediction(data)
    return jsonify({'prediction': prediction_data.tolist(), 'confidence': confidence_data.tolist()})

if __name__ == '__main__':
    app.run(debug=True)
    