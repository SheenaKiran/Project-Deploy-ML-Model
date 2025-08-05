from flask import Flask, request, jsonify,render_template
import pickle
import numpy as np

app = Flask(__name__)
print(Flask)
# Load the saved model (assume model is saved as 'iris_model.pkl' in the same directory)
with open('iris_rf_model.pkl', 'rb') as f:
    model = pickle.load(f)
@app.route('/')
def home():
    return render_template('index.html')
@app.route('/predict', methods=['POST'])
@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    features = np.array([data['sepal_length'], data['sepal_width'], data['petal_length'], data['petal_width']])
    features = features.reshape(1, -1)
    prediction = model.predict(features)
    #return jsonify({'prediction': iris.target_names[prediction[0]]})
    return jsonify({'prediction': int(prediction[0])})
if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0')
