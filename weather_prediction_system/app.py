from flask import Flask, render_template, request, jsonify
import pandas as pd
import sys
import os
from datetime import datetime, timedelta

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.data_processor import DataProcessor
from models.weather_predictor import WeatherPredictor
from utils.visualizations import (
    create_temperature_plot, 
    create_precipitation_plot, 
    create_seasonal_boxplot
)

app = Flask(__name__)
app.config['SECRET_KEY'] = 'weather_prediction_secret_key_2024'

# Initialize components
print("🔄 Loading weather data and models...")
processor = DataProcessor()
df = processor.load_data()
predictor = WeatherPredictor()
print(f"✅ System ready! Data: {len(df)} rows")

@app.route('/')
def index():
    """Home page"""
    return render_template('index.html')

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    """Weather prediction page"""
    prediction = None
    
    if request.method == 'POST':
        city = request.form.get('city')
        temp_yesterday = float(request.form.get('temp_yesterday'))
        humidity = float(request.form.get('humidity'))
        windspeed = float(request.form.get('windspeed'))
        pressure = float(request.form.get('pressure'))
        
        tomorrow = datetime.now() + timedelta(days=1)
        
        weather_data = {
            'windspeed': windspeed,
            'humidity': humidity,
            'pressure': pressure,
            'sunshine': 30000,
            'temp_yesterday': temp_yesterday,
            'temp_day_before': temp_yesterday - 2
        }
        
        # Make predictions
        temp_pred = predictor.predict_temperature(city, tomorrow, weather_data)
        rain_prob = predictor.predict_rain_probability(city, tomorrow, weather_data)
        condition, icon = predictor.get_weather_condition(temp_pred, rain_prob)
        
        prediction = {
            'temp': temp_pred,
            'rain_prob': rain_prob,
            'condition': condition,
            'icon': icon
        }
    
    return render_template('predict.html', prediction=prediction)

@app.route('/forecast', methods=['GET', 'POST'])
def forecast():
    """5-day forecast page"""
    forecast_data = None
    
    if request.method == 'POST':
        city = request.form.get('city')
        base_date = datetime.now()
        
        # Get current weather as baseline
        current_weather = processor.get_weather_today(city)
        
        forecast_days = []
        for i in range(1, 6):
            forecast_date = base_date + timedelta(days=i)
            
            weather_data = {
                'windspeed': current_weather['windspeed'],
                'humidity': current_weather['humidity'],
                'pressure': current_weather['pressure'],
                'sunshine': 30000,
                'temp_yesterday': current_weather['temp_max'] - (i * 0.5),
                'temp_day_before': current_weather['temp_max'] - (i * 1)
            }
            
            temp_pred = predictor.predict_temperature(city, forecast_date, weather_data)
            rain_prob = predictor.predict_rain_probability(city, forecast_date, weather_data)
            condition, icon = predictor.get_weather_condition(temp_pred, rain_prob)
            
            forecast_days.append({
                'date': forecast_date.strftime('%Y-%m-%d'),
                'temp': temp_pred,
                'rain_prob': rain_prob,
                'condition': condition,
                'icon': icon
            })
        
        # Generate warnings
        warnings = []
        for day in forecast_days:
            if day['temp'] > 40:
                warnings.append(f"{day['date']}: Extreme heat warning! Temperature reaching {day['temp']}°C")
            elif day['rain_prob'] > 70:
                warnings.append(f"{day['date']}: Heavy rain expected ({day['rain_prob']}% chance)")
        
        forecast_data = {
            'city': city,
            'days': forecast_days,
            'warnings': warnings
        }
    
    return render_template('forecast.html', forecast=forecast_data)

@app.route('/analysis', methods=['GET', 'POST'])
def analysis():
    """Data analysis page"""
    plot_url = None
    
    if request.method == 'POST':
        city = request.form.get('city')
        plot_type = request.form.get('plot_type')
        
        if plot_type == 'temperature':
            plot_url = create_temperature_plot(df, city)
        elif plot_type == 'precipitation':
            plot_url = create_precipitation_plot(df, city)
        elif plot_type == 'seasonal':
            plot_url = create_seasonal_boxplot(df, city)
    
    return render_template('analysis.html', plot_url=plot_url)

# API Endpoints
@app.route('/api/weather/<city>')
def api_weather(city):
    """REST API endpoint for current weather"""
    if city not in ['Lahore', 'Karachi', 'Islamabad', 'Peshawar']:
        return jsonify({'error': 'City not found'}), 404
    
    weather_data = processor.get_weather_today(city)
    return jsonify(weather_data)

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """REST API endpoint for predictions"""
    data = request.json
    city = data.get('city')
    
    tomorrow = datetime.now() + timedelta(days=1)
    
    weather_data = {
        'windspeed': data.get('windspeed', 10),
        'humidity': data.get('humidity', 60),
        'pressure': data.get('pressure', 1013),
        'sunshine': 30000,
        'temp_yesterday': data.get('temp_yesterday', 25),
        'temp_day_before': data.get('temp_yesterday', 25) - 2
    }
    
    temp_pred = predictor.predict_temperature(city, tomorrow, weather_data)
    rain_prob = predictor.predict_rain_probability(city, tomorrow, weather_data)
    condition, icon = predictor.get_weather_condition(temp_pred, rain_prob)
    
    return jsonify({
        'city': city,
        'date': tomorrow.strftime('%Y-%m-%d'),
        'predicted_temperature': temp_pred,
        'rain_probability': rain_prob,
        'condition': condition,
        'icon': icon
    })

if __name__ == '__main__':
    print("\n" + "="*50)
    print("🚀 Starting Weather Prediction System")
    print("="*50)
    print("📍 Access at: http://127.0.0.1:5000")
    print("📊 Features: Prediction, Forecast, Analysis, API")
    print("="*50 + "\n")
    
    app.run(debug=True, host='127.0.0.1', port=5000)