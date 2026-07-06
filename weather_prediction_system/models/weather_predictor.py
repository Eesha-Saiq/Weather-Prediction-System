import pandas as pd
import numpy as np
import joblib
from datetime import datetime, timedelta
import os

class WeatherPredictor:
    def __init__(self):
        save_dir = 'models/saved_models'
        
        # Load models
        self.temp_model = joblib.load(os.path.join(save_dir, 'temp_model.pkl'))
        self.rain_model = joblib.load(os.path.join(save_dir, 'rain_model.pkl'))
        self.scaler = joblib.load(os.path.join(save_dir, 'scaler.pkl'))
        self.feature_names = joblib.load(os.path.join(save_dir, 'feature_names.pkl'))
        
        print(f"✅ Models loaded. Expected features: {len(self.feature_names)}")
        
    def prepare_prediction_features(self, city, date, weather_data):
        """Prepare features for prediction - EXACT order as training"""
        
        # Determine season
        if date.month in [12, 1, 2]:
            season = 'Winter'
        elif date.month in [3, 4, 5]:
            season = 'Spring'
        elif date.month in [6, 7, 8]:
            season = 'Summer'
        else:
            season = 'Autumn'
        
        # Base features dictionary
        features_dict = {
            'month': date.month,
            'day_of_year': date.timetuple().tm_yday,
            'weekday': date.weekday(),
            'is_weekend': 1 if date.weekday() >= 5 else 0,
            'windspeed_10m_max': weather_data.get('windspeed', 10),
            'relative_humidity_2m_mean': weather_data.get('humidity', 60),
            'pressure_msl_mean': weather_data.get('pressure', 1013),
            'sunshine_duration': weather_data.get('sunshine', 30000),
            'temp_lag_1': weather_data.get('temp_yesterday', 25),
            'temp_lag_2': weather_data.get('temp_day_before', 24)
        }
        
        # Add city one-hot encoding
        cities = ['Lahore', 'Karachi', 'Islamabad', 'Peshawar']
        for city_name in cities:
            features_dict[f'city_{city_name}'] = 1 if city == city_name else 0
        
        # Add season one-hot encoding
        seasons = ['Winter', 'Spring', 'Summer', 'Autumn']
        for season_name in seasons:
            features_dict[f'season_{season_name}'] = 1 if season == season_name else 0
        
        # Create DataFrame
        feature_df = pd.DataFrame([features_dict])
        
        # Reorder columns to match training
        feature_df = feature_df[self.feature_names]
        
        # Scale features
        feature_scaled = self.scaler.transform(feature_df)
        
        return feature_scaled, feature_df
    
    def predict_temperature(self, city, date, weather_data):
        """Predict temperature for given parameters"""
        features_scaled, feature_df = self.prepare_prediction_features(city, date, weather_data)
        temp_pred = self.temp_model.predict(features_scaled)[0]
        return round(temp_pred, 1)
    
    def predict_rain_probability(self, city, date, weather_data):
        """Predict probability of rain"""
        features_scaled, feature_df = self.prepare_prediction_features(city, date, weather_data)
        rain_prob = self.rain_model.predict_proba(features_scaled)[0][1]
        return round(rain_prob * 100, 1)
    
    def get_weather_condition(self, temp, rain_prob):
        """Get weather condition based on temperature and rain probability"""
        if rain_prob > 70:
            return "Heavy Rain", "🌧️"
        elif rain_prob > 40:
            return "Light Rain", "🌦️"
        elif temp > 40:
            return "Extreme Heat", "🔥"
        elif temp > 35:
            return "Very Hot", "🌞"
        elif temp > 30:
            return "Hot", "☀️"
        elif temp > 25:
            return "Warm", "⛅"
        elif temp > 15:
            return "Pleasant", "🌤️"
        elif temp > 10:
            return "Cool", "🍂"
        else:
            return "Cold", "❄️"