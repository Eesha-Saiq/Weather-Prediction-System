import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, accuracy_score, classification_report
import xgboost as xgb
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.data_processor import DataProcessor

class WeatherModelTrainer:
    def __init__(self):
        self.processor = DataProcessor()
        self.df = None
        self.temp_model = None
        self.rain_model = None
        self.scaler = StandardScaler()
        self.training_feature_names = None
        
    def prepare_features(self, target_type='temperature'):
        """Prepare features for model training"""
        
        # Base features in FIXED order
        features = [
            'month', 
            'day_of_year', 
            'weekday', 
            'is_weekend', 
            'windspeed_10m_max', 
            'relative_humidity_2m_mean', 
            'pressure_msl_mean', 
            'sunshine_duration', 
            'temp_lag_1', 
            'temp_lag_2'
        ]
        
        # Get base features
        X_base = self.df[features].copy()
        
        # One-hot encode city
        city_dummies = pd.get_dummies(self.df['city'], prefix='city')
        
        # One-hot encode season
        season_dummies = pd.get_dummies(self.df['season'], prefix='season')
        
        # Combine all features
        X = pd.concat([X_base, city_dummies, season_dummies], axis=1)
        
        # Store feature names for later use
        self.training_feature_names = X.columns.tolist()
        
        print(f"Total features: {len(self.training_feature_names)}")
        print(f"Features: {self.training_feature_names[:5]}...")  # Show first 5
        
        if target_type == 'temperature':
            y = self.df['temperature_2m_max']
        elif target_type == 'rain':
            y = (self.df['precipitation_sum'] > 0).astype(int)
        else:
            raise ValueError("target_type must be 'temperature' or 'rain'")
            
        return X, y
    
    def train_temperature_model(self):
        """Train XGBoost model for temperature prediction"""
        print("\n" + "="*50)
        print("TRAINING TEMPERATURE PREDICTION MODEL")
        print("="*50)
        
        X, y = self.prepare_features(target_type='temperature')
        
        # Split data (80% train, 20% test)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        print(f"Training samples: {len(X_train)}")
        print(f"Testing samples: {len(X_test)}")
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train XGBoost model
        self.temp_model = xgb.XGBRegressor(
            n_estimators=200,
            max_depth=7,
            learning_rate=0.1,
            random_state=42,
            n_jobs=-1
        )
        
        self.temp_model.fit(X_train_scaled, y_train)
        
        # Evaluate on test data
        y_pred = self.temp_model.predict(X_test_scaled)
        mae = mean_absolute_error(y_test, y_pred)
        
        print(f"\n✅ Temperature Model Results:")
        print(f"   - Mean Absolute Error: {mae:.2f}°C")
        print(f"   - R² Score: {self.temp_model.score(X_test_scaled, y_test):.3f}")
        
        return self.temp_model
    
    def train_rain_model(self):
        """Train Random Forest model for rain prediction"""
        print("\n" + "="*50)
        print("TRAINING RAIN PREDICTION MODEL")
        print("="*50)
        
        X, y = self.prepare_features(target_type='rain')
        
        # Split data (80% train, 20% test)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        print(f"Training samples: {len(X_train)}")
        print(f"Testing samples: {len(X_test)}")
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train Random Forest
        self.rain_model = RandomForestClassifier(
            n_estimators=150,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        )
        
        self.rain_model.fit(X_train_scaled, y_train)
        
        # Evaluate on test data
        y_pred = self.rain_model.predict(X_test_scaled)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"\n✅ Rain Model Results:")
        print(f"   - Accuracy: {accuracy:.2%}")
        print(f"   - Classification Report:")
        print(classification_report(y_test, y_pred, target_names=['No Rain', 'Rain']))
        
        return self.rain_model
    
    def save_models(self):
        """Save trained models"""
        save_dir = 'models/saved_models'
        
        # Create directory if not exists
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
            print(f"📁 Created directory: {save_dir}")
        else:
            print(f"📁 Using existing directory: {save_dir}")
        
        # Save models
        joblib.dump(self.temp_model, os.path.join(save_dir, 'temp_model.pkl'))
        joblib.dump(self.rain_model, os.path.join(save_dir, 'rain_model.pkl'))
        joblib.dump(self.scaler, os.path.join(save_dir, 'scaler.pkl'))
        joblib.dump(self.training_feature_names, os.path.join(save_dir, 'feature_names.pkl'))
        
        # Verify files were saved
        saved_files = os.listdir(save_dir)
        print(f"\n✅ Models saved successfully!")
        print(f"   Files: {', '.join(saved_files)}")
        
        # Print feature info
        print(f"\n📊 Feature Information:")
        print(f"   Total features: {len(self.training_feature_names)}")
        print(f"   Sample features: {self.training_feature_names[:10]}")

if __name__ == "__main__":
    print("\n" + "="*50)
    print("WEATHER PREDICTION MODEL TRAINING")
    print("="*50)
    
    # Initialize trainer
    trainer = WeatherModelTrainer()
    
    # Load data
    print("\n📂 Loading weather data...")
    trainer.df = trainer.processor.load_data()
    print(f"✅ Data loaded: {len(trainer.df)} rows")
    print(f"   Cities: {', '.join(trainer.df['city'].unique())}")
    print(f"   Date range: {trainer.df['date'].min()} to {trainer.df['date'].max()}")
    
    # Train models
    trainer.train_temperature_model()
    trainer.train_rain_model()
    
    # Save models
    trainer.save_models()
    
    print("\n" + "="*50)
    print("🎉 TRAINING COMPLETE! Run 'python app.py' to start the web app")
    print("="*50)