import pandas as pd
import numpy as np

class DataProcessor:
    def __init__(self, data_path='data/pakistan_weather_2022_2024.csv'):
        self.data_path = data_path
        self.df = None
        
    def load_data(self):
        """Load and preprocess the weather data"""
        self.df = pd.read_csv(self.data_path)
        
        # Convert time to datetime
        self.df['date'] = pd.to_datetime(self.df['time'])
        
        # Extract date features
        self.df['year'] = self.df['date'].dt.year
        self.df['month'] = self.df['date'].dt.month
        self.df['day'] = self.df['date'].dt.day
        self.df['day_of_year'] = self.df['date'].dt.dayofyear
        self.df['weekday'] = self.df['date'].dt.weekday
        self.df['is_weekend'] = self.df['weekday'].isin([5, 6]).astype(int)
        
        # Season mapping
        def get_season(month):
            if month in [12, 1, 2]:
                return 'Winter'
            elif month in [3, 4, 5]:
                return 'Spring'
            elif month in [6, 7, 8]:
                return 'Summer'
            else:
                return 'Autumn'
        
        self.df['season'] = self.df['month'].apply(get_season)
        
        # Create lag features for each city
        cities = self.df['city'].unique()
        for city in cities:
            mask = self.df['city'] == city
            self.df.loc[mask, 'temp_lag_1'] = self.df.loc[mask, 'temperature_2m_max'].shift(1)
            self.df.loc[mask, 'temp_lag_2'] = self.df.loc[mask, 'temperature_2m_max'].shift(2)
            self.df.loc[mask, 'rain_lag_1'] = self.df.loc[mask, 'precipitation_sum'].shift(1)
        
        # Drop rows with NaN values
        self.df = self.df.dropna()
        
        return self.df
    
    def get_city_data(self, city):
        """Get data for specific city"""
        return self.df[self.df['city'] == city]
    
    def get_weather_today(self, city):
        """Get today's weather for a city (latest available)"""
        city_data = self.get_city_data(city)
        latest = city_data.sort_values('date', ascending=False).iloc[0]
        return {
            'city': city,
            'date': latest['date'].strftime('%Y-%m-%d'),
            'temp_max': latest['temperature_2m_max'],
            'temp_min': latest['temperature_2m_min'],
            'temp_mean': latest['temperature_2m_mean'],
            'precipitation': latest['precipitation_sum'],
            'humidity': latest['relative_humidity_2m_mean'],
            'windspeed': latest['windspeed_10m_max'],
            'pressure': latest['pressure_msl_mean'],
            'sunshine': latest['sunshine_duration']
        }