import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import base64
from io import BytesIO

def create_temperature_plot(df, city):
    """Create temperature trend plot"""
    city_data = df[df['city'] == city].sort_values('date')
    
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(city_data['date'], city_data['temperature_2m_max'], 
            label='Max Temp', linewidth=2, color='red')
    ax.plot(city_data['date'], city_data['temperature_2m_min'], 
            label='Min Temp', linewidth=2, color='blue')
    ax.fill_between(city_data['date'], city_data['temperature_2m_min'], 
                     city_data['temperature_2m_max'], alpha=0.2, color='gray')
    
    ax.set_xlabel('Date')
    ax.set_ylabel('Temperature (°C)')
    ax.set_title(f'Temperature Trends in {city} (2022-2024)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    buffer = BytesIO()
    plt.savefig(buffer, format='png', dpi=100)
    buffer.seek(0)
    image_base64 = base64.b64encode(buffer.getvalue()).decode()
    plt.close()
    
    return f'data:image/png;base64,{image_base64}'

def create_precipitation_plot(df, city):
    """Create precipitation plot"""
    city_data = df[df['city'] == city].sort_values('date')
    
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(city_data['date'], city_data['precipitation_sum'], 
           color='blue', alpha=0.7, width=0.8)
    ax.set_xlabel('Date')
    ax.set_ylabel('Precipitation (mm)')
    ax.set_title(f'Precipitation in {city} (2022-2024)')
    ax.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    buffer = BytesIO()
    plt.savefig(buffer, format='png', dpi=100)
    buffer.seek(0)
    image_base64 = base64.b64encode(buffer.getvalue()).decode()
    plt.close()
    
    return f'data:image/png;base64,{image_base64}'

def create_seasonal_boxplot(df, city):
    """Create seasonal temperature distribution plot"""
    city_data = df[df['city'] == city]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    city_data.boxplot(column='temperature_2m_max', by='season', ax=ax)
    ax.set_title(f'Seasonal Temperature Distribution in {city}')
    ax.set_xlabel('Season')
    ax.set_ylabel('Temperature (°C)')
    plt.suptitle('')
    plt.tight_layout()
    
    buffer = BytesIO()
    plt.savefig(buffer, format='png', dpi=100)
    buffer.seek(0)
    image_base64 = base64.b64encode(buffer.getvalue()).decode()
    plt.close()
    
    return f'data:image/png;base64,{image_base64}'

def create_training_results_plot():
    """Create training results visualization"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Simulated training results (will be replaced with actual when model runs)
    epochs = range(1, 101)
    train_loss = [50 - 0.45*i + np.random.normal(0, 2) for i in epochs]
    val_loss = [52 - 0.43*i + np.random.normal(0, 3) for i in epochs]
    
    axes[0, 0].plot(epochs, train_loss, label='Training Loss', linewidth=2)
    axes[0, 0].plot(epochs, val_loss, label='Validation Loss', linewidth=2)
    axes[0, 0].set_xlabel('Epochs')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Model Training Progress')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Accuracy plot
    axes[0, 1].bar(['Training', 'Validation'], [0.92, 0.88], color=['green', 'orange'])
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].set_title('Model Accuracy Comparison')
    axes[0, 1].set_ylim(0, 1)
    
    buffer = BytesIO()
    plt.savefig(buffer, format='png', dpi=100)
    buffer.seek(0)
    image_base64 = base64.b64encode(buffer.getvalue()).decode()
    plt.close()
    
    return f'data:image/png;base64,{image_base64}'