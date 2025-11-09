"""
Setup script for Judicial Outcome Prediction System
Run this script to set up the project environment
"""

import os
import subprocess
import sys

def install_requirements():
    """Install required packages"""
    print("Installing required packages...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print(" Requirements installed successfully!")
    except subprocess.CalledProcessError:
        print(" Error installing requirements. Please install manually.")

def create_directories():
    """Create necessary directories"""
    directories = [
        'data/processed',
        'models',
        'static/images',
        'logs'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f" Created directory: {directory}")

def download_nltk_data():
    """Download required NLTK data"""
    print("Downloading NLTK data...")
    try:
        import nltk
        nltk.download('punkt', quiet=True)
        nltk.download('stopwords', quiet=True)
        print(" NLTK data downloaded successfully!")
    except Exception as e:
        print(f" Warning: Could not download NLTK data: {e}")

def main():
    print(" Setting up Judicial Outcome Prediction System...")
    print("=" * 50)
    
    # Create directories
    create_directories()
    
    # Install requirements
    install_requirements()
    
    # Download NLTK data
    download_nltk_data()
    
    print("\n" + "=" * 50)
    print(" Setup completed successfully!")
    print("\nNext steps:")
    print("1. Place your dataset in data/judicial_data.csv")
    print("2. Run: python src/preprocessing.py")
    print("3. Run: python src/model_training.py")
    print("4. Run: python src/app.py")
    print("\nFor sample data format, check: data/sample_dataset_template.csv")

if __name__ == "__main__":
    main()