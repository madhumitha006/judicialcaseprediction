# Judicial Outcome Prediction System

## Project Overview
An AI/ML system that predicts judicial outcomes based on case features using machine learning algorithms.

## Project Structure
```
JUDICIAL OUTCOME/
├── data/                   # Dataset storage
├── src/                    # Source code
│   ├── preprocessing.py    # Data preprocessing
│   ├── model_training.py   # Model training
│   ├── prediction.py       # Prediction functions
│   └── app.py             # Flask web application
├── models/                 # Trained models
├── templates/              # HTML templates
├── static/                 # CSS, JS files
├── requirements.txt        # Dependencies
└── README.md              # Project documentation
```

## Setup Instructions
1. Install dependencies: `pip install -r requirements.txt`
2. Place your dataset in the `data/` folder
3. Run preprocessing: `python src/preprocessing.py`
4. Train model: `python src/model_training.py`
5. Start web app: `python src/app.py`

## Features
- Data preprocessing and cleaning
- Multiple ML algorithms (Random Forest, SVM, Logistic Regression)
- Model evaluation and comparison
- Web interface for predictions
- Visualization of results
