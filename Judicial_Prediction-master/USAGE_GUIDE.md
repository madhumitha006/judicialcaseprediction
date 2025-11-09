# Judicial Outcome Prediction System - Usage Guide

## 🚀 Quick Start

### 1. Setup Environment
```bash
# Run setup script
python setup.py

# Or install manually
pip install -r requirements.txt
```

### 2. Prepare Your Dataset
- Place your dataset as `data/judicial_data.csv`
- Use the format shown in `data/sample_dataset_template.csv`
- Required columns:
  - `case_type`: Type of case (criminal, civil, family, commercial)
  - `judge_experience`: Years of judge experience
  - `case_complexity`: Complexity level (low, medium, high)
  - `defendant_age`: Age of defendant
  - `evidence_strength`: Strength of evidence (weak, moderate, strong)
  - `lawyer_experience`: Years of lawyer experience
  - `case_duration`: Duration in days
  - `previous_convictions`: Number of previous convictions
  - `outcome`: Target variable (guilty/not_guilty, plaintiff_wins/defendant_wins, etc.)

### 3. Run the Pipeline

#### Step 1: Data Preprocessing
```bash
cd src
python preprocessing.py
```
This will:
- Clean and preprocess your data
- Handle missing values
- Encode categorical variables
- Split into train/test sets
- Save processed data in `data/processed/`

#### Step 2: Model Training
```bash
python model_training.py
```
This will:
- Train Random Forest, SVM, and Logistic Regression models
- Perform hyperparameter tuning
- Evaluate model performance
- Save trained models in `models/`
- Generate performance visualizations

#### Step 3: Start Web Application
```bash
python app.py
```
- Open browser to `http://localhost:5000`
- Use the web interface to make predictions

## 📊 Dataset Requirements

### Minimum Dataset Size
- At least 100 samples for basic functionality
- 1000+ samples recommended for better accuracy

### Data Format
Your CSV should have these columns (exact names):
```
case_id,case_type,judge_experience,case_complexity,defendant_age,evidence_strength,lawyer_experience,case_duration,previous_convictions,outcome
```

### Sample Data Values
- **case_type**: criminal, civil, family, commercial
- **judge_experience**: 0-50 (years)
- **case_complexity**: low, medium, high
- **defendant_age**: 18-100
- **evidence_strength**: weak, moderate, strong
- **lawyer_experience**: 0-50 (years)
- **case_duration**: 1-3650 (days)
- **previous_convictions**: 0-20
- **outcome**: Your target labels (e.g., guilty, not_guilty)

## 🔧 Customization

### Adding New Features
1. Update `preprocessing.py` to handle new columns
2. Modify the web form in `templates/predict.html`
3. Update the prediction function in `src/prediction.py`

### Changing Models
Edit `model_training.py` to:
- Add new algorithms
- Modify hyperparameters
- Change evaluation metrics

### UI Customization
- Modify templates in `templates/`
- Update styles in `static/style.css`
- Add new routes in `src/app.py`

## 📈 Model Performance

### Evaluation Metrics
- Accuracy Score
- Classification Report (Precision, Recall, F1-Score)
- Confusion Matrix
- Cross-validation Scores

### Model Selection
The system automatically selects the best performing model based on accuracy.

## 🌐 Web Interface Features

### Home Page
- System overview
- Navigation to different sections

### Prediction Page
- Input form for case details
- Real-time prediction results
- Confidence scores

### Feature Analysis
- Interactive charts showing feature importance
- Detailed analysis of influential factors

### About Page
- Technical details
- Model information
- Disclaimers

## 🔍 API Usage

### REST API Endpoint
```bash
POST /api/predict
Content-Type: application/json

{
    "case_type": "criminal",
    "judge_experience": 15,
    "case_complexity": "medium",
    "defendant_age": 35,
    "evidence_strength": "strong",
    "lawyer_experience": 10,
    "case_duration": 180,
    "previous_convictions": 2
}
```

### Response Format
```json
{
    "success": true,
    "prediction": "guilty",
    "confidence": 0.85,
    "probabilities": [0.15, 0.85]
}
```

## 🛠️ Troubleshooting

### Common Issues

1. **"Dataset not found"**
   - Ensure your dataset is at `data/judicial_data.csv`
   - Check file permissions

2. **"Model not loaded"**
   - Run `model_training.py` first
   - Check if `models/best_model.pkl` exists

3. **"Preprocessing failed"**
   - Verify dataset format matches template
   - Check for missing required columns

4. **Web app not starting**
   - Ensure Flask is installed
   - Check if port 5000 is available

### Performance Tips
- Use more training data for better accuracy
- Feature engineering can improve results
- Regular model retraining with new data

## 📝 File Structure
```
JUDICIAL OUTCOME/
├── data/
│   ├── judicial_data.csv          # Your dataset
│   ├── processed/                 # Processed data
│   └── sample_dataset_template.csv
├── src/
│   ├── preprocessing.py           # Data preprocessing
│   ├── model_training.py          # Model training
│   ├── prediction.py              # Prediction logic
│   └── app.py                     # Web application
├── models/                        # Trained models
├── templates/                     # HTML templates
├── static/                        # CSS, JS files
├── requirements.txt               # Dependencies
├── setup.py                       # Setup script
└── README.md                      # Project documentation
```

## 🎯 Next Steps
1. Collect and prepare your judicial dataset
2. Run the preprocessing pipeline
3. Train and evaluate models
4. Deploy the web application
5. Customize for your specific use case

For questions or issues, refer to the code comments or create an issue in the project repository.