import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, GridSearchCV
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os

class JudicialModelTrainer:
    def __init__(self):
        self.models = {}
        self.best_model = None
        self.best_score = 0
        
    def load_processed_data(self):
        """Load preprocessed data"""
        try:
            X_train = pd.read_csv('data/processed/X_train.csv')
            X_test = pd.read_csv('data/processed/X_test.csv')
            y_train = pd.read_csv('data/processed/y_train.csv').iloc[:, 0]
            y_test = pd.read_csv('data/processed/y_test.csv').iloc[:, 0]
            
            print(f"Data loaded - Train: {X_train.shape}, Test: {X_test.shape}")
            return X_train, X_test, y_train, y_test
        except Exception as e:
            print(f"Error loading processed data: {e}")
            return None, None, None, None
    
    def train_random_forest(self, X_train, y_train):
        """Train Random Forest model"""
        print("Training Random Forest...")
        
        # Hyperparameter tuning
        param_grid = {
            'n_estimators': [100, 200],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5]
        }
        
        rf = RandomForestClassifier(random_state=42)
        grid_search = GridSearchCV(rf, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
        grid_search.fit(X_train, y_train)
        
        best_rf = grid_search.best_estimator_
        self.models['Random Forest'] = best_rf
        
        print(f"Best RF parameters: {grid_search.best_params_}")
        return best_rf
    
    def train_svm(self, X_train, y_train):
        """Train SVM model"""
        print("Training SVM...")
        
        param_grid = {
            'C': [0.1, 1, 10],
            'kernel': ['rbf', 'linear']
        }
        
        svm = SVC(random_state=42, probability=True)
        grid_search = GridSearchCV(svm, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
        grid_search.fit(X_train, y_train)
        
        best_svm = grid_search.best_estimator_
        self.models['SVM'] = best_svm
        
        print(f"Best SVM parameters: {grid_search.best_params_}")
        return best_svm
    
    def train_logistic_regression(self, X_train, y_train):
        """Train Logistic Regression model"""
        print("Training Logistic Regression...")
        
        param_grid = {
            'C': [0.1, 1, 10],
            'solver': ['liblinear', 'lbfgs']
        }
        
        lr = LogisticRegression(random_state=42, max_iter=1000)
        grid_search = GridSearchCV(lr, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
        grid_search.fit(X_train, y_train)
        
        best_lr = grid_search.best_estimator_
        self.models['Logistic Regression'] = best_lr
        
        print(f"Best LR parameters: {grid_search.best_params_}")
        return best_lr
    
    def evaluate_models(self, X_test, y_test):
        """Evaluate all trained models"""
        results = {}
        
        for name, model in self.models.items():
            y_pred = model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            results[name] = {
                'accuracy': accuracy,
                'predictions': y_pred,
                'model': model
            }
            
            print(f"\n{name} Results:")
            print(f"Accuracy: {accuracy:.4f}")
            print("Classification Report:")
            print(classification_report(y_test, y_pred))
            
            # Update best model
            if accuracy > self.best_score:
                self.best_score = accuracy
                self.best_model = model
        
        return results
    
    def plot_confusion_matrices(self, results, y_test):
        """Plot confusion matrices for all models"""
        fig, axes = plt.subplots(1, len(results), figsize=(15, 5))
        if len(results) == 1:
            axes = [axes]
        
        for i, (name, result) in enumerate(results.items()):
            cm = confusion_matrix(y_test, result['predictions'])
            sns.heatmap(cm, annot=True, fmt='d', ax=axes[i], cmap='Blues')
            axes[i].set_title(f'{name}\nAccuracy: {result["accuracy"]:.4f}')
            axes[i].set_xlabel('Predicted')
            axes[i].set_ylabel('Actual')
        
        plt.tight_layout()
        plt.savefig('models/confusion_matrices.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_model_comparison(self, results):
        """Plot model accuracy comparison"""
        models = list(results.keys())
        accuracies = [results[model]['accuracy'] for model in models]
        
        plt.figure(figsize=(10, 6))
        bars = plt.bar(models, accuracies, color=['skyblue', 'lightgreen', 'lightcoral'])
        plt.title('Model Accuracy Comparison')
        plt.ylabel('Accuracy')
        plt.ylim(0, 1)
        
        # Add accuracy values on bars
        for bar, acc in zip(bars, accuracies):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{acc:.4f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig('models/model_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def save_models(self):
        """Save all trained models"""
        os.makedirs('models', exist_ok=True)
        
        for name, model in self.models.items():
            filename = f"models/{name.lower().replace(' ', '_')}_model.pkl"
            joblib.dump(model, filename)
            print(f"Saved {name} model to {filename}")
        
        # Save best model separately
        if self.best_model is not None:
            joblib.dump(self.best_model, 'models/best_model.pkl')
            print(f"Best model saved with accuracy: {self.best_score:.4f}")

def main():
    trainer = JudicialModelTrainer()
    
    # Load processed data
    X_train, X_test, y_train, y_test = trainer.load_processed_data()
    if X_train is None:
        print("Please run preprocessing.py first to prepare the data")
        return
    
    # Train models
    trainer.train_random_forest(X_train, y_train)
    trainer.train_svm(X_train, y_train)
    trainer.train_logistic_regression(X_train, y_train)
    
    # Evaluate models
    results = trainer.evaluate_models(X_test, y_test)
    
    # Create visualizations
    trainer.plot_confusion_matrices(results, y_test)
    trainer.plot_model_comparison(results)
    
    # Save models
    trainer.save_models()
    
    print("\nModel training completed successfully!")
    print(f"Best model accuracy: {trainer.best_score:.4f}")

if __name__ == "__main__":
    main()