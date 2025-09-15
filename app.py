import os
import traceback
import json
from pathlib import Path
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
import warnings
warnings.filterwarnings('ignore')

# Configuration
DATA_PATH = os.environ.get("DATA_PATH", "combined_health_dataset_1000.csv")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

# Model paths
RF_PATH = MODEL_DIR / "rf_model.pkl"
LR_PATH = MODEL_DIR / "lr_model.pkl"
SCALER_PATH = MODEL_DIR / "scaler.pkl"
ENCODERS_PATH = MODEL_DIR / "encoders.pkl"
FEATURES_PATH = MODEL_DIR / "features.pkl"

app = Flask(__name__, static_folder=".", template_folder=".")
CORS(app)

class HealthPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = []
        self.numeric_features = []
        self.categorical_features = []
        
    def fit(self, X):
        """Fit preprocessor on training data"""
        self.feature_names = X.columns.tolist()
        
        # Identify numeric and categorical columns
        self.numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()
        
        # Fit label encoders for categorical features
        for col in self.categorical_features:
            le = LabelEncoder()
            # Handle missing values by adding 'Unknown' category
            values = X[col].fillna('Unknown').astype(str)
            le.fit(values)
            self.label_encoders[col] = le
        
        # Fit scaler on numeric features
        if self.numeric_features:
            numeric_data = X[self.numeric_features].fillna(X[self.numeric_features].median())
            self.scaler.fit(numeric_data)
    
    def transform(self, X):
        """Transform data using fitted preprocessor"""
        X_processed = X.copy()
        
        # Handle missing columns by adding them with NaN
        for col in self.feature_names:
            if col not in X_processed.columns:
                X_processed[col] = np.nan
        
        # Reorder columns to match training data
        X_processed = X_processed[self.feature_names]
        
        # Transform categorical features
        for col in self.categorical_features:
            if col in X_processed.columns:
                # Handle unseen categories
                values = X_processed[col].fillna('Unknown').astype(str)
                # Map unseen categories to 'Unknown'
                known_categories = set(self.label_encoders[col].classes_)
                values = values.apply(lambda x: x if x in known_categories else 'Unknown')
                X_processed[col] = self.label_encoders[col].transform(values)
        
        # Transform numeric features
        if self.numeric_features:
            # Fill missing values with median from training
            for col in self.numeric_features:
                if col in X_processed.columns:
                    X_processed[col] = pd.to_numeric(X_processed[col], errors='coerce')
            
            numeric_data = X_processed[self.numeric_features].fillna(0)  # Simple imputation
            X_processed[self.numeric_features] = self.scaler.transform(numeric_data)
        
        return X_processed
    
    def save(self):
        """Save preprocessor components"""
        joblib.dump(self.scaler, SCALER_PATH)
        joblib.dump(self.label_encoders, ENCODERS_PATH)
        joblib.dump(self.feature_names, FEATURES_PATH)
    
    def load(self):
        """Load preprocessor components"""
        self.scaler = joblib.load(SCALER_PATH)
        self.label_encoders = joblib.load(ENCODERS_PATH)
        self.feature_names = joblib.load(FEATURES_PATH)
        
        # Reconstruct feature types
        if os.path.exists(DATA_PATH):
            try:
                sample_df = pd.read_csv(DATA_PATH, nrows=5)
                self.numeric_features = sample_df.select_dtypes(include=[np.number]).columns.tolist()
                self.categorical_features = sample_df.select_dtypes(include=['object', 'category']).columns.tolist()
            except:
                # Fallback to default feature types
                pass

def create_sample_dataset():
    """Create a sample dataset for demo purposes"""
    np.random.seed(42)
    n_samples = 100
    
    data = {
        'age': np.random.randint(25, 80, n_samples),
        'gender': np.random.choice(['Male', 'Female'], n_samples),
        'systolic_bp': np.random.randint(110, 180, n_samples),
        'diastolic_bp': np.random.randint(70, 120, n_samples),
        'fasting_glucose': np.random.randint(80, 200, n_samples),
        'heart_rate': np.random.randint(60, 100, n_samples),
        'bmi': np.random.uniform(18.5, 35, n_samples),
        'exercise_hours': np.random.uniform(0, 10, n_samples),
        'sleep_hours': np.random.uniform(5, 9, n_samples),
        'smoking_status': np.random.choice(['never', 'former', 'current'], n_samples),
        'alcohol_intake': np.random.randint(0, 20, n_samples),
        'stress_level': np.random.randint(1, 10, n_samples),
        'existing_conditions_count': np.random.randint(0, 3, n_samples),
        'current_medications_count': np.random.randint(0, 5, n_samples),
        'family_history_diabetes': np.random.choice([0, 1], n_samples),
        'family_history_heart': np.random.choice([0, 1], n_samples),
        'diet_quality_score': np.random.randint(1, 10, n_samples),
        'diet_quality': np.random.choice(['Poor', 'Average', 'Good'], n_samples),
        'daily_steps': np.random.randint(2000, 15000, n_samples)
    }
    
    df = pd.DataFrame(data)
    df.to_csv(DATA_PATH, index=False)
    print(f"Sample dataset created with {n_samples} records")
    return df

def create_target_variable(df):
    """Create hypertension target based on blood pressure"""
    # Hypertension: systolic >= 140 OR diastolic >= 90
    hypertension = ((df['systolic_bp'] >= 140) | (df['diastolic_bp'] >= 90)).astype(int)
    return hypertension

def train_models():
    """Train and save models"""
    print("Training models...")
    
    # Load or create dataset
    if not os.path.exists(DATA_PATH):
        print("Dataset not found. Creating sample dataset...")
        df = create_sample_dataset()
    else:
        df = pd.read_csv(DATA_PATH)
    
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    
    # Create target variable
    y = create_target_variable(df)
    
    # Remove target-related columns and ID columns
    exclude_cols = ['patient_id', 'hypertension_risk', 'diabetes_risk', 'heart_disease_risk']
    X = df.drop(columns=[col for col in exclude_cols if col in df.columns], errors='ignore')
    
    print(f"Features shape: {X.shape}")
    print(f"Target distribution: {y.value_counts().to_dict()}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Initialize and fit preprocessor
    preprocessor = HealthPreprocessor()
    preprocessor.fit(X_train)
    
    # Transform data
    X_train_processed = preprocessor.transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    
    # Train models
    print("Training Random Forest...")
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
    rf_model.fit(X_train_processed, y_train)
    
    print("Training Logistic Regression...")
    lr_model = LogisticRegression(random_state=42, max_iter=1000)
    lr_model.fit(X_train_processed, y_train)
    
    # Evaluate models
    rf_acc = accuracy_score(y_test, rf_model.predict(X_test_processed))
    lr_acc = accuracy_score(y_test, lr_model.predict(X_test_processed))
    
    print(f"XGBOOSTAccuracy: {rf_acc:.3f}")
    print(f"Logistic Regression Accuracy: {lr_acc:.3f}")
    
    # Save models and preprocessor
    joblib.dump(rf_model, RF_PATH)
    joblib.dump(lr_model, LR_PATH)
    preprocessor.save()
    
    print("Models saved successfully!")
    return rf_model, lr_model, preprocessor

def load_models():
    """Load trained models and preprocessor"""
    # Check if all model files exist
    model_files = [RF_PATH, LR_PATH, SCALER_PATH, ENCODERS_PATH, FEATURES_PATH]
    
    if not all(f.exists() for f in model_files):
        print("Model files not found. Training new models...")
        return train_models()
    
    try:
        print("Loading existing models...")
        rf_model = joblib.load(RF_PATH)
        lr_model = joblib.load(LR_PATH)
        
        preprocessor = HealthPreprocessor()
        preprocessor.load()
        
        print("Models loaded successfully!")
        return rf_model, lr_model, preprocessor
    
    except Exception as e:
        print(f"Error loading models: {e}")
        print("Training new models...")
        return train_models()

# Global model cache
MODELS = {}

def get_models():
    """Get models (load if not cached)"""
    if not MODELS:
        rf_model, lr_model, preprocessor = load_models()
        MODELS['rf'] = rf_model
        MODELS['lr'] = lr_model
        MODELS['preprocessor'] = preprocessor
    
    return MODELS['rf'], MODELS['lr'], MODELS['preprocessor']

def map_frontend_to_dataset(form_data):
    """Map frontend form data to dataset column names"""
    # Create row with basic structure
    row_data = {}
    
    # Direct mappings
    direct_mappings = {
        'age': 'age',
        'systolic': 'systolic_bp',
        'diastolic': 'diastolic_bp',
        'glucose': 'fasting_glucose',
        'heartRate': 'heart_rate',
        'exercise': 'exercise_hours',
        'sleep': 'sleep_hours',
        'smoking': 'smoking_status',
        'alcohol': 'alcohol_intake',
        'stress': 'stress_level'
    }
    
    # Apply direct mappings
    for form_key, dataset_col in direct_mappings.items():
        if form_key in form_data and form_data[form_key] not in ['', None]:
            row_data[dataset_col] = form_data[form_key]
    
    # Handle gender mapping
    if 'gender' in form_data:
        row_data['gender'] = form_data['gender']
    
    # Calculate BMI if weight and height are provided
    if 'weight' in form_data and 'height' in form_data:
        try:
            weight_lbs = float(form_data['weight'])
            height_inches = float(form_data['height'])
            
            # Convert to metric and calculate BMI
            weight_kg = weight_lbs * 0.453592
            height_m = height_inches * 0.0254
            
            if height_m > 0:
                bmi = weight_kg / (height_m ** 2)
                row_data['bmi'] = round(bmi, 2)
        except (ValueError, ZeroDivisionError):
            row_data['bmi'] = 25.0  # Default BMI
    else:
        row_data['bmi'] = 25.0
    
    # Handle conditions - count selected conditions
    if 'conditions' in form_data:
        if isinstance(form_data['conditions'], list):
            row_data['existing_conditions_count'] = len(form_data['conditions'])
        else:
            row_data['existing_conditions_count'] = 1 if form_data['conditions'] else 0
    else:
        row_data['existing_conditions_count'] = 0
    
    # Handle medications - count words as simple proxy
    if 'medications' in form_data and form_data['medications']:
        med_count = len(str(form_data['medications']).split(','))
        row_data['current_medications_count'] = min(med_count, 10)
    else:
        row_data['current_medications_count'] = 0
    
    # Add default values for missing columns
    defaults = {
        'family_history_diabetes': 0,
        'family_history_heart': 0,
        'diet_quality_score': 5,
        'diet_quality': 'Average',
        'daily_steps': 5000
    }
    
    for col, default_val in defaults.items():
        if col not in row_data:
            row_data[col] = default_val
    
    return pd.DataFrame([row_data])

@app.route('/', methods=['GET'])
def index():
    """Serve the main HTML page"""
    return send_from_directory('.', 'wellness_assistant.html')

def calculate_diabetes_risk(form_data, input_df):
    """Calculate diabetes risk based on form data"""
    age = form_data.get('age', 30)
    glucose = form_data.get('glucose', 100)
    systolic = form_data.get('systolic', 120)
    bmi = input_df.get('bmi', [25]).iloc[0] if 'bmi' in input_df.columns else 25
    exercise = form_data.get('exercise', 5)
    
    risk = 0
    if age > 45: risk += 20
    if glucose > 125: risk += 30
    if bmi > 25: risk += 15
    if bmi > 30: risk += 25
    if systolic > 140: risk += 20
    if exercise < 3: risk += 15
    
    conditions = form_data.get('conditions', [])
    if 'diabetes' in conditions: risk += 50
    
    return min(risk, 100)

def calculate_hypertension_risk(form_data, input_df):
    """Calculate hypertension risk based on form data"""
    age = form_data.get('age', 30)
    systolic = form_data.get('systolic', 120)
    diastolic = form_data.get('diastolic', 80)
    bmi = input_df.get('bmi', [25]).iloc[0] if 'bmi' in input_df.columns else 25
    alcohol = form_data.get('alcohol', 2)
    smoking = form_data.get('smoking', 'never')
    
    risk = 0
    if age > 40: risk += 15
    if systolic > 130: risk += 25
    if diastolic > 85: risk += 20
    if bmi > 25: risk += 15
    if alcohol > 14: risk += 10
    if smoking == 'current': risk += 20
    
    conditions = form_data.get('conditions', [])
    if 'hypertension' in conditions: risk += 60
    
    return min(risk, 100)

def calculate_heart_disease_risk(form_data, input_df):
    """Calculate heart disease risk based on form data"""
    age = form_data.get('age', 30)
    gender = form_data.get('gender', 'male')
    systolic = form_data.get('systolic', 120)
    bmi = input_df.get('bmi', [25]).iloc[0] if 'bmi' in input_df.columns else 25
    exercise = form_data.get('exercise', 5)
    smoking = form_data.get('smoking', 'never')
    stress = form_data.get('stress', 5)
    
    risk = 0
    if age > 50: risk += 20
    if gender == 'male' and age > 45: risk += 15
    if gender == 'female' and age > 55: risk += 15
    if systolic > 140: risk += 25
    if bmi > 30: risk += 20
    if exercise < 3: risk += 15
    if smoking == 'current': risk += 30
    if stress > 7: risk += 10
    
    conditions = form_data.get('conditions', [])
    if 'heart_disease' in conditions: risk += 70
    if 'diabetes' in conditions: risk += 25
    if 'high_cholesterol' in conditions: risk += 20
    
    return min(risk, 100)

def get_risk_category(risk_score):
    """Get risk category and class name"""
    if risk_score < 30: 
        return {'level': 'LOW', 'class': 'risk-low'}
    elif risk_score < 60: 
        return {'level': 'MODERATE', 'class': 'risk-moderate'}
    else: 
        return {'level': 'HIGH', 'class': 'risk-high'}

@app.route('/api/predict', methods=['POST'])
def predict():
    """API endpoint for health risk prediction"""
    try:
        # Get form data
        form_data = request.get_json()
        if not form_data:
            return jsonify({'success': False, 'error': 'No data provided'}), 400
        
        print(f"Received form data: {form_data}")
        
        # Map frontend data to dataset format for BMI calculation
        input_df = map_frontend_to_dataset(form_data)
        print(f"Mapped input data: {input_df.to_dict('records')[0]}")
        
        # Calculate individual risk scores
        diabetes_risk = calculate_diabetes_risk(form_data, input_df)
        hypertension_risk = calculate_hypertension_risk(form_data, input_df)
        heart_risk = calculate_heart_disease_risk(form_data, input_df)
        
        # Get risk categories
        diabetes_cat = get_risk_category(diabetes_risk)
        hypertension_cat = get_risk_category(hypertension_risk)
        heart_cat = get_risk_category(heart_risk)
        
        # Generate recommendations based on risks
        recommendations = []
        
        if diabetes_risk > 40:
            recommendations.append({
                'icon': '🥗',
                'title': 'Diabetes-Friendly Diet',
                'description': 'Focus on low-glycemic foods, whole grains, and lean proteins. Limit refined sugars.',
                'priority': 'high'
            })
            
        if hypertension_risk > 40:
            recommendations.append({
                'icon': '🧂',
                'title': 'Low-Sodium Diet', 
                'description': 'Reduce sodium intake to less than 2,300mg daily. Use herbs and spices for flavor.',
                'priority': 'high'
            })
            
        if form_data.get('exercise', 5) < 3:
            recommendations.append({
                'icon': '🏃‍♀️',
                'title': 'Increase Physical Activity',
                'description': 'Aim for at least 150 minutes of moderate aerobic activity weekly.',
                'priority': 'high'
            })
            
        # Calculate BMI for weight recommendations
        bmi = input_df.get('bmi', [25]).iloc[0] if 'bmi' in input_df.columns else 25
        if bmi > 25:
            recommendations.append({
                'icon': '⚖️',
                'title': 'Weight Management',
                'description': 'Focus on gradual weight loss through balanced diet and exercise.',
                'priority': 'medium'
            })
            
        if form_data.get('stress', 5) > 6:
            recommendations.append({
                'icon': '🧘‍♀️',
                'title': 'Stress Management',
                'description': 'Practice meditation, deep breathing, or yoga to reduce stress levels.',
                'priority': 'medium'
            })
            
        # Generate AI explanation
        age = form_data.get('age', 30)
        explanation = f"Our AI analyzed your health profile considering multiple risk factors:\n\n"
        explanation += f"📊 Key Factors: Age {age}, BMI {bmi:.1f}, BP {form_data.get('systolic', 'N/A')}/{form_data.get('diastolic', 'N/A')}\n\n"
        explanation += f"Risk Assessment:\n• Diabetes: {diabetes_risk:.0f}% - {diabetes_cat['level']}\n"
        explanation += f"• Hypertension: {hypertension_risk:.0f}% - {hypertension_cat['level']}\n"
        explanation += f"• Heart Disease: {heart_risk:.0f}% - {heart_cat['level']}"
        
        max_risk = max(diabetes_risk, hypertension_risk, heart_risk)
        if max_risk > 60:
            explanation += "\n\n⚠️ High risk factors detected. Please consult your healthcare provider."
        elif max_risk > 30:
            explanation += "\n\n💡 Consider lifestyle modifications to reduce risk factors."
        else:
            explanation += "\n\n✅ Your risk levels are relatively low. Keep up the healthy habits!"
        
        response = {
            'success': True,
            'risks': {
                'diabetes': {
                    'score': diabetes_risk,
                    'level': diabetes_cat['level'],
                    'class': diabetes_cat['class']
                },
                'hypertension': {
                    'score': hypertension_risk,
                    'level': hypertension_cat['level'],
                    'class': hypertension_cat['class']
                },
                'heart_disease': {
                    'score': heart_risk,
                    'level': heart_cat['level'],
                    'class': heart_cat['class']
                }
            },
            'recommendations': recommendations,
            'explanation': explanation,
            'input_summary': {
                'age': form_data.get('age'),
                'bmi': round(bmi, 1) if bmi else None,
                'systolic_bp': form_data.get('systolic'),
                'diastolic_bp': form_data.get('diastolic')
            }
        }
        
        print(f"Prediction response: {response}")
        return jsonify(response)
        
    except Exception as e:
        error_msg = f"Prediction error: {str(e)}"
        print(error_msg)
        print(traceback.format_exc())
        return jsonify({
            'success': False,
            'error': error_msg
        }), 500

@app.route('/api/test', methods=['GET'])
def test():
    """Test endpoint to verify server is running"""
    return jsonify({'success': True, 'message': 'Server is running'})

@app.route('/api/model-info', methods=['GET'])
def model_info():
    """Get information about loaded models"""
    try:
        rf_model, lr_model, preprocessor = get_models()
        
        return jsonify({
            'success': True,
            'features': preprocessor.feature_names,
            'n_features': len(preprocessor.feature_names),
            'models': ['Random Forest', 'Logistic Regression'],
            'numeric_features': getattr(preprocessor, 'numeric_features', []),
            'categorical_features': getattr(preprocessor, 'categorical_features', [])
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.errorhandler(404)
def not_found(e):
    return jsonify({'success': False, 'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def internal_error(e):
    return jsonify({'success': False, 'error': 'Internal server error'}), 500

if __name__ == '__main__':
    print("Starting AI Wellness Assistant...")
    print(f"Looking for dataset at: {DATA_PATH}")
    
    # Initialize models on startup
    try:
        get_models()
        print("Models initialized successfully!")
    except Exception as e:
        print(f"Warning: Could not initialize models on startup: {e}")
    
    print("Server starting on http://localhost:5001")
    app.run(debug=True, host='0.0.0.0', port=5001)