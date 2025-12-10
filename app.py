import os
import pickle
import json
import uuid
from io import BytesIO
import warnings

from flask import Flask, render_template, request, redirect, url_for, session, send_file
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.impute import SimpleImputer

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")

app = Flask(__name__)
app.secret_key = 'your-secret-key-change-in-production'
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MODEL_FOLDER'] = 'models'
app.config['STATIC_FOLDER'] = 'static/plots'

# Create necessary directories
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['MODEL_FOLDER'], exist_ok=True)
os.makedirs(app.config['STATIC_FOLDER'], exist_ok=True)


def infer_col_types(df):
    """Infer numeric and categorical columns"""
    num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    cat = [c for c in df.columns if c not in num]
    return num, cat


def generate_correlation_plot(df, num_cols):
    """Generate correlation heatmap and save to static folder"""
    if not num_cols or len(num_cols) < 2:
        return None
    
    plot_id = str(uuid.uuid4())
    plot_path = os.path.join(app.config['STATIC_FOLDER'], f'corr_{plot_id}.png')
    
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(df[num_cols].corr(), annot=True, cmap="coolwarm", ax=ax)
    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close()
    
    return f'plots/corr_{plot_id}.png'


@app.route('/')
def index():
    """Upload page"""
    session.clear()  # Clear any previous session data
    return render_template('upload.html')


@app.route('/download_template')
def download_template():
    """Generate and download sample CSV"""
    sample = pd.DataFrame({
        'Price': [100000, 150000, 200000],
        'Area': [1200, 900, 1500],
        'Bedrooms': [3, 2, 4],
        'Bathrooms': [2, 1, 2],
        'Status': ['clear', 'not_clear', 'clear']
    })
    
    output = BytesIO()
    sample.to_csv(output, index=False)
    output.seek(0)
    
    return send_file(output, mimetype='text/csv', as_attachment=True, download_name='sample.csv')


@app.route('/upload', methods=['POST'])
def upload_file():
    """Handle CSV upload and display configuration page"""
    if 'file' not in request.files:
        return redirect(url_for('index'))
    
    file = request.files['file']
    if file.filename == '':
        return redirect(url_for('index'))
    
    try:
        # Read CSV with encoding fallback
        try:
            df = pd.read_csv(file)
        except:
            file.seek(0)
            df = pd.read_csv(file, encoding='latin1')
        
        # Save to temp file
        file_id = str(uuid.uuid4())
        csv_path = os.path.join(app.config['UPLOAD_FOLDER'], f'{file_id}.csv')
        df.to_csv(csv_path, index=False)
        
        # Infer column types
        num_cols, cat_cols = infer_col_types(df)
        
        # Generate correlation plot
        plot_url = generate_correlation_plot(df, num_cols)
        
        # Store in session
        session['file_id'] = file_id
        session['num_cols'] = num_cols
        session['cat_cols'] = cat_cols
        session['all_cols'] = list(df.columns)
        session['plot_url'] = plot_url
        session['shape'] = df.shape
        
        return redirect(url_for('configure'))
        
    except Exception as e:
        return f"Error loading CSV: {str(e)}", 400


@app.route('/configure')
def configure():
    """Display configuration page with preprocessing and model options"""
    if 'file_id' not in session:
        return redirect(url_for('index'))
    
    # Load DataFrame for preview
    csv_path = os.path.join(app.config['UPLOAD_FOLDER'], f"{session['file_id']}.csv")
    df = pd.read_csv(csv_path)
    
    return render_template('configure.html',
                         df_head=df.head().to_html(classes='table table-striped'),
                         num_cols=session['num_cols'],
                         cat_cols=session['cat_cols'],
                         all_cols=session['all_cols'],
                         plot_url=session.get('plot_url'),
                         shape=session['shape'])


@app.route('/preprocess', methods=['POST'])
def preprocess():
    """Apply preprocessing and update DataFrame"""
    if 'file_id' not in session:
        return redirect(url_for('index'))
    
    csv_path = os.path.join(app.config['UPLOAD_FOLDER'], f"{session['file_id']}.csv")
    df = pd.read_csv(csv_path)
    
    # Get preprocessing options
    impute_num = request.form.get('impute_num') == 'on'
    impute_cat = request.form.get('impute_cat') == 'on'
    onehot = request.form.get('onehot') == 'on'
    
    # Apply preprocessing
    if impute_num:
        nums = df.select_dtypes(include=[np.number]).columns
        if len(nums) > 0:
            df[nums] = SimpleImputer(strategy="median").fit_transform(df[nums])
    
    if impute_cat:
        cats = df.select_dtypes(exclude=[np.number]).columns
        for c in cats:
            if not df[c].empty and df[c].mode().shape[0] > 0:
                df[c] = df[c].fillna(df[c].mode()[0])
    
    if onehot:
        df = pd.get_dummies(df, drop_first=False)
    
    # Save preprocessed DataFrame
    df.to_csv(csv_path, index=False)
    
    # Update session
    num_cols, cat_cols = infer_col_types(df)
    session['num_cols'] = num_cols
    session['cat_cols'] = cat_cols
    session['all_cols'] = list(df.columns)
    
    # Regenerate correlation plot
    plot_url = generate_correlation_plot(df, num_cols)
    session['plot_url'] = plot_url
    
    return redirect(url_for('configure'))


@app.route('/train', methods=['POST'])
def train():
    """Train the model and save it"""
    if 'file_id' not in session:
        return redirect(url_for('index'))
    
    csv_path = os.path.join(app.config['UPLOAD_FOLDER'], f"{session['file_id']}.csv")
    df = pd.read_csv(csv_path)
    
    # Get selected columns
    target = request.form.get('target')
    features = request.form.getlist('features')
    
    if not target or not features:
        return "Please select target and features", 400
    
    # Prepare data
    data = df[[target] + features].dropna()
    X = data[features].values
    y = data[target].values
    
    # Train model
    model = LinearRegression()
    model.fit(X, y)
    
    # Make predictions
    preds = model.predict(X)
    
    # Calculate metrics
    rmse = mean_squared_error(y, preds) ** 0.5
    r2 = r2_score(y, preds)
    
    # Save model
    model_id = str(uuid.uuid4())
    model_path = os.path.join(app.config['MODEL_FOLDER'], f'{model_id}.pkl')
    
    model_data = {
        'model': model,
        'features': features,
        'target': target,
        'coefficients': model.coef_.tolist(),
        'intercept': float(model.intercept_),
        'rmse': rmse,
        'r2': r2
    }
    
    with open(model_path, 'wb') as f:
        pickle.dump(model_data, f)
    
    session['model_id'] = model_id
    
    # Create coefficients DataFrame
    coef_df = pd.DataFrame({
        'Feature': features,
        'Coefficient': model.coef_
    })
    
    return render_template('results.html',
                         coef_table=coef_df.to_html(classes='table table-striped', index=False),
                         r2=r2,
                         rmse=rmse,
                         intercept=model.intercept_,
                         target=target)


@app.route('/predict', methods=['GET', 'POST'])
def predict():
    """Prediction page"""
    if 'model_id' not in session:
        return redirect(url_for('index'))
    
    model_path = os.path.join(app.config['MODEL_FOLDER'], f"{session['model_id']}.pkl")
    
    with open(model_path, 'rb') as f:
        model_data = pickle.load(f)
    
    if request.method == 'GET':
        return render_template('predict.html',
                             features=model_data['features'],
                             target=model_data['target'])
    
    # POST - make prediction
    try:
        # Extract values from form
        input_values = []
        for feature in model_data['features']:
            val = float(request.form.get(feature, 0))
            input_values.append(val)
        
        # Make prediction
        X_pred = np.array([input_values])
        prediction = model_data['model'].predict(X_pred)[0]
        
        # Create input summary
        input_summary = {feature: val for feature, val in zip(model_data['features'], input_values)}
        
        return render_template('predict.html',
                             features=model_data['features'],
                             target=model_data['target'],
                             prediction=prediction,
                             input_summary=input_summary)
    
    except Exception as e:
        return f"Error making prediction: {str(e)}", 400


if __name__ == '__main__':
    app.run(debug=True, port=5000)