import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, RandomForestClassifier
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.svm import SVR, SVC
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error, accuracy_score, f1_score, classification_report, confusion_matrix
import json
import os


def _select_model(name, task, params=None):
    """Select and instantiate a model with optional hyperparameters."""
    if params is None:
        params = {}
    
    if task == "regression":
        if name == "LinearRegression":
            return LinearRegression(**params)
        if name == "Ridge":
            return Ridge(**params)
        if name == "Lasso":
            return Lasso(**params)
        if name == "RandomForestRegressor":
            return RandomForestRegressor(random_state=42, **params)
        if name == "GradientBoostingRegressor":
            return GradientBoostingRegressor(random_state=42, **params)
        if name == "DecisionTreeRegressor":
            return DecisionTreeRegressor(random_state=42, **params)
        if name == "SVR":
            return SVR(**params)
    else:
        if name == "LogisticRegression":
            return LogisticRegression(max_iter=1000, random_state=42, **params)
        if name == "RandomForestClassifier":
            return RandomForestClassifier(random_state=42, **params)
        if name == "DecisionTreeClassifier":
            return DecisionTreeClassifier(random_state=42, **params)
        if name == "SVC":
            return SVC(random_state=42, **params)


def get_default_param_grid(model_name, task):
    """Get default parameter grid for hyperparameter tuning."""
    if task == "regression":
        if model_name == "RandomForestRegressor":
            return {
                'model__n_estimators': [50, 100, 200],
                'model__max_depth': [None, 10, 20, 30],
                'model__min_samples_split': [2, 5, 10]
            }
        elif model_name == "GradientBoostingRegressor":
            return {
                'model__n_estimators': [50, 100, 200],
                'model__learning_rate': [0.01, 0.1, 0.2],
                'model__max_depth': [3, 5, 7]
            }
        elif model_name == "Ridge":
            return {'model__alpha': [0.1, 1.0, 10.0, 100.0]}
        elif model_name == "Lasso":
            return {'model__alpha': [0.001, 0.01, 0.1, 1.0]}
    else:
        if model_name == "RandomForestClassifier":
            return {
                'model__n_estimators': [50, 100, 200],
                'model__max_depth': [None, 10, 20],
                'model__min_samples_split': [2, 5, 10]
            }
        elif model_name == "LogisticRegression":
            return {
                'model__C': [0.01, 0.1, 1.0, 10.0],
                'model__penalty': ['l2']
            }
        elif model_name == "SVC":
            return {
                'model__C': [0.1, 1.0, 10.0],
                'model__kernel': ['rbf', 'linear']
            }
    return {}



def create_pipeline_and_model(df, feature_cols, task, model_name, params=None):
    """Create a preprocessing pipeline with the specified model."""
    X = df[feature_cols]

    # identify numeric and categorical
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_cols),
            ('cat', categorical_transformer, categorical_cols)
        ]
    )

    model = _select_model(model_name, task, params)

    pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('model', model)])
    param_grid = get_default_param_grid(model_name, task)
    
    return pipeline, param_grid


def train_and_evaluate(df, features, target, model_name, test_size=0.2, random_state=42, use_tuning=False, cv_folds=5):
    """Train a model with optional hyperparameter tuning and return pipeline, metrics."""
    task = 'regression' if pd.api.types.is_numeric_dtype(df[target]) else 'classification'
    
    # Drop rows with missing target
    df_clean = df.dropna(subset=[target])
    
    X = df_clean[features]
    y = df_clean[target]
    
    # Check for sufficient data
    if len(df_clean) < 10:
        raise ValueError(f"Insufficient data: only {len(df_clean)} rows after dropping missing target values.")

    pipeline = create_pipeline_and_model(df_clean, features, task, model_name)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)

    if use_tuning:
        param_grid = get_default_param_grid(model_name, task)
        if param_grid:
            scoring = 'neg_mean_squared_error' if task == 'regression' else 'accuracy'
            grid_search = GridSearchCV(pipeline, param_grid, cv=cv_folds, scoring=scoring, n_jobs=-1)
            grid_search.fit(X_train, y_train)
            pipeline = grid_search.best_estimator_
            best_params = grid_search.best_params_
        else:
            pipeline.fit(X_train, y_train)
            best_params = {}
    else:
        pipeline.fit(X_train, y_train)
        best_params = {}

    preds = pipeline.predict(X_test)

    metrics = {'model': model_name, 'test_size': test_size, 'cv_folds': cv_folds if use_tuning else None}
    
    if task == 'regression':
        metrics['rmse'] = np.sqrt(mean_squared_error(y_test, preds))
        metrics['mae'] = mean_absolute_error(y_test, preds)
        metrics['r2'] = r2_score(y_test, preds)
    else:
        metrics['accuracy'] = accuracy_score(y_test, preds)
        metrics['f1'] = f1_score(y_test, preds, average='weighted')
        # Store confusion matrix
        cm = confusion_matrix(y_test, preds)
        metrics['confusion_matrix'] = cm.tolist()
        
    if use_tuning and best_params:
        metrics['best_params'] = str(best_params)

    return pipeline, pipeline.named_steps['model'], pd.DataFrame([metrics]), y_test, preds


def predict_dataframe(pipeline, df):
    """Make predictions on a dataframe using a trained pipeline."""
    preds = pipeline.predict(df)
    return preds


def save_model(pipeline, model_name, metadata=None):
    """Save a trained pipeline with metadata."""
    import joblib
    os.makedirs("saved_models", exist_ok=True)
    
    model_path = f"saved_models/{model_name}.joblib"
    joblib.dump(pipeline, model_path)
    
    if metadata:
        meta_path = f"saved_models/{model_name}_metadata.json"
        with open(meta_path, 'w') as f:
            json.dump(metadata, f, indent=2)
    
    return model_path


def load_model(model_name):
    """Load a saved pipeline and its metadata."""
    import joblib
    model_path = f"saved_models/{model_name}.joblib"
    pipeline = joblib.load(model_path)
    
    metadata = None
    meta_path = f"saved_models/{model_name}_metadata.json"
    if os.path.exists(meta_path):
        with open(meta_path, 'r') as f:
            metadata = json.load(f)
    
    return pipeline, metadata


def list_saved_models():
    """List all saved models."""
    if not os.path.exists("saved_models"):
        return []
    
    models = []
    for file in os.listdir("saved_models"):
        if file.endswith(".joblib"):
            model_name = file.replace(".joblib", "")
            models.append(model_name)
    
    return sorted(models)


def get_feature_importance(pipeline, feature_names):
    """Extract feature importance from tree-based models."""
    model = pipeline.named_steps['model']
    
    if hasattr(model, 'feature_importances_'):
        # Get feature names after preprocessing
        preprocessor = pipeline.named_steps['preprocessor']
        
        # Get transformed feature names
        try:
            feature_names_out = preprocessor.get_feature_names_out()
            importances = model.feature_importances_
            
            importance_df = pd.DataFrame({
                'feature': feature_names_out,
                'importance': importances
            }).sort_values('importance', ascending=False)
            
            return importance_df
        except:
            return None
    
    return None
