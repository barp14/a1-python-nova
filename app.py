from flask import Flask, render_template, request, jsonify, session, redirect, url_for
import pandas as pd
import numpy as np
import os
import json
from datetime import datetime
from werkzeug.utils import secure_filename
import plotly.express as px
import plotly.graph_objects as go
import plotly.utils
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, accuracy_score, f1_score, confusion_matrix
from ml_utils import create_pipeline_and_model, save_model, load_model, list_saved_models, get_feature_importance

app = Flask(__name__)
app.secret_key = 'ml-secret-2025'
app.config["UPLOAD_FOLDER"] = 'uploads'
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024

os.makedirs('uploads', exist_ok=True)
os.makedirs('saved_models', exist_ok=True)

def load_df():
    if 'filepath' not in session:
        raise ValueError('Nenhum dataset carregado')
    return pd.read_csv(session['filepath'])

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/data')
def data_page():
    if 'current_file' not in session:
        return redirect(url_for('index'))
    return render_template('data.html')

@app.route('/visualizations')
def visualizations_page():
    if 'current_file' not in session:
        return redirect(url_for('index'))
    return render_template('visualizations.html')

@app.route('/ml')
def ml_page():
    if 'current_file' not in session:
        return redirect(url_for('index'))
    return render_template('ml.html')

@app.route('/models')
def models_page():
    return render_template('models.html')

@app.route('/api/upload', methods=['POST'])
def upload_file():
    try:
        file = request.files.get('file')
        if not file or not file.filename.endswith('.csv'):
            return jsonify({'error': 'Arquivo CSV inválido'}), 400
        
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        df = pd.read_csv(filepath)
        
        session['current_file'] = filename
        session['filepath'] = filepath
        
        return jsonify({
            'success': True,
            'filename': filename,
            'rows': len(df),
            'columns': len(df.columns)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/dataset/info')
def get_dataset_info():
    try:
        df = load_df()
        return jsonify({
            'filename': session.get('current_file'),
            'rows': len(df),
            'columns': len(df.columns),
            'column_names': df.columns.tolist()
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/dataset/preview')
def get_dataset_preview():
    try:
        df = load_df()
        n = request.args.get('n_rows', 10, type=int)
        return jsonify({
            'data': df.head(n).fillna('').to_dict('records'),
            'columns': df.columns.tolist()
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/dataset/eda')
def get_eda():
    try:
        df = load_df()
        
        # Informações das colunas
        cols_info = []
        for col in df.columns:
            cols_info.append({
                'name': col,
                'dtype': str(df[col].dtype),
                'unique': int(df[col].nunique()),
                'missing': int(df[col].isna().sum()),
                'missing_pct': round(df[col].isna().sum() / len(df) * 100, 2)
            })
        
        # Estatísticas
        stats = df.describe(include='all').fillna('').to_dict()
        
        # Summary com todos os campos esperados
        return jsonify({
            'summary': {
                'rows': len(df),
                'columns': len(df.columns),
                'numeric_columns': len(df.select_dtypes(include=[np.number]).columns),
                'categorical_columns': len(df.select_dtypes(exclude=[np.number]).columns),
                'missing_values': int(df.isna().sum().sum()),
                'duplicate_rows': int(df.duplicated().sum()),
                'memory_usage': round(df.memory_usage(deep=True).sum() / 1024 / 1024, 2)
            },
            'columns_info': cols_info,
            'statistics': stats
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/dataset/missing')
def get_missing_analysis():
    try:
        df = load_df()
        missing = df.isna().sum()
        missing_data = [
            {'column': col, 'count': int(missing[col]), 'percentage': round(missing[col] / len(df) * 100, 2)}
            for col in missing[missing > 0].index
        ]
        missing_data.sort(key=lambda x: x['count'], reverse=True)
        graph = None
        if missing_data:
            fig = px.bar(pd.DataFrame(missing_data), x='column', y='percentage', title='Valores Ausentes (%)')
            graph = json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)
        return jsonify({
            'missing_data': missing_data,
            'has_missing': len(missing_data) > 0,
            'graph': graph
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/visualizations/correlation')
def get_correlation():
    try:
        df = load_df()
        numeric_df = df.select_dtypes(include=[np.number])
        if numeric_df.shape[1] < 2:
            return jsonify({'error': 'Mínimo 2 colunas numéricas'}), 400
        corr = numeric_df.corr()
        fig = px.imshow(corr, text_auto='.2f', color_continuous_scale='RdBu_r', title='Correlação')
        return jsonify({'graph': json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/visualizations/plot', methods=['POST'])
def create_plot():
    try:
        df = load_df()
        data = request.get_json()
        plot_type = data.get('plot_type')
        x_col = data.get('x_col')
        y_col = data.get('y_col')
        color_col = data.get('color_col')
        fig = None
        if plot_type == 'scatter' and x_col and y_col:
            fig = px.scatter(df, x=x_col, y=y_col, color=color_col)
        elif plot_type == 'histogram' and x_col:
            fig = px.histogram(df, x=x_col, color=color_col, nbins=30)
        elif plot_type == 'box' and x_col and y_col:
            fig = px.box(df, x=x_col, y=y_col, color=color_col)
        elif plot_type == 'violin' and x_col and y_col:
            fig = px.violin(df, x=x_col, y=y_col, color=color_col)
        elif plot_type == 'bar' and x_col:
            counts = df[x_col].value_counts().head(20)
            fig = px.bar(x=counts.index.astype(str), y=counts.values)
        elif plot_type == 'pie' and x_col:
            counts = df[x_col].value_counts().head(10)
            fig = px.pie(values=counts.values, names=counts.index.astype(str))
        elif plot_type == 'line' and x_col and y_col:
            fig = px.line(df.sort_values(x_col).head(1000), x=x_col, y=y_col, color=color_col)
        if fig:
            return jsonify({'graph': json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)})
        return jsonify({'error': 'Configuração inválida'}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/visualizations/map', methods=['POST'])
def create_map():
    try:
        df = load_df()
        data = request.get_json()
        lat_col = data.get('lat_col')
        lon_col = data.get('lon_col')
        map_df = df[[lat_col, lon_col]].dropna().head(5000)
        fig = px.scatter_mapbox(map_df, lat=lat_col, lon=lon_col, zoom=3, height=600)
        fig.update_layout(mapbox_style="open-street-map")
        return jsonify({'graph': json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/ml/train', methods=['POST'])
def train_model():
    try:
        df = load_df()
        data = request.get_json()
        target = data.get('target')
        model_type = data.get('model_type')
        features = data.get('features', [c for c in df.columns if c != target])
        task = "regression" if np.issubdtype(df[target].dtype, np.number) else "classification"
        X, y = df[features], df[target]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=data.get('test_size', 0.2), random_state=42)
        pipeline, param_grid = create_pipeline_and_model(X_train, features, task, model_type)
        if data.get('use_tuning') and param_grid:
            grid = GridSearchCV(pipeline, param_grid, cv=5, n_jobs=-1, scoring='r2' if task == 'regression' else 'accuracy')
            grid.fit(X_train, y_train)
            pipeline = grid.best_estimator_
            best_params = grid.best_params_
        else:
            pipeline.fit(X_train, y_train)
            best_params = {}
        preds = pipeline.predict(X_test)
        if task == 'regression':
            metrics = {'rmse': round(np.sqrt(mean_squared_error(y_test, preds)), 4), 'r2': round(r2_score(y_test, preds), 4)}
            fig1 = px.scatter(x=y_test, y=preds, labels={'x': 'Real', 'y': 'Predito'})
            fig1.add_scatter(x=[y_test.min(), y_test.max()], y=[y_test.min(), y_test.max()], mode='lines', name='Linha Perfeita')
            plot1 = json.dumps(fig1, cls=plotly.utils.PlotlyJSONEncoder)
            plot2 = None
        else:
            metrics = {'accuracy': round(accuracy_score(y_test, preds), 4), 'f1': round(f1_score(y_test, preds, average='weighted'), 4)}
            cm = confusion_matrix(y_test, preds)
            fig1 = px.imshow(cm, text_auto=True, title="Matriz de Confusão")
            plot1 = json.dumps(fig1, cls=plotly.utils.PlotlyJSONEncoder)
            plot2 = None
        importance_df = get_feature_importance(pipeline, features)
        importance_plot = None
        if importance_df is not None:
            fig = px.bar(importance_df.head(10), x='importance', y='feature', orientation='h', title='Top 10 Features')
            importance_plot = json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)
        model_name = data.get('model_name') or f"{model_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        save_model(pipeline, model_name, {'model_type': model_type, 'target': target, 'features': features, 'task': task, 'metrics': metrics, 'trained_at': datetime.now().isoformat()})
        return jsonify({'success': True, 'model_name': model_name, 'metrics': metrics, 'best_params': best_params, 'plot1': plot1, 'plot2': plot2, 'importance_plot': importance_plot})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/models/list')
def list_models_route():
    try:
        models = []
        for name in list_saved_models():
            try:
                _, meta = load_model(name)
                models.append({'name': name, 'type': meta.get('model_type'), 'task': meta.get('task'), 'target': meta.get('target'), 'metrics': meta.get('metrics'), 'trained_at': meta.get('trained_at')})
            except:
                pass
        return jsonify({'models': models, 'count': len(models)})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/models/<model_name>')
def get_model_details(model_name):
    try:
        pipeline, metadata = load_model(model_name)
        return jsonify({'name': model_name, 'metadata': metadata})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/models/<model_name>/delete', methods=['DELETE'])
def delete_model(model_name):
    try:
        os.remove(f"saved_models/{model_name}.joblib")
        os.remove(f"saved_models/{model_name}_metadata.json")
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        pipeline, _ = load_model(data['model_name'])
        input_df = pd.DataFrame([data['data']])
        predictions = pipeline.predict(input_df)
        return jsonify({'predictions': predictions.tolist()})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
