"""
Exemplos de código para preparar e testar a aplicação
Use este script como referência para tarefas comuns
"""

import pandas as pd
import numpy as np

# ============================================
# EXEMPLO 1: Preparar dados para predição
# ============================================

def prepare_prediction_data():
    """
    Cria um CSV de exemplo para fazer predições
    Útil quando você treinou um modelo e quer testar predições em lote
    """
    # Exemplo com dados de casas
    data = {
        'GrLivArea': [1500, 2000, 2500, 1800],
        'OverallQual': [7, 8, 9, 6],
        'YearBuilt': [2000, 2010, 2015, 1995],
        'TotalBsmtSF': [1000, 1200, 1400, 900],
        'GarageCars': [2, 2, 3, 2],
        'FullBath': [2, 2, 3, 2],
        'Neighborhood': ['CollgCr', 'Timber', 'NoRidge', 'OldTown']
    }
    
    df = pd.DataFrame(data)
    df.to_csv('exemplo_predicao.csv', index=False)
    print("✓ Arquivo 'exemplo_predicao.csv' criado com sucesso!")
    print(df)
    return df


# ============================================
# EXEMPLO 2: Adicionar coordenadas geográficas
# ============================================

def add_fake_coordinates(csv_path, output_path=None):
    """
    Adiciona colunas lat/lon fictícias a um CSV existente
    Útil para testar a funcionalidade de mapas
    
    Args:
        csv_path: caminho do CSV original
        output_path: caminho do CSV de saída (None = sobrescreve original)
    """
    df = pd.read_csv(csv_path)
    
    # Gerar coordenadas aleatórias (exemplo: região de Iowa, EUA)
    np.random.seed(42)
    df['Latitude'] = np.random.uniform(41.5, 43.5, len(df))
    df['Longitude'] = np.random.uniform(-96.5, -90.0, len(df))
    
    output = output_path or csv_path
    df.to_csv(output, index=False)
    print(f"Coordenadas adicionadas a '{output}'")
    return df


# ============================================
# EXEMPLO 3: Criar dataset sintético
# ============================================

def create_synthetic_regression_data(n_samples=1000):
    """
    Cria um dataset sintético para regressão
    Útil para testes rápidos sem precisar de dados reais
    """
    np.random.seed(42)
    
    data = {
        'feature_1': np.random.randn(n_samples) * 10 + 50,
        'feature_2': np.random.randn(n_samples) * 5 + 25,
        'feature_3': np.random.choice(['A', 'B', 'C'], n_samples),
        'feature_4': np.random.randint(1, 100, n_samples),
        'lat': np.random.uniform(40, 42, n_samples),
        'lon': np.random.uniform(-95, -93, n_samples)
    }
    
    # Target é uma combinação linear das features + ruído
    data['target'] = (
        data['feature_1'] * 0.5 + 
        data['feature_2'] * 0.3 + 
        data['feature_4'] * 0.2 +
        np.random.randn(n_samples) * 5
    )
    
    df = pd.DataFrame(data)
    df.to_csv('synthetic_data.csv', index=False)
    print(f"Dataset sintético criado: {n_samples} linhas")
    print(df.head())
    return df


def create_synthetic_classification_data(n_samples=1000):
    """
    Cria um dataset sintético para classificação
    """
    np.random.seed(42)
    
    data = {
        'age': np.random.randint(18, 70, n_samples),
        'income': np.random.randint(20000, 150000, n_samples),
        'education': np.random.choice(['High School', 'Bachelor', 'Master', 'PhD'], n_samples),
        'experience': np.random.randint(0, 40, n_samples),
        'city': np.random.choice(['New York', 'Los Angeles', 'Chicago', 'Houston'], n_samples)
    }
    
    # Target é baseado em regras
    data['approved'] = [
        'Yes' if (age > 25 and income > 50000) or experience > 10 else 'No'
        for age, income, experience in zip(data['age'], data['income'], data['experience'])
    ]
    
    df = pd.DataFrame(data)
    df.to_csv('synthetic_classification.csv', index=False)
    print(f"Dataset de classificação criado: {n_samples} linhas")
    print(df.head())
    print(f"Distribuição de classes:\n{df['approved'].value_counts()}")
    return df


# ============================================
# EXEMPLO 4: Limpar dados problemáticos
# ============================================

def clean_dataset(csv_path, output_path=None):
    """
    Realiza limpeza básica em um dataset
    - Remove duplicatas
    - Remove colunas com >50% valores ausentes
    - Remove linhas com >50% valores ausentes
    """
    df = pd.read_csv(csv_path)
    original_shape = df.shape
    
    # Remover duplicatas
    df = df.drop_duplicates()
    print(f"Duplicatas removidas: {original_shape[0] - df.shape[0]}")
    
    # Remover colunas com muitos NaN
    threshold = len(df) * 0.5
    df = df.dropna(axis=1, thresh=threshold)
    print(f"Colunas removidas: {original_shape[1] - df.shape[1]}")
    
    # Remover linhas com muitos NaN
    threshold = len(df.columns) * 0.5
    df = df.dropna(thresh=threshold)
    print(f"Linhas removidas: {df.shape[0] - original_shape[0]}")
    
    output = output_path or csv_path.replace('.csv', '_cleaned.csv')
    df.to_csv(output, index=False)
    print(f"✓ Dataset limpo salvo em '{output}'")
    print(f"Shape final: {df.shape}")
    return df


# ============================================
# EXEMPLO 5: Análise rápida de CSV
# ============================================

def quick_analysis(csv_path):
    """
    Faz uma análise rápida de um CSV
    """
    df = pd.read_csv(csv_path)
    
    print("=" * 50)
    print(f"ANÁLISE RÁPIDA: {csv_path}")
    print("=" * 50)
    
    print(f"\nShape: {df.shape[0]} linhas x {df.shape[1]} colunas")
    
    print(f"\nTipos de dados:")
    print(df.dtypes.value_counts())
    
    print(f"\nValores ausentes:")
    missing = df.isna().sum()
    if missing.sum() > 0:
        print(missing[missing > 0].sort_values(ascending=False))
    else:
        print("Nenhum valor ausente!")
    
    print(f"\nColunas numéricas:")
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    print(numeric_cols)
    
    print(f"\nColunas categóricas:")
    cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
    print(cat_cols)
    
    print(f"\nEstatísticas:")
    print(df.describe())
    
    return df


# ============================================
# EXEMPLO 6: Criar splits de treino/teste
# ============================================

def create_train_test_split(csv_path, test_size=0.2):
    """
    Divide um dataset em treino e teste
    """
    df = pd.read_csv(csv_path)
    
    # Shuffle
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Split
    split_idx = int(len(df) * (1 - test_size))
    train = df[:split_idx]
    test = df[split_idx:]
    
    # Save
    train.to_csv(csv_path.replace('.csv', '_train.csv'), index=False)
    test.to_csv(csv_path.replace('.csv', '_test.csv'), index=False)
    
    print(f"✓ Dataset dividido:")
    print(f"  Treino: {len(train)} linhas ({(1-test_size)*100}%)")
    print(f"  Teste: {len(test)} linhas ({test_size*100}%)")
    
    return train, test
