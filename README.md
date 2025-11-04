# Aplicação Flask de Machine Learning e Análise de Dados

## Descrição
Aplicação web completa desenvolvida em Flask para análise exploratória de dados e treinamento de modelos de Machine Learning com interface interativa.

## Funcionalidades

### Exploração de Dados
- Upload de arquivos CSV
- Visualização prévia dos dados
- Resumo automatizado de EDA
- Análise de valores ausentes
- Informações detalhadas das colunas

### Visualizações Interativas
- Gráficos de Dispersão
- Histogramas
- Box Plots
- Gráficos de Violino
- Gráficos de Barras
- Gráficos de Pizza
- Gráficos de Linha
- Mapa de Calor de Correlação
- Mapas Geográficos (lat/lon)

### Machine Learning
- **Regressão**: LinearRegression, Ridge, Lasso, RandomForestRegressor, GradientBoostingRegressor, DecisionTreeRegressor, SVR
- **Classificação**: LogisticRegression, RandomForestClassifier, DecisionTreeClassifier, SVC
- Ajuste automático de hiperparâmetros com GridSearchCV
- Visualização da importância das features
- Métricas de desempenho
- Gráficos de avaliação (Real vs Predito, Matriz de Confusão, Resíduos)

### Gerenciamento de Modelos
- Salvar modelos treinados com metadados
- Listar e comparar modelos
- Ver detalhes completos de cada modelo
- Deletar modelos
- Fazer predições com modelos salvos

## Instalação

### Pré-requisitos
- Python 3.8 ou superior
- pip

### Passos

1. **Clonar/baixar o projeto**
```powershell
cd c:\Users\joaobarp\Desktop\trabfinal
```

2. **Criar ambiente virtual (recomendado)**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

3. **Instalar dependências**
```powershell
pip install -r requirements.txt
```

## Executar a Aplicação

### Modo Desenvolvimento
```powershell
python app.py
```

A aplicação estará disponível em: **http://localhost:5000**

### Modo Produção (usando Waitress)
```powershell
pip install waitress
waitress-serve --host=0.0.0.0 --port=5000 app:app
```

## Estrutura do Projeto

```
trabfinal/
├── app.py                  # Aplicação Flask principal
├── ml_utils.py            # Utilitários de Machine Learning
├── requirements.txt       # Dependências
├── templates/             # Templates HTML
│   ├── base.html         # Template base
│   ├── index.html        # Página inicial
│   ├── data.html         # Visualização de dados
│   ├── visualizations.html # Visualizações
│   ├── ml.html           # Machine Learning
│   └── models.html       # Gerenciamento de modelos
├── static/               # Arquivos estáticos (CSS, JS, imagens)
├── uploads/              # Datasets carregados
└── saved_models/         # Modelos treinados salvos
```

## Uso

### 1. Upload de Dataset
- Acesse a página inicial
- Clique em "Carregar Dataset"
- Selecione um arquivo CSV (máx 100MB)
- Aguarde o processamento

### 2. Exploração de Dados
- Navegue para "Dados"
- Visualize prévia, estatísticas e análise de ausentes
- Explore informações detalhadas das colunas

### 3. Criar Visualizações
- Acesse "Visualizações"
- Selecione o tipo de gráfico
- Configure os eixos e opções
- Clique em "Criar Gráfico"

### 4. Treinar Modelos
- Vá para "Machine Learning"
- Selecione a coluna alvo (target)
- Escolha o tipo de modelo
- Configure parâmetros de treinamento
- Ative GridSearchCV se desejar
- Clique em "Treinar Modelo"

### 5. Gerenciar Modelos
- Acesse "Modelos"
- Visualize todos os modelos salvos
- Veja detalhes, delete ou faça predições
- Use o formulário para fazer predições individuais

## Tecnologias Utilizadas

### Backend
- **Flask 3.0**: Framework web
- **Pandas**: Manipulação de dados
- **NumPy**: Computação numérica
- **Scikit-learn**: Machine Learning
- **Plotly**: Visualizações interativas
- **Joblib**: Persistência de modelos

### Frontend
- **Bootstrap 5**: Framework CSS
- **Bootstrap Icons**: Ícones
- **Plotly.js**: Gráficos interativos
- **JavaScript ES6**: Interatividade

## API Endpoints

### Upload
- `POST /api/upload` - Upload de arquivo CSV

### Dataset
- `GET /api/dataset/info` - Informações do dataset
- `GET /api/dataset/preview?n_rows=10` - Prévia dos dados
- `GET /api/dataset/eda` - Análise exploratória
- `GET /api/dataset/missing` - Análise de valores ausentes

### Visualizações
- `GET /api/visualizations/correlation` - Matriz de correlação
- `POST /api/visualizations/plot` - Criar gráfico customizado
- `POST /api/visualizations/map` - Criar mapa geográfico

### Machine Learning
- `POST /api/ml/train` - Treinar modelo

### Modelos
- `GET /api/models/list` - Listar modelos salvos
- `GET /api/models/<nome>` - Detalhes de um modelo
- `DELETE /api/models/<nome>/delete` - Deletar modelo
- `POST /api/predict` - Fazer predições

## Solução de Problemas

### Erro ao instalar dependências
```powershell
pip install --upgrade pip
pip install -r requirements.txt --no-cache-dir
```

### Porta 5000 em uso
Altere a porta em `app.py`:
```python
app.run(host='0.0.0.0', port=8000, debug=True)
```

### Erro de memória com datasets grandes
Aumente o limite de memória ou reduza o tamanho do dataset.

## Licença
Este projeto foi desenvolvido para fins educacionais.

## Autor
João Barp - 2025
