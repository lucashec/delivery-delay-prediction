# 📦 Delivery Delay Prediction

Projeto de previsão de atrasos em entregas utilizando o **Brazilian E-Commerce Public Dataset by Olist**.

---

# 📊 Dataset

Foi utilizado o **Brazilian E-Commerce Public Dataset by Olist**, disponibilizado publicamente no Kaggle.

O conjunto de dados contém informações sobre:

- Pedidos
- Clientes
- Produtos
- Vendedores
- Pagamentos
- Itens dos pedidos
- Geolocalização

Variável alvo:

| Valor | Significado |
|--------|-------------|
| 0 | Entrega realizada dentro do prazo |
| 1 | Entrega realizada com atraso |

---

# 🛠️ Stack

- Python
- Pandas
- NumPy
- Scikit-Learn
- Matplotlib
- Joblib
- Jupyter Notebook
- Pytest

---

# 🏗️ Arquitetura da Solução

O projeto foi dividido em etapas independentes para facilitar manutenção, reutilização de código e testes.

```text
CSV Files
     │
     ▼
Data Loader
     │
     ▼
Preprocessing
     │
     ▼
Feature Engineering
     │
     ▼
Exploratory Data Analysis
     │
     ▼
Train/Test Split
     │
     ▼
Preprocessing Pipeline
(ColumnTransformer)
     │
     ▼
Machine Learning Models
     │
     ▼
Model Evaluation
     │
     ▼
Model Persistence
```

---

# ⚙️ Pipeline de Machine Learning

O pipeline implementado segue as boas práticas do Scikit-Learn.

As principais etapas são:

1. Carregamento dos dados.
2. Limpeza e pré-processamento.
3. Engenharia de atributos.
4. Separação entre treino e teste.
5. Transformação das variáveis numéricas e categóricas utilizando `ColumnTransformer`.
6. Treinamento de múltiplos modelos.
7. Comparação das métricas.
8. Persistência do melhor modelo utilizando Joblib.

# ✅ Executando os Testes

O projeto utiliza o **Pytest** para validar os principais componentes da pipeline de processamento de dados.

Execute todos os testes com o comando:

```bash
pytest
```

Para visualizar informações mais detalhadas da execução:

```bash
pytest -v
```

Para executar um teste específico:

```bash
pytest tests/test_data_loader.py
```

---

Atualmente os testes cobrem:

- Carregamento dos datasets
- Validação da estrutura dos dados
- Pré-processamento
- Engenharia de atributos
- Pipeline de treinamento