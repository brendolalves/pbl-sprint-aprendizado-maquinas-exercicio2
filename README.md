# Experimento de Modelagem com Árvores de Decisão

Este repositório contém a documentação técnica e experimental do desenvolvimento da primeira modelagem preditiva com Árvores de Decisão, avaliando conceitos de partição recursiva, pureza de nós, probabilidade estimada e *overfitting*.

---

## 📌 Estrutura do Experimento

1. **Análise de Colisões:** Mapeamento de instâncias com atributos idênticos e rótulos de saída divergentes.
2. **Modelagem Sem Limite de Profundidade:** Avaliação do comportamento das folhas puras e memorização de dados.
3. **Modelagem Regularizada (`max_depth=3`):** Análise do impacto do corte de profundidade na estimativa de probabilidades e controle de *overfitting*.

---

## Realize o download do banco de dados em [download](https://s3.sa-east-1.amazonaws.com/ckan.saude.gov.br/SINAN/Dengue/csv/DENGBR25.csv.zip)

## 🛠️ Pipeline de Execução

```python
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, plot_tree

# Carregamento e definição de variáveis
X = df[['Arredondada', 'Suculenta', 'Vermelha', 'Doce']]
y = df['Fruta']

# Treinamento dos modelos
tree_overfitted = DecisionTreeClassifier(random_state=42).fit(X, y)
tree_regularized = DecisionTreeClassifier(max_depth=3, random_state=42).fit(X, y)
```

---

## 📊 Análise dos Resultados

### 1. Colisões de Registros
* A verificação de duplicatas determinou a presença de amostras com preditores equivalentes. Registros com colisões impedem que o modelo atinja Gini igual a $0.0$, estabelecendo um limite teórico de pureza do nó.

### 2. Análise de Folhas e Probabilidades
* **Modelo Sem Limite:** Tende a estender a árvore até que cada folha contenha apenas uma classe (Gini = $0.0$). As probabilidades previstas no `predict_proba` resultam em $100\%$ de certeza teórica, caracterizando *overfitting*.
* **Modelo Regularizado (`max_depth=3`):** Poda a árvore precocemente. Os nós terminais contêm misturas de classes, retornando probabilidades proporcionais à frequência relativa de cada classe dentro daquele subconjunto (ex.: $P = 0.67$).

---

## 📈 Visualização das Árvores

### Modelo Não Limitado
```python
plt.figure(figsize=(12, 8))
plot_tree(tree_overfitted, feature_names=X.columns, class_names=y.unique(), filled=True)
plt.show()
```

### Modelo Prunado (`max_depth=3`)
```python
plt.figure(figsize=(10, 6))
plot_tree(tree_regularized, feature_names=X.columns, class_names=y.unique(), filled=True)
plt.show()
```

## Integrantes
### Brendol Alves
### Luiz Henrique
### Mateus Bianchi
