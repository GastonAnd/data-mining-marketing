import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score, classification_report
import numpy as np


def one_hot_encoding(df, categorical_features, final_columns=None, drop_originals=True):
  # Realizar codificación one-hot
  encoded_features = pd.get_dummies(df[categorical_features], drop_first=True)
  df = pd.concat([df, encoded_features*1], axis=1)

  if drop_originals:
    df = df.drop(categorical_features, axis=1)

  # Asegurar que todas las columnas finales estén presentes
  if final_columns is not None:
    for column in final_columns:
      if column not in df.columns:
        df[column] = 0  # Añadir la columna faltante con ceros

  return df


df_train = pd.read_csv('./datos_entrenamiento.csv')
df_test = pd.read_csv('./datos_prueba.csv')


# Aplicamos hot-encoding al dataframe

vars_cat = df_train.select_dtypes(include='object').columns

df_train_encoded = one_hot_encoding(df_train, vars_cat)
df_test_encoded = one_hot_encoding(df_test, vars_cat)

print(df_train_encoded.head())
print(df_test_encoded.head())

X_train = df_train_encoded.drop(columns=["ComproBicicleta"])
X_test = df_test_encoded.drop(columns=["ComproBicicleta"])
y_train = df_train_encoded.ComproBicicleta
y_test = df_test_encoded.ComproBicicleta


clf = DecisionTreeClassifier(max_depth=14, random_state=10)

clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)

# Matriz de confusion
conf_matrix = confusion_matrix(y_test, y_pred, labels=[0, 1])
plt.figure(figsize=(5, 3))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', cbar=False)
plt.title('Matriz de Confusión')
plt.xlabel('Predicciones')
plt.ylabel('Valores Verdaderos')

plt.show()

df_train['ComproBicicleta'] = df_train['ComproBicicleta'].astype(str)

# Graficar el arbol
plt.figure(figsize=(12, 8))
plot_tree(clf, filled=True, class_names=np.unique(df_train.ComproBicicleta), feature_names=X_train.columns)
plt.show()


# Analisis de Curva ROC

y_probs = clf.predict_proba(X_test)[:, 1]

fpr, tpr, thresholds = roc_curve(y_test, y_probs)

auc = roc_auc_score(y_test, y_probs)

plt.figure(figsize=(12, 8))
plt.plot(fpr, tpr, label=f"Curva ROC (AUC = {auc:.2f})", color='blue')
plt.plot([0, 1], [0, 1], linestyle='--', color='green')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Curva ROC - Dataset Test")
plt.legend()
plt.grid(True)
plt.show()

# Los puntos los obtengo de la curva

target_tpr = 0.8
target_fpr = 0.27

distances = np.sqrt((tpr - target_tpr)**2 + (fpr - target_fpr)**2)
best_index = np.argmin(distances)

best_threshold = thresholds[best_index]
print(f"Mejor punto (TPR={target_tpr}, FPR={target_fpr}): {best_threshold:.2f}")

y_pred_custom = (y_probs >= best_threshold).astype(int)
conf_matrix = confusion_matrix(y_test, y_pred_custom, labels=[0, 1])
plt.figure(figsize=(5, 3))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', cbar=False)
plt.title('Matriz de Confusión (Nuevo threshold)')
plt.xlabel('Predicciones')
plt.ylabel('Valores Verdaderos')
plt.show()

print(classification_report(y_test, y_pred_custom))


# Predicciones

df_pred_clean = pd.read_csv('./datos_a_predecir.csv')

vars_cat_pred = df_pred_clean.select_dtypes(include='object').columns
df_pred_encoded = one_hot_encoding(df_pred_clean, vars_cat_pred, final_columns=X_train.columns)

y_probs_new = clf.predict_proba(df_pred_encoded)[:, 1]
y_pred_new = (y_probs_new >= best_threshold).astype(int)
df_pred_clean['EnviarPublicidad'] = np.where(y_pred_new == 1, "SI", "NO")

df_destinatarios = pd.read_csv('./Destinatarios.txt', encoding='latin1')

df_destinatarios = df_destinatarios.reset_index(drop=True)
df_pred_clean = df_pred_clean.reset_index(drop=True)

df_final = df_destinatarios.join(df_pred_clean['EnviarPublicidad'])

df_final.to_csv('predicciones_final.csv', index=False)

print(df_final.head())
