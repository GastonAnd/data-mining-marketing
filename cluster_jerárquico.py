import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.metrics import silhouette_score, silhouette_samples
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import LabelEncoder, StandardScaler
import seaborn as sns

# Cargar datos
df = pd.read_csv('datos_sin_identificadores.csv')

# Separar columnas numéricas
df_numerico = df.drop(columns=['EstadoCivil', 'Genero', 'Educacion', 'Ocupacion', 'Region', 'Distancia'])

# Codificar variables categóricas
df_encoded = df.copy()
for col in df_encoded.select_dtypes(include='object').columns:
    le = LabelEncoder()
    df_encoded[col] = le.fit_transform(df_encoded[col])

# Escalar los datos
scaler = StandardScaler()
df_scaled = scaler.fit_transform(df_numerico)

# Escalar el DataFrame completo y convertirlo a DataFrame
df_scaled_completo = scaler.fit_transform(df_encoded)
df_scaled_completo = pd.DataFrame(df_scaled_completo, columns=df_encoded.columns)  # Convertir a DataFrame

# Dendrograma
linked = linkage(df_scaled, method='ward')

plt.figure(figsize=(12, 6))
dendrogram(linked, orientation='top', distance_sort='ascending', show_leaf_counts=False)
plt.title('Dendrograma - Clustering Jerárquico')
plt.xlabel('Muestras')
plt.ylabel('Distancia')
plt.tight_layout()
plt.show()

# Clustering jerárquico con diferentes números de clusters
n_clusters_list = [2,3,4]
for n_clusters in n_clusters_list:
    cluster_model = AgglomerativeClustering(n_clusters=n_clusters, linkage='ward')
    labels = cluster_model.fit_predict(df_scaled)

    # Agregar clusters al dataframe original
    df_clustered = df.copy()  # Usar el DataFrame original para mantener las columnas categóricas
    df_clustered['Cluster'] = labels

    # Calcular coeficiente de silueta
    silhouette_avg = silhouette_score(df_scaled, labels)
    print(f"Coeficiente de silueta promedio para k={n_clusters}: {silhouette_avg:.4f}")

    # Visualizar coeficiente de silueta
    silhouette_values = silhouette_samples(df_scaled, labels)
    plt.figure(figsize=(10, 6))
    plt.bar(range(len(silhouette_values)), silhouette_values)
    plt.axhline(y=silhouette_avg, color='r', linestyle='--')
    plt.title(f'Coeficiente de Silueta para k={n_clusters}')
    plt.xlabel('Muestras')
    plt.ylabel('Coeficiente de Silueta')
    plt.show()

    # Verificar distribución de variables categóricas en cada grupo
    for col in df.select_dtypes(include='object').columns:
        plt.figure(figsize=(10, 6))
        sns.countplot(x=col, hue='Cluster', data=df_clustered)  # 
        plt.title(f"Distribución de {col} por Cluster para k={n_clusters}")
        plt.show()

    # Comparar la distribución de variables numéricas entre grupos
    for col in df.select_dtypes(include='number').columns:
        plt.figure(figsize=(10, 6))
        sns.boxplot(x='Cluster', y=col, data=df_clustered)
        plt.title(f"Distribución de {col} entre Grupos para k={n_clusters}")
        plt.show()
