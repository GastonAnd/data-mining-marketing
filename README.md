# 🚲 Data Mining & Segmentación de Clientes: Optimización de Marketing

Este proyecto aplica un ciclo completo de **Ciencia de Datos (metodología CRISP-DM)** para optimizar la estrategia de ventas de una empresa de bicicletas ("AllHome").

El objetivo fue transformar datos históricos en decisiones de negocio: predecir quién comprará (Supervisado) y personalizar la oferta según el perfil del cliente (No Supervisado).

## 🚀 Resumen del Proyecto

El trabajo se dividió en dos etapas estratégicas:

1.  **Predicción (Etapa 1):** Clasificación de clientes en "Compradores" vs "No Compradores". Se priorizó la métrica **Recall** para minimizar la pérdida de oportunidades de venta.
2.  **Segmentación (Etapa 2):** Clustering de los clientes potenciales para asignarles el tipo de bicicleta ideal (Kinder, Basic, Sport).

## 🛠️ Stack Tecnológico

- **Lenguaje:** Python 3.10+
- **Librerías:** Pandas, Numpy, Scikit-learn, Matplotlib, Seaborn, SciPy.
- **Metodología:** CRISP-DM (Cross-Industry Standard Process for Data Mining).

---

## 🧠 Modelado y Análisis (Mis Contribuciones)

Como parte del equipo de datos, lideré el análisis funcional y la implementación técnica de modelos clave en Python.

### 1. Análisis Exploratorio de Datos (EDA)

Realicé la interpretación estadística de las variables demográficas para la limpieza del dataset.

- **Hitos:** Detección de outliers en ingresos y análisis de correlación bivariada.
- **Decisión:** Se eliminaron registros atípicos que sesgaban el modelo (ej: clientes >85 años sin compras) para mejorar la generalización.

### 2. Modelado Predictivo: Árbol de Decisión

Implementamos un **Decision Tree Classifier** en Python que superó a los modelos estadísticos tradicionales (LDA, Regresión Logística).

- **Resultado:** Se alcanzó un **Recall del 80%**.
- **Estrategia:** Ajustamos el _threshold_ de decisión a 0.33 (en lugar del default 0.5) para capturar más compradores potenciales, priorizando la captación sobre la precisión pura.

### 3. Clustering Jerárquico (Segmentación)

Desarrollo _end-to-end_ en Python de la segmentación no supervisada.

- **Método:** Utilicé Clustering Jerárquico Aglomerativo con enlace de **Ward**.
- **Hallazgo:** El análisis de dendrogramas y coeficientes de silueta determinó que **K=4** ofrecía la mejor separación técnica (Coef. Silueta: 0.2522), permitiendo distinguir perfiles claros para la asignación de productos (Bicicletas Sport para ingresos altos vs. Kinder para familias).

---

## 📊 Visualizaciones del Análisis

### Dendrograma (Método de Ward)

Visualización de la jerarquía y distancia de fusión entre los grupos de clientes.

![Dendrograma](Graficas/Dendrograma-Ward.png)

### Distribución de Variables por Cluster

Análisis de cómo se comportan las variables clave (Edad, Ingreso, Hijos) en cada segmento.

![Boxplots Clusters](Graficas/Grafica2.png)

### Evaluación del Modelo (Matriz de Confusión)

Desempeño del Árbol de Decisión con el umbral ajustado.

![Matriz de Confusión](Graficas/mc_final.png)

---

## ⚙️ Estructura del Repositorio

- `eda.py`: Scripts de limpieza y análisis exploratorio.
- `arbol_decision.py`: Entrenamiento y validación del modelo supervisado.
- `clustering.py`: Segmentación jerárquica y análisis de perfiles.
- `Graficas/`: Gráficos generados durante el análisis.
