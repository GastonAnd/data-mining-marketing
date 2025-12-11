import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import pylab as py
import unicodedata
from sklearn.model_selection import train_test_split
import re


raw_data = pd.read_csv("clientes.csv", sep=',', encoding='latin-1')

#LIMPIO COLUMNAS QUE NO SIRVEN (y FechaPrimeraCompra porque no está en destinatarios.txt)
dicard_columns = ['IdCliente', 'IdCiudad', 'Nombre', 'Apellido', 'Email', 'Direccion', 'Telefono', 'FechaNacimiento', 'FechaPrimeraCompra']
data = raw_data.drop(columns=dicard_columns)
print(data.describe(include='all'))
print()

#Análisis de categóricas, para notar valores extraños y entender bien cómo se clasifican cada uno de ellos

print(data['Ocupacion'].value_counts(dropna=False)) #5 categorias pero hay valores raros en cuanto a formato -> unifico formatos sacando ' y reemplazando tildes
print()
print(data['Educacion'].value_counts(dropna=False)) #5 categorias pero hay valores raros en cuanto a formato -> unifico formatos sacando ' y reemplazando tildes
print()
print(data['Distancia'].value_counts(dropna=False)) #5 categorías, desde 0-1km hasta +10km -> unifico sacando '
print()
print(data['Region'].value_counts(dropna=False)) # Norte, Centro, Sur o Noroeste (1 solo de este ultimo)
print()
print(data['EstadoCivil'].value_counts(dropna=False)) #C, S o V
print()
print(data['Genero'].value_counts(dropna=False)) #M o F


def limpiar_string_seguro(s):
    if isinstance(s, str):
        s = s.replace("'", "")
        s = unicodedata.normalize('NFKD', s).encode('ASCII', 'ignore').decode('utf-8')
        s = s.strip()
        s = re.sub(' +', ' ', s)
        return s
    return s


data['Ocupacion'] = data['Ocupacion'].apply(limpiar_string_seguro).replace({
    'Gestii12n': 'Gestion',
})
data['Educacion'] = data['Educacion'].apply(limpiar_string_seguro).replace({
    'Educacii12n secundaria': 'Educacion secundaria',
    'Educacii12n secundaria (en curso)': 'Educacion secundaria (en curso)'
})
data['Distancia'] = data['Distancia'].apply(limpiar_string_seguro)

print()
print(data['Ocupacion'].value_counts(dropna=False)) #5 categorias unificadas
print()
print(data['Educacion'].value_counts(dropna=False)) #5 categorias unificadas
print()
print(data['Distancia'].value_counts(dropna=False)) #5 categorías unificadas

print()
print('Método describe del dataset con variables categóricas con valores cuya codificación fue unificada: ')
print(data.describe(include='all'))
print()


#PASO A GRAFICAR -> BOXPLOT E HISTOGRAMA PARA NUMERICAS, BARRA PARA CATEGORICAS
columns_to_graf = ['IngresoAnual', 'TotalHijos', 'Propietario', 'CantAutomoviles', 'Edad', 'ComproBicicleta']

for col in columns_to_graf:
    fig, ax = plt.subplots(1, 2, figsize=(14, 4))
    sns.histplot(data=data, x=col, ax=ax[0], color="purple")
    ax[0].set_title(f"Histograma de {col}")
    sns.boxplot(data=data, x=col, ax=ax[1], color="purple")
    ax[1].set_title(f"Boxplot de {col}")
    plt.savefig(f"./graficos/{col}.png", dpi=300, bbox_inches='tight')
    plt.close()


columns_to_graf = ['Genero', 'Educacion', 'Ocupacion', 'Distancia', 'Region', 'EstadoCivil']

for col in columns_to_graf:
    plt.figure(figsize=(8, 4))
    sns.countplot(data=data, x=col)
    plt.title(f"Distribución de {col}")
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(f"./graficos/{col}_barras.png", dpi=300, bbox_inches='tight')
    plt.close()


# GRAFICO DE COMPROBICICLETA VS GENERO
plt.figure(figsize=(6, 4))
ax = sns.countplot(data=data, x="Genero", hue="ComproBicicleta")

for container in ax.containers:
    ax.bar_label(container, label_type='edge', fontsize=10)

plt.title("Distribución de ComproBicicleta según Género")
plt.xlabel("Género")
plt.ylabel("Cantidad")
plt.tight_layout()
plt.savefig(f"./graficos/ComproBici-Genero.png", dpi=300, bbox_inches='tight')
plt.close()

tasa_hombres = 1239 / 3217  # ≈ 0.3852
tasa_mujeres = 1279 / 3162  # ≈ 0.4043
diferencia_absoluta = tasa_mujeres - tasa_hombres  # ≈ 0.0191 -> demasiado pequeña la diferencia, entiendo que no aporta información para la predicción. Sigo analizando pero probablemente descarte columna



print('Matriz de correlación entre variables numéricas:')
print(data.corr(numeric_only=True))
print()
# entre cantautos e ingreso hay 0.47 de correlacion -> bastante lógica
# entre totalhijos y edad hay 0.49 de correlacion -> bastante lógica
#EN RESUMEN, NO DESCARTO NADA ENTRE NUMERICAS POR ANÁLISIS DE CORRELACIÓN


#paso a graficar boxplot entre ocupacion e ingreso para probar alguna relación que me sirva para imputar por grupos
#GRAFICO BOXPLOT DE OCUPACION VS INGRESO ANUAL
plt.figure(figsize=(12,6))
sns.boxplot(data=data, x='Ocupacion', y='IngresoAnual')
plt.title('Ingreso Anual por Ocupación')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(f"./graficos/Ocupacion-IngresoaAnual.png", dpi=300, bbox_inches='tight')
plt.close()
#-> veo que son muy diferentes los ingresos según la ocupación, por lo que me conviene imputar por grupos para llenar vacíos


# Filas con Región 'Noroeste'
print('Filas con Region Noroeste:')
print(data[data['Region'] == 'Noroeste'])
print()
# Filas con EstadoCivil 'V'
print('Filas con EstadoCivil V:')
print(data[data['EstadoCivil'] == 'V'])
# Son muy pocos (3), por lo que voy a descartar por no haber porción representativa. Podría sesgar o sobreajustar a los modelos.


#GRAFICO EDUCACION VS OCUPACION
tabla = pd.crosstab(data['Educacion'], data['Ocupacion'])
tabla.plot(kind='bar', stacked=True, figsize=(12,6))
plt.title('Comparación entre Educación y Ocupación')
plt.xlabel('Educación')
plt.ylabel('Cantidad de personas')
plt.legend(title='Ocupación', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig(f"./graficos/Educacion-Ocupacion.png", dpi=300, bbox_inches='tight')
plt.close()


#GRAFICO BOXPLOT DE CANTAUTO VS DISTANCIA AL TRABAJO
plt.figure(figsize=(12,6))
sns.boxplot(data=data, x='Distancia', y='CantAutomoviles')
plt.title('Cantidad de automóviles por distancia al trabajo')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(f"./graficos/CantAutomoviles-Distancia.png", dpi=300, bbox_inches='tight')
plt.close()
#relación bastante lógica -> 0-1km tiene menos en promedio, y +10km tiene más, el resto los 3 son todos igual de parejos

print('Registros con 0 automóviles y +10Km de distancia al trabajo:')
print(data[
    (data['CantAutomoviles'] == 0) &
    (data['Distancia'] == '10+ Km.')
].describe(include='all'))


#GRAFICO ESTRATIFICADO ENTRE EDAD E INGRESO
sns.scatterplot(data = data, x = "Edad", y = "IngresoAnual", hue = "ComproBicicleta")
plt.title("Scatterplot del Edad VS IngresoAnual")
plt.tight_layout()
plt.savefig(f"./graficos/Edad-IngresoAnual-estrat.png", dpi=300, bbox_inches='tight')
plt.close()


#GRAFICO EDAD VS COMPROBICI
plt.figure(figsize=(6, 4))
ax = sns.countplot(data=data, x="Edad", hue="ComproBicicleta")
plt.title("Distribución de ComproBicicleta según Edad")
plt.xlabel("Edad")
plt.ylabel("Cantidad")
plt.tight_layout()
plt.savefig(f"./graficos/Edad-ComproBicicleta.png", dpi=300, bbox_inches='tight')
plt.close()
#se observa lo mismo de antes. Es raro es que todas las personas de edad muy muy avanzada no compraron nada. Se considerarán como outliers por la regla empírica del media + 3 desviaciones estandar, y se eliminarán porque además no aportan gran valor por ser muy ancianos (no son el objetivo de los mails), y además ninguno compró (puede introducir sesgo)


#MUESTRO LOS OUTLIERS DE EDAD
print()
print('Outliers de edad:')
print(data[data['Edad'] >= 85])
print()

print('Outliers de SalarioAnual: ')
print(data[data['IngresoAnual'] >= 155000].describe(include='all')) #media+3desvios
print()


#IMPUTACIÓN DE INGRESO ANUAL POR OCUPACIÓN
promedios_ocupacion = data.groupby('Ocupacion')['IngresoAnual'].mean()
data['IngresoAnual'] = data['IngresoAnual'].fillna(data['Ocupacion'].map(promedios_ocupacion))
print('Dataset luego de imputar ingreso anual por ocupación: ')
print(data.describe(include='all'))


#ELIMINACIÓN DE REGISTROS CON OUTILERS GRANDES DE EDAD, Y CON VALORES CATEOGRICOS DE ESTADOCIVIL Y REGION CON VALORES QUE PUEDEN SESGAR
filas_a_eliminar = data[
    (data['Region'] == 'Noroeste') |
    (data['EstadoCivil'] == 'V') |
    (data['Edad'] >= 85)
].index

data = data.drop(filas_a_eliminar)

#ELIMINACIÓN DE COLUMNA GENERO
data = data.drop(columns=['Genero']) #saco genero


print('Dataset luego de eliminar género, outliers de edad, y registros con estado civil V o región Noroeste: ')
print(data.describe(include='all'))
print()


#GUARDAR DATASET FINAL
X_train, X_test, y_train, y_test = train_test_split(data.drop(columns = ["ComproBicicleta"]),

                                                    data.ComproBicicleta,

                                                    test_size=0.2,

                                                    random_state=7,

                                                    stratify=data.ComproBicicleta)

train = pd.concat([X_train, y_train], axis=1)
test = pd.concat([X_test, y_test], axis=1)
train.to_csv("datos_entrenamiento.csv", index=False)
test.to_csv("datos_prueba.csv", index=False)

print('Dataset de entrenamiento (80%): ')
print(train.describe(include='all'))
print()
print('Dataset de prueba (20%): ')
print(test.describe(include='all'))