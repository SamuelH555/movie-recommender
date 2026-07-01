"""
Script de reentrenamiento del modelo de recomendación.

Reemplaza al notebook 03 (que tenía celdas duplicadas y rotas).
Genera de nuevo:
  - src/tfidf_model.pkl      -> vectorizador TF-IDF entrenado
  - src/matriz_tfidf.pkl     -> matriz TF-IDF de todas las películas
  - src/kmeans_model.pkl     -> modelo de clustering (agrupa películas similares)
  - src/svd_model.pkl        -> reductor de dimensiones (necesario para usar KMeans luego)
  - data/processed/TMDB_clean.csv -> actualizado con la columna 'Sinopsis' y 'cluster'

Ejecutar desde la raíz del proyecto:
    python src/entrenar_modelo.py
"""

import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans

RUTA_CSV = 'data/processed/TMDB_clean.csv'


def construir_texto_entrenamiento(df: pd.DataFrame) -> pd.Series:
    """
    Arma el texto sobre el que se entrena TF-IDF.
    Repetimos genero y director para que pesen más en la similitud
    (si no, se diluyen entre las palabras largas del overview).
    """
    genero_repetido = (df['genres'].fillna('') + ' ') * 3
    director_repetido = (df['director'].fillna('') + ' ') * 2
    return (
        df['overview'].fillna('') + ' ' +
        genero_repetido +
        director_repetido
    ).str.strip()


def main():
    print(f"Cargando dataset desde {RUTA_CSV} ...")
    df = pd.read_csv(RUTA_CSV)
    print(f"Dataset cargado: {df.shape[0]} películas")

    # 1. Reconstruir la columna Sinopsis (texto de entrenamiento en inglés)
    df['Sinopsis'] = construir_texto_entrenamiento(df)

    # 2. Entrenar TF-IDF
    #    - ngram_range=(1,2): captura frases de 2 palabras ("science fiction",
    #      "time travel"), no solo palabras sueltas. Esto mejora mucho la
    #      calidad de la similitud semántica.
    #    - min_df=2: ignora palabras que aparecen en una sola película (ruido).
    #    - max_features=8000: más vocabulario que antes (5000) para captar
    #      mejor los matices de las sinopsis.
    print("Entrenando TF-IDF ...")
    tfidf = TfidfVectorizer(
        stop_words='english',
        max_features=8000,
        ngram_range=(1, 2),
        min_df=2,
    )
    matriz_tfidf = tfidf.fit_transform(df['Sinopsis'])
    print(f"Matriz TF-IDF: {matriz_tfidf.shape}")

    # 3. Reducir dimensiones para que KMeans sea viable (35k x 8000 es
    #    demasiado pesado y ruidoso para clustering directo).
    print("Reduciendo dimensiones con SVD ...")
    svd = TruncatedSVD(n_components=100, random_state=42)
    matriz_reducida = svd.fit_transform(matriz_tfidf)

    # 4. Entrenar KMeans sobre la matriz reducida.
    #    Mantenemos 5 clusters (validado con método del codo en el notebook
    #    original); si más adelante quieres afinarlo, este es el lugar.
    print("Entrenando KMeans ...")
    kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
    df['cluster'] = kmeans.fit_predict(matriz_reducida)
    print("Distribución de clusters:")
    print(df['cluster'].value_counts().sort_index())

    # 5. Guardar todo
    print("Guardando modelos ...")
    with open('src/tfidf_model.pkl', 'wb') as f:
        pickle.dump(tfidf, f)

    with open('src/matriz_tfidf.pkl', 'wb') as f:
        pickle.dump(matriz_tfidf, f)

    with open('src/svd_model.pkl', 'wb') as f:
        pickle.dump(svd, f)

    with open('src/kmeans_model.pkl', 'wb') as f:
        pickle.dump(kmeans, f)

    df.to_csv(RUTA_CSV, index=False)

    print("Listo. Modelos reentrenados y guardados correctamente.")


if __name__ == '__main__':
    main()
