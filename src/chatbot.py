import re
import pandas as pd
import pickle
from sklearn.metrics.pairwise import cosine_similarity
from rapidfuzz import process, fuzz

try:
    from deep_translator import GoogleTranslator
    TRADUCTOR_DISPONIBLE = True
except ImportError:
    TRADUCTOR_DISPONIBLE = False

# ---------------------------------------------------------------------------
# Carga de datos y modelos entrenados (ver src/entrenar_modelo.py)
# ---------------------------------------------------------------------------
df = pd.read_csv('data/processed/TMDB_clean.csv')

with open('src/tfidf_model.pkl', 'rb') as f:
    tfidf = pickle.load(f)

with open('src/matriz_tfidf.pkl', 'rb') as f:
    matriz_tfidf = pickle.load(f)

# Listas de valores reales del dataset, usadas para fuzzy matching
TITULOS = df['title'].dropna().unique().tolist()
DIRECTORES = sorted(set(
    nombre.strip()
    for lista in df['director'].dropna()
    for nombre in lista.split(',')
    if nombre.strip()
))
GENEROS_REALES = sorted(set(
    g.strip()
    for lista in df['genres'].dropna()
    for g in lista.split(',')
    if g.strip() and g.strip() != 'Unknown'
))

# Sinónimos en español -> género real del dataset (en inglés)
GENEROS_ES = {
    'tristeza': 'Drama', 'triste': 'Drama', 'llorar': 'Drama', 'dramatica': 'Drama',
    'drama': 'Drama',
    'reir': 'Comedy', 'reír': 'Comedy', 'comedia': 'Comedy', 'gracioso': 'Comedy',
    'graciosa': 'Comedy', 'chistosa': 'Comedy', 'divertida': 'Comedy',
    'miedo': 'Horror', 'terror': 'Horror', 'terrorifica': 'Horror', 'espanto': 'Horror',
    'suspenso': 'Thriller', 'suspense': 'Thriller', 'tension': 'Thriller',
    'accion': 'Action', 'acción': 'Action', 'peleas': 'Action',
    'romance': 'Romance', 'amor': 'Romance', 'romantica': 'Romance', 'romántica': 'Romance',
    'familia': 'Family', 'familiar': 'Family',
    'niños': 'Animation', 'infantil': 'Animation', 'animacion': 'Animation',
    'animación': 'Animation', 'animada': 'Animation',
    'ciencia ficcion': 'Science Fiction', 'ciencia ficción': 'Science Fiction',
    'espacio': 'Science Fiction', 'futurista': 'Science Fiction', 'scifi': 'Science Fiction',
    'aventura': 'Adventure', 'aventuras': 'Adventure',
    'musical': 'Music', 'musica': 'Music', 'música': 'Music',
    'historia real': 'History', 'histórica': 'History', 'historica': 'History',
    'guerra': 'War', 'bélica': 'War', 'belica': 'War',
    'crimen': 'Crime', 'criminal': 'Crime', 'mafia': 'Crime',
    'misterio': 'Mystery', 'misteriosa': 'Mystery', 'enigma': 'Mystery',
    'fantasia': 'Fantasy', 'fantasía': 'Fantasy', 'magia': 'Fantasy',
    'documental': 'Documentary',
    'oeste': 'Western', 'vaqueros': 'Western', 'western': 'Western',
}

COMPANIAS = {
    'disney': 'Walt Disney', 'marvel': 'Marvel', 'pixar': 'Pixar',
    'warner': 'Warner', 'netflix': 'Netflix', 'dreamworks': 'DreamWorks',
    'universal': 'Universal', 'sony': 'Sony',
}

UMBRAL_TITULO = 82
UMBRAL_DIRECTOR = 85
UMBRAL_SEMANTICO = 0.06


def extraer_año(mensaje: str):
    match = re.search(r'\b(19\d{2}|20[0-3]\d)\b', mensaje)
    if match:
        return int(match.group(1))
    return None


def extraer_duracion_minutos(mensaje: str):
    mensaje_lower = mensaje.lower()
    match_horas = re.search(r'(\d+(?:[.,]\d+)?)\s*hora', mensaje_lower)
    if match_horas:
        return float(match_horas.group(1).replace(',', '.')) * 60
    match_min = re.search(r'(\d+)\s*min', mensaje_lower)
    if match_min:
        return float(match_min.group(1))
    return None


def extraer_genero(mensaje: str):
    mensaje_lower = mensaje.lower()
    for palabra in sorted(GENEROS_ES, key=len, reverse=True):
        if palabra in mensaje_lower:
            return GENEROS_ES[palabra]
    for genero in GENEROS_REALES:
        if genero.lower() in mensaje_lower:
            return genero
    return None


def extraer_compania(mensaje: str):
    mensaje_lower = mensaje.lower()
    for compania, nombre_real in COMPANIAS.items():
        if compania in mensaje_lower:
            return nombre_real
    return None


def _limpiar_mensaje(mensaje: str) -> str:
    return mensaje.strip().strip('?').strip('¿').strip()


_PALABRAS_RELLENO = {
    'pelicula', 'película', 'peliculas', 'películas', 'de', 'del', 'la', 'el',
    'una', 'un', 'algo', 'como', 'similar', 'parecida', 'parecido', 'dame',
    'quiero', 'director', 'dirigida', 'dirigio', 'dirigió', 'por', 'hizo',
    'que', 'sea', 'busco', 'recomienda', 'recomiendame', 'recomiéndame',
}


def _generar_candidatos(mensaje: str):
    """
    Genera sub-frases candidatas del mensaje (quitando palabras de relleno,
    y probando también el mensaje completo) para comparar cada una contra
    la lista de títulos/directores reales. Esto evita que una frase larga
    tipo 'películas de Christopher Nolan' pierda contra 'Christopher Nolan'
    solo por la diferencia de longitud del string completo.
    """
    limpio = _limpiar_mensaje(mensaje)
    candidatos = {limpio}
    palabras = [p for p in re.split(r'\s+', limpio) if p]
    palabras_utiles = [p for p in palabras if p.lower() not in _PALABRAS_RELLENO]
    if palabras_utiles:
        candidatos.add(' '.join(palabras_utiles))
    return [c for c in candidatos if c]


def _mejor_coincidencia(mensaje: str, lista: list, umbral: float):
    mejor_match, mejor_score = None, 0
    for candidato in _generar_candidatos(mensaje):
        resultado = process.extractOne(candidato, lista, scorer=fuzz.ratio)
        if resultado and resultado[1] > mejor_score:
            mejor_match, mejor_score = resultado[0], resultado[1]
    if mejor_score >= umbral:
        return mejor_match, mejor_score
    return None, mejor_score


def extraer_titulo(mensaje: str):
    match, _ = _mejor_coincidencia(mensaje, TITULOS, UMBRAL_TITULO)
    return match


def extraer_director(mensaje: str):
    match, _ = _mejor_coincidencia(mensaje, DIRECTORES, UMBRAL_DIRECTOR)
    return match


def quiere_similar(mensaje: str) -> bool:
    mensaje_lower = mensaje.lower()
    return any(p in mensaje_lower for p in ['como ', 'similar', 'parecida', 'parecido', 'se parezca'])


def quiere_director(mensaje: str) -> bool:
    mensaje_lower = mensaje.lower()
    return any(p in mensaje_lower for p in ['director', 'dirigida', 'dirigió', 'dirigio'])


def quiere_familia(mensaje: str) -> bool:
    mensaje_lower = mensaje.lower()
    return any(p in mensaje_lower for p in ['familia', 'niños', 'hijos', 'en familia'])


def quiere_sorpresa(mensaje: str) -> bool:
    mensaje_lower = mensaje.lower()
    return any(p in mensaje_lower for p in ['no se', 'no sé', 'sorpresa', 'sorprendeme', 'sorpréndeme', 'algo random', 'cualquier cosa'])


def quiere_idioma(mensaje: str):
    mensaje_lower = mensaje.lower()
    if 'español' in mensaje_lower or 'castellano' in mensaje_lower:
        return 'es'
    if 'ingles' in mensaje_lower or 'inglés' in mensaje_lower:
        return 'en'
    return None


def traducir_a_ingles(texto: str) -> str:
    """
    Traduce el mensaje del usuario a inglés para poder compararlo contra
    las sinopsis (que están en inglés) usando TF-IDF. Si el traductor
    falla (sin internet, límite de la API gratuita, etc.) devolvemos el
    texto original: la búsqueda semántica será menos precisa, pero el
    chat no se cae.
    """
    if not TRADUCTOR_DISPONIBLE:
        return texto
    try:
        return GoogleTranslator(source='es', target='en').translate(texto)
    except Exception:
        return texto


def busqueda_semantica(mensaje: str, n=5, min_imdb=5.5):
    """
    Último recurso: no encontramos título/director/género/año de forma
    estructurada, así que tratamos el mensaje del usuario como si fuera
    una sinopsis y buscamos las películas cuyo contenido sea más parecido,
    usando el modelo TF-IDF ya entrenado (ver src/entrenar_modelo.py).
    """
    texto_en = traducir_a_ingles(mensaje)
    vector_usuario = tfidf.transform([texto_en])
    puntajes = cosine_similarity(vector_usuario, matriz_tfidf).flatten()

    mejor_puntaje = puntajes.max()
    if mejor_puntaje < UMBRAL_SEMANTICO:
        return None

    indices_top = puntajes.argsort()[::-1][:n * 6]
    resultado = df[['title', 'genres', 'imdb_rating', 'release_year']].iloc[indices_top].copy()
    resultado = resultado[resultado['imdb_rating'] >= min_imdb]
    resultado = resultado.sort_values('imdb_rating', ascending=False).head(n)
    return resultado


def responder(mensaje: str):
    if not mensaje or not mensaje.strip():
        return "Escríbeme algo para poder ayudarte. Por ejemplo: 'quiero una película de aventura' o 'algo parecido a Inception'."

    mensaje_lower = mensaje.lower()

    # Detectamos título y director candidatos, con su nivel de confianza,
    # y decidimos según cuál coincide mejor y según pistas explícitas del
    # mensaje ("director de...", "parecida a..."). Así "películas de
    # Christopher Nolan" no se confunde con la película "Christopher Robin".
    titulo_directo, score_titulo = _mejor_coincidencia(mensaje, TITULOS, UMBRAL_TITULO)
    director, score_director = _mejor_coincidencia(mensaje, DIRECTORES, UMBRAL_DIRECTOR)

    if titulo_directo and quiere_similar(mensaje) and not quiere_director(mensaje):
        return recomendar_por_titulo(titulo_directo)

    if director and (quiere_director(mensaje) or score_director > score_titulo):
        return recomendar_por_director(director)

    compania = extraer_compania(mensaje)
    if compania:
        return recomendar_por_compania(compania)

    minutos = extraer_duracion_minutos(mensaje)
    if minutos:
        return recomendar_por_duracion(mensaje, minutos)

    año = extraer_año(mensaje)
    if año:
        return recomendar_por_año(año)

    idioma = quiere_idioma(mensaje)
    if idioma and ('idioma' in mensaje_lower or 'película' in mensaje_lower or 'peliculas' in mensaje_lower or 'películas' in mensaje_lower):
        return recomendar_por_idioma(idioma)

    if quiere_familia(mensaje):
        return recomendar_familia()

    if quiere_sorpresa(mensaje):
        return recomendar_sorpresa()

    genero = extraer_genero(mensaje)
    if genero:
        return recomendar_por_genero(genero)

    if titulo_directo:
        return recomendar_por_titulo(titulo_directo)

    resultado_semantico = busqueda_semantica(mensaje)
    if resultado_semantico is not None and not resultado_semantico.empty:
        return formatear_respuesta("Esto es lo que encontré relacionado con lo que buscas", resultado_semantico)

    return (
        "No encontré algo que coincida bien con tu mensaje. "
        "Prueba contándome un género, un estado de ánimo, una película parecida, "
        "o directamente de qué trata la película que buscas."
    )


def recomendar_por_titulo(titulo):
    indices = pd.Series(df.index, index=df['title']).drop_duplicates()
    if titulo not in indices:
        return busqueda_semantica_o_error(titulo)
    idx = indices[titulo]
    vector = matriz_tfidf[idx]
    puntajes = cosine_similarity(vector, matriz_tfidf).flatten()
    indices_similares = puntajes.argsort()[::-1][1:50]
    resultado = df[['title', 'genres', 'imdb_rating', 'release_year']].iloc[indices_similares]
    resultado = resultado[resultado['imdb_rating'] >= 6.0].head(5)
    return formatear_respuesta(f"Películas similares a {titulo}", resultado)


def recomendar_por_director(director):
    resultado = df[df['director'].str.contains(re.escape(director), case=False, na=False)]
    resultado = resultado[['title', 'genres', 'imdb_rating', 'release_year']].sort_values('imdb_rating', ascending=False).head(5)
    if not resultado.empty:
        return formatear_respuesta(f"Películas de {director}", resultado)
    return f"No encontré películas del director {director}."


def recomendar_por_compania(nombre_real):
    resultado = df[df['production_companies'].str.contains(nombre_real, case=False, na=False)]
    resultado = resultado[['title', 'genres', 'imdb_rating', 'release_year']].sort_values('imdb_rating', ascending=False).head(5)
    if not resultado.empty:
        return formatear_respuesta(f"Mejores películas de {nombre_real}", resultado)
    return f"No encontré películas de {nombre_real}."


def recomendar_por_duracion(mensaje, minutos):
    base = df.copy()
    genero = extraer_genero(mensaje)
    if genero:
        base = base[base['genres'].str.contains(genero, case=False, na=False)]
    en_rango = base[
        (base['runtime'] >= minutos - 20) & (base['runtime'] <= minutos + 20)
    ]
    resultado = en_rango[en_rango['imdb_rating'] >= 6.0].sort_values('imdb_rating', ascending=False).head(5)
    if not resultado.empty:
        return formatear_respuesta("Películas que coinciden con la duración que buscas", resultado)
    # Sin filtro de rating antes de rendirnos
    resultado = en_rango.sort_values('imdb_rating', ascending=False).head(5)
    if not resultado.empty:
        return formatear_respuesta("Películas que coinciden con la duración que buscas", resultado)
    return "No encontré películas con esa duración exacta. Prueba con un rango distinto."


def recomendar_por_año(año):
    resultado = df[df['release_year'] == año]
    resultado = resultado[['title', 'genres', 'imdb_rating', 'release_year']].sort_values('imdb_rating', ascending=False).head(5)
    if not resultado.empty:
        return formatear_respuesta(f"Mejores películas del {año}", resultado)
    return f"No encontré películas del año {año}."


def recomendar_por_idioma(idioma):
    resultado = df[df['original_language'] == idioma]
    resultado = resultado[['title', 'genres', 'imdb_rating', 'release_year']].sort_values('imdb_rating', ascending=False).head(5)
    return formatear_respuesta("Películas en ese idioma", resultado)


def recomendar_familia():
    resultado = df[df['genres'].str.contains('Family|Animation', case=False, na=False)]
    resultado = resultado[resultado['imdb_rating'] >= 6.0].sort_values('imdb_rating', ascending=False).head(5)
    return formatear_respuesta("Películas perfectas para ver en familia", resultado)


def recomendar_sorpresa():
    resultado = df[df['imdb_rating'] >= 7.5]
    n = min(5, len(resultado))
    if n == 0:
        resultado = df.sort_values('imdb_rating', ascending=False).head(5)
    else:
        resultado = resultado.sample(n)
    return formatear_respuesta("Te recomiendo estas películas altamente valoradas", resultado)


def recomendar_por_genero(genero, mensaje_original=None):
    resultado = df[df['genres'].str.contains(re.escape(genero), case=False, na=False)]
    resultado = resultado[resultado['imdb_rating'] >= 6.0].sort_values('imdb_rating', ascending=False).head(5)
    if not resultado.empty:
        return formatear_respuesta(f"Mejores películas de {genero}", resultado)
    # Género válido pero sin resultados con buen rating: probamos sin el
    # filtro de calificación antes de rendirnos, para no dejar al usuario
    # con las manos vacías por un umbral demasiado estricto.
    resultado_sin_filtro = df[df['genres'].str.contains(re.escape(genero), case=False, na=False)]
    resultado_sin_filtro = resultado_sin_filtro.sort_values('imdb_rating', ascending=False).head(5)
    return formatear_respuesta(f"Películas de {genero}", resultado_sin_filtro)


def busqueda_semantica_o_error(texto_original):
    resultado = busqueda_semantica(texto_original)
    if resultado is not None and not resultado.empty:
        return formatear_respuesta("No encontré esa película exacta, pero esto puede interesarte", resultado)
    return f"No encontré la película '{texto_original}'. ¿Puedes verificar el nombre?"


def formatear_respuesta(titulo, df_resultado):
    if df_resultado is None or df_resultado.empty:
        return {
            'texto': 'No encontré películas que coincidan. Intenta con otros términos.',
            'peliculas': []
        }
    peliculas = df_resultado.to_dict('records')
    for p in peliculas:
        p['release_year'] = int(p.get('release_year', 0))
        p['imdb_rating'] = round(float(p.get('imdb_rating', 0)), 1)
    return {
        'texto': titulo + ':',
        'peliculas': peliculas
    }
