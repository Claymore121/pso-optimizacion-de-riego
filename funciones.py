import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
import pyswarms as ps


# ----------------------------------------------------------------------------
# parametros generales del proyecto 
# ----------------------------------------------------------------------------

RADIO_COBERTURA = 1.5   # km 
PROFUNDIDAD_RAIZ = 300  # mm

# rango de humedad ideal de cada cultivo (%)
HUMEDAD_IDEAL = {
    'Maíz':   (30, 45),
    'Tomate': (25, 40),
    'Chile':  (20, 35),
}

# que tanto le afecta la falta de agua a cada cultivo
# el tomate es el mas delicado, luego el chile y el maiz aguanta un poco mas
PESO_CULTIVO = {
    'Tomate': 1.0,
    'Chile':  0.9,
    'Maíz':   0.8,
}

#  prioridad 
PESO_HUMEDAD = 0.35
PESO_TOPOGRAFIA = 0.20
PESO_SUELO = 0.30
PESO_TEMPERATURA = 0.15

# w = inercia
#  c1 = cognitivo
# c2 = social 
OPCIONES_PSO = {'c1': 0.8, 'c2': 0.5, 'w': 0.7}


# ----------------------------------------------------------------------------
# carga de datos
# ----------------------------------------------------------------------------

def cargar_datos(ruta="datos.csv"):
    # leemos el csv 
    datos = pd.read_csv(ruta, encoding="utf-8")

    # pasamos latitud y longitud a kilometros 
    # 1 grado de latitud = 111 km, longitud * coseno(latitud)
    lat0 = datos['Latitud'].min()
    lon0 = datos['Longitud'].min()
    datos['y_km'] = (datos['Latitud'] - lat0) * 111.0
    datos['x_km'] = (datos['Longitud'] - lon0) * 111.0 * np.cos(np.radians(datos['Latitud'].mean()))

    # la tabla no trae materia organica ni erosion, entonces usamos el promedio
    # actual de la region (menos de 1% de materia organica) y sin erosion
    if 'MateriaOrganica' not in datos.columns:
        datos['MateriaOrganica'] = 1.0
    if 'Erosion' not in datos.columns:
        datos['Erosion'] = 0

    return datos


def km_a_coordenadas(x, y, datos):
    lat0 = datos['Latitud'].min()
    lon0 = datos['Longitud'].min()
    lat = lat0 + y / 111.0
    lon = lon0 + x / (111.0 * np.cos(np.radians(datos['Latitud'].mean())))
    return lat, lon


# ----------------------------------------------------------------------------
# prioridad de cada punto (que tan importante es vigilarlo)
# ----------------------------------------------------------------------------

def calcular_prioridad(datos):
    # topografia, cultivo,humedad, temperatura y suelo
    # entre mas alta la prioridad, mas necesita un sensor cerca ese punto

    # humedad
    hum_factor = []
    for hum, cultivo in zip(datos['Humedad'], datos['Cultivo']):
        minimo, maximo = HUMEDAD_IDEAL[cultivo]
        ideal = (minimo + maximo) / 2
        hum_factor.append(min(abs(hum - ideal) / ideal, 1))
    hum_factor = np.array(hum_factor)

    # topografia
    elev = datos['Elevacion'].values
    topo_factor = np.clip(abs(elev - elev.mean()) / 40, 0, 1)

    # suelo
    # 4 dS/m   1.5% es la materia organica que habia hace dos decadas
    sal = np.clip(datos['Salinidad'].values / 4, 0, 1)
    mo = np.clip((1.5 - datos['MateriaOrganica'].values) / 1.5, 0, 1)
    ero = datos['Erosion'].values
    suelo_factor = 0.5 * sal + 0.3 * mo + 0.2 * ero

    # temperatura
    temp_factor = np.clip((datos['Temperatura'].values - 20) / 20, 0, 1)

    combinado = (PESO_HUMEDAD * hum_factor
                 + PESO_TOPOGRAFIA * topo_factor
                 + PESO_SUELO * suelo_factor
                 + PESO_TEMPERATURA * temp_factor)

    peso = datos['Cultivo'].map(PESO_CULTIVO).values
    prioridad = peso * (0.2 + 0.8 * combinado)
    return prioridad


def puntos_criticos(datos):
    # un punto es critico si tiene mucha sal o esta muy seco o muy humedo
    return ((datos['Salinidad'] > 2.5) | (datos['Humedad'] < 15) | (datos['Humedad'] > 40)).values


# ----------------------------------------------------------------------------
# funcion objetivo del PSO
# ----------------------------------------------------------------------------

def costo_configuracion(sensores, puntos, prioridad):
    # calculamos la distancia de cada punto a su sensor mas cercano
    distancias = cdist(puntos, sensores).min(axis=1)
    return np.sum(prioridad * distancias) / np.sum(prioridad)


def crear_funcion_objetivo(datos):
    # pyswarms le manda a la funcion todas las particulas juntas
    # cada particula es una ubicacion completa de sensores: [x1, y1, x2, y2, ...]
    puntos = datos[['x_km', 'y_km']].values
    prioridad = calcular_prioridad(datos)

    def funcion_objetivo(posiciones):
        costos = np.zeros(posiciones.shape[0])
        for i in range(posiciones.shape[0]):
            sensores = posiciones[i].reshape(-1, 2)
            costos[i] = costo_configuracion(sensores, puntos, prioridad)
        return costos

    return funcion_objetivo


def ejecutar_pso(datos, num_sensores=10, num_particulas=80, iteraciones=200,
                 opciones=None, semilla=None, mostrar=False):
    #corremos el PSO con pyswarms
    if opciones is None:
        opciones = OPCIONES_PSO
    if semilla is not None:
        np.random.seed(semilla)

    # limites del campo, los sensores no se pueden salir del terreno
    x_min, x_max = datos['x_km'].min(), datos['x_km'].max()
    y_min, y_max = datos['y_km'].min(), datos['y_km'].max()
    limites = (np.array([x_min, y_min] * num_sensores),
               np.array([x_max, y_max] * num_sensores))

    optimizador = ps.single.GlobalBestPSO(
        n_particles=num_particulas,
        dimensions=2 * num_sensores,
        options=opciones,
        bounds=limites
    )

    funcion_objetivo = crear_funcion_objetivo(datos)
    mejor_costo, mejor_posicion = optimizador.optimize(funcion_objetivo, iters=iteraciones, verbose=mostrar)

    sensores = mejor_posicion.reshape(-1, 2)
    return sensores, mejor_costo, optimizador.cost_history


# ----------------------------------------------------------------------------
# otras formas de poner sensores (para comparar contra el PSO)
# ----------------------------------------------------------------------------

def ubicacion_aleatoria(datos, num_sensores=10):
    x = np.random.uniform(datos['x_km'].min(), datos['x_km'].max(), num_sensores)
    y = np.random.uniform(datos['y_km'].min(), datos['y_km'].max(), num_sensores)
    return np.column_stack([x, y])


def ubicacion_cuadricula(datos, num_sensores=10):
    # como se haria a mano
    columnas = int(np.ceil(np.sqrt(num_sensores)))
    filas = int(np.ceil(num_sensores / columnas))
    x_min, x_max = datos['x_km'].min(), datos['x_km'].max()
    y_min, y_max = datos['y_km'].min(), datos['y_km'].max()
    xs = np.linspace(x_min, x_max, columnas + 2)[1:-1]
    ys = np.linspace(y_min, y_max, filas + 2)[1:-1]
    sensores = [[x, y] for y in ys for x in xs]
    return np.array(sensores[:num_sensores])


# ----------------------------------------------------------------------------
# metricas y eficiencia de riego
# ----------------------------------------------------------------------------

def agua_necesaria(datos, cubiertos):
    
    mm_por_punto = PROFUNDIDAD_RAIZ / 100 
    agua_sin_sensor = np.maximum(0, 45 - datos['Humedad'].values) * mm_por_punto

    agua_con_sensor = []
    for hum, cultivo in zip(datos['Humedad'], datos['Cultivo']):
        minimo, maximo = HUMEDAD_IDEAL[cultivo]
        ideal = (minimo + maximo) / 2
        agua_con_sensor.append(max(0, ideal - hum) * mm_por_punto)
    agua_con_sensor = np.array(agua_con_sensor)

    # los puntos que no tienen sensor cerca se siguen regando parejo
    agua_final = np.where(cubiertos, agua_con_sensor, agua_sin_sensor)
    return agua_sin_sensor.sum(), agua_final.sum()


def evaluar(sensores, datos):
    # sacamos todas las metricas 
    puntos = datos[['x_km', 'y_km']].values
    prioridad = calcular_prioridad(datos)
    distancias = cdist(puntos, sensores).min(axis=1)
    cubiertos = distancias <= RADIO_COBERTURA
    criticos = puntos_criticos(datos)

    agua_base, agua_sensores = agua_necesaria(datos, cubiertos)

    resultado = {
        'costo': costo_configuracion(sensores, puntos, prioridad),
        'cobertura_%': cubiertos.mean() * 100,
        'criticos_cubiertos_%': cubiertos[criticos].mean() * 100 if criticos.any() else 100,
        'distancia_promedio_km': distancias.mean(),
        'distancia_maxima_km': distancias.max(),
        'agua_sin_sensores_mm': agua_base,
        'agua_con_sensores_mm': agua_sensores,
        'ahorro_agua_%': (1 - agua_sensores / agua_base) * 100,
    }
    # cobertura por cada cultivo
    for cultivo in HUMEDAD_IDEAL:
        mascara = (datos['Cultivo'] == cultivo).values
        resultado[f'cobertura_{cultivo}_%'] = cubiertos[mascara].mean() * 100
    return resultado
