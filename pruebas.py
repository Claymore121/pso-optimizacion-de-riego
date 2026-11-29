# pruebas.py
# pruebas de funcionamiento del PSO en diferentes configuraciones de terreno
# 1) 5 tipos de terreno: real, plano, con microrelieve, salino y suelo degradado
# 2) cuantos sensores convienen (de 4 a 16)
# 3) repetir el PSO con varias semillas para ver si siempre llega a lo mismo
# 4) probar distintos parametros del PSO (w, c1, c2)
# todo se guarda en la carpeta resultados (tablas csv y graficas)

import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from funciones import (cargar_datos, calcular_prioridad, ejecutar_pso, evaluar,
                       ubicacion_aleatoria, ubicacion_cuadricula, RADIO_COBERTURA)

NUM_SENSORES = 10
os.makedirs("resultados", exist_ok=True)
datos_reales = cargar_datos("datos.csv")


# ----------------------------------------------------------------------------
# creamos los terrenos de prueba a partir de los datos reales
# (mismos puntos y cultivos, solo cambiamos la topografia o el suelo)
# ----------------------------------------------------------------------------

def crear_terrenos(datos):
    np.random.seed(0)
    terrenos = {}

    # los datos tal cual vienen de la tabla de Guasave
    terrenos['Guasave real'] = datos.copy()

    # terreno totalmente plano: todo a 30 m con variaciones de medio metro
    plano = datos.copy()
    plano['Elevacion'] = 30 + np.random.normal(0, 0.5, len(plano))
    terrenos['Plano'] = plano

    # terreno con microrelieve: lomitas y bajos entre 10 y 50 m
    relieve = datos.copy()
    relieve['Elevacion'] = np.clip(30 + 15 * np.sin(relieve['x_km'] / 1.5) * np.cos(relieve['y_km'] / 1.5)
                                   + np.random.normal(0, 2, len(relieve)), 10, 50)
    terrenos['Microrelieve'] = relieve

    #  zona con mal drenaje: en las partes bajas (menos de 25 m) se junta la sal
    salino = datos.copy()
    bajos = salino['Elevacion'] < 25
    salino.loc[bajos, 'Salinidad'] = salino.loc[bajos, 'Salinidad'] + 2.0
    terrenos['Salino mal drenaje'] = salino

    # suelo degradado: poca materia organica (0.5 a 1%) y 30% de parcelas con erosion
    degradado = datos.copy()
    degradado['MateriaOrganica'] = np.random.uniform(0.5, 1.0, len(degradado))
    degradado['Erosion'] = (np.random.random(len(degradado)) < 0.3).astype(int)
    terrenos['Suelo degradado'] = degradado

    return terrenos


def promedio_aleatorio(datos, num_sensores, veces=30):
    resultados = [evaluar(ubicacion_aleatoria(datos, num_sensores), datos) for _ in range(veces)]
    return {k: np.mean([r[k] for r in resultados]) for k in resultados[0]}


# ----------------------------------------------------------------------------
# prueba 1: diferentes terrenos
# ----------------------------------------------------------------------------
print("PRUEBA 1: diferentes configuraciones de terreno")
terrenos = crear_terrenos(datos_reales)
filas = []
sensores_por_terreno = {}

for nombre, datos in terrenos.items():
    np.random.seed(1)
    aleatoria = promedio_aleatorio(datos, NUM_SENSORES)
    cuadricula = evaluar(ubicacion_cuadricula(datos, NUM_SENSORES), datos)
    inicio = time.time()
    sensores, costo, historial = ejecutar_pso(datos, NUM_SENSORES, semilla=42)
    tiempo = time.time() - inicio
    pso = evaluar(sensores, datos)
    sensores_por_terreno[nombre] = sensores

    for metodo, r in [('Aleatoria', aleatoria), ('Cuadricula', cuadricula), ('PSO', pso)]:
        fila = {'terreno': nombre, 'metodo': metodo}
        fila.update(r)
        fila['tiempo_s'] = tiempo if metodo == 'PSO' else 0
        filas.append(fila)

    print(f"  {nombre:<20} costo PSO {pso['costo']:.3f} | cobertura {pso['cobertura_%']:.0f}% "
          f"| criticos {pso['criticos_cubiertos_%']:.0f}% | ahorro agua {pso['ahorro_agua_%']:.1f}% "
          f"| cuadricula {cuadricula['costo']:.3f} | {tiempo:.2f}s")

tabla_terrenos = pd.DataFrame(filas)
tabla_terrenos.to_csv("resultados/prueba1_terrenos.csv", index=False)

# grafica: mapas de cada terreno con sus sensores
fig, ejes = plt.subplots(2, 3, figsize=(16, 10))
ejes = ejes.flatten()
for eje, (nombre, datos) in zip(ejes, terrenos.items()):
    prioridad = calcular_prioridad(datos)
    puntos = eje.scatter(datos['x_km'], datos['y_km'], c=prioridad, cmap='YlOrRd', s=50,
                         edgecolors='gray', vmin=0.15, vmax=0.75)
    sensores = sensores_por_terreno[nombre]
    eje.scatter(sensores[:, 0], sensores[:, 1], c='blue', marker='X', s=120)
    for x, y in sensores:
        eje.add_patch(plt.Circle((x, y), RADIO_COBERTURA, color='blue', alpha=0.1))
    eje.set_title(nombre)
    eje.set_aspect('equal')
ejes[-1].axis('off')
fig.colorbar(puntos, ax=ejes[-1], label='Prioridad del punto')
plt.suptitle('Sensores ubicados por el PSO en cada terreno (color = prioridad)')
plt.tight_layout()
plt.savefig("resultados/prueba1_mapas_terrenos.png", dpi=110)

# grafica: comparacion de costo por terreno y metodo
plt.figure(figsize=(11, 5))
sns.barplot(data=tabla_terrenos, x='terreno', y='costo', hue='metodo',
            palette=['gray', 'tan', 'steelblue'])
plt.ylabel('Costo (km ponderados, menor es mejor)')
plt.xlabel('')
plt.title('Costo por terreno: aleatoria vs cuadricula vs PSO')
plt.tight_layout()
plt.savefig("resultados/prueba1_costo_terrenos.png", dpi=110)


# ----------------------------------------------------------------------------
# prueba 2: cuantos sensores poner
# ----------------------------------------------------------------------------
print("\nPRUEBA 2: numero de sensores (datos reales)")
filas = []
for n in [4, 6, 8, 10, 12, 14, 16]:
    sensores, costo, _ = ejecutar_pso(datos_reales, n, semilla=42)
    r = evaluar(sensores, datos_reales)
    filas.append({'sensores': n, 'costo': r['costo'], 'cobertura_%': r['cobertura_%'],
                  'criticos_cubiertos_%': r['criticos_cubiertos_%'], 'ahorro_agua_%': r['ahorro_agua_%']})
    print(f"  {n:>2} sensores: cobertura {r['cobertura_%']:.0f}% | ahorro agua {r['ahorro_agua_%']:.1f}%")
tabla_sensores = pd.DataFrame(filas)
tabla_sensores.to_csv("resultados/prueba2_num_sensores.csv", index=False)

plt.figure(figsize=(9, 5))
plt.plot(tabla_sensores['sensores'], tabla_sensores['cobertura_%'], 'o-', label='Cobertura (%)')
plt.plot(tabla_sensores['sensores'], tabla_sensores['criticos_cubiertos_%'], 's-', label='Criticos cubiertos (%)')
plt.plot(tabla_sensores['sensores'], tabla_sensores['ahorro_agua_%'], '^-', label='Ahorro de agua (%)')
plt.xlabel('Numero de sensores')
plt.ylabel('%')
plt.title('Efecto del numero de sensores')
plt.grid(True, alpha=0.3)
plt.legend()
plt.savefig("resultados/prueba2_num_sensores.png", dpi=110)


# ----------------------------------------------------------------------------
# prueba 3: repetir con distintas semillas
# ----------------------------------------------------------------------------
print("\nPRUEBA 3: repetibilidad con 10 semillas distintas")
filas = []
historiales = []
for semilla in range(10):
    inicio = time.time()
    sensores, costo, historial = ejecutar_pso(datos_reales, NUM_SENSORES, semilla=semilla)
    tiempo = time.time() - inicio
    r = evaluar(sensores, datos_reales)
    historiales.append(historial)
    filas.append({'semilla': semilla, 'costo': costo, 'cobertura_%': r['cobertura_%'],
                  'ahorro_agua_%': r['ahorro_agua_%'], 'tiempo_s': tiempo})
tabla_semillas = pd.DataFrame(filas)
tabla_semillas.to_csv("resultados/prueba3_semillas.csv", index=False)
print(f"  costo promedio {tabla_semillas['costo'].mean():.4f} +- {tabla_semillas['costo'].std():.4f}")
print(f"  cobertura promedio {tabla_semillas['cobertura_%'].mean():.1f}% +- {tabla_semillas['cobertura_%'].std():.1f}")
print(f"  tiempo promedio {tabla_semillas['tiempo_s'].mean():.2f} s")

plt.figure(figsize=(9, 5))
for h in historiales:
    plt.plot(h, alpha=0.6)
plt.xlabel('Iteracion')
plt.ylabel('Mejor costo')
plt.title('Convergencia del PSO con 10 semillas distintas')
plt.grid(True, alpha=0.3)
plt.savefig("resultados/prueba3_convergencia_semillas.png", dpi=110)


# ----------------------------------------------------------------------------
# prueba 4: parametros del PSO
# ----------------------------------------------------------------------------
print("\nPRUEBA 4: parametros del PSO (promedio de 5 corridas)")
configuraciones = {
    'w=0.9 c1=2.0 c2=2.0 (explora mucho)': {'w': 0.9, 'c1': 2.0, 'c2': 2.0},
    'w=0.7 c1=1.5 c2=1.5 (balanceado)':    {'w': 0.7, 'c1': 1.5, 'c2': 1.5},
    'w=0.7 c1=0.8 c2=0.5 (el que usamos)': {'w': 0.7, 'c1': 0.8, 'c2': 0.5},
    'w=0.4 c1=1.0 c2=2.0 (muy social)':    {'w': 0.4, 'c1': 1.0, 'c2': 2.0},
}
filas = []
for nombre, opciones in configuraciones.items():
    costos = [ejecutar_pso(datos_reales, NUM_SENSORES, opciones=opciones, semilla=s)[1] for s in range(5)]
    filas.append({'configuracion': nombre, 'costo_promedio': np.mean(costos), 'desviacion': np.std(costos),
                  'mejor_costo': np.min(costos)})
    print(f"  {nombre:<38} costo {np.mean(costos):.4f} +- {np.std(costos):.4f}")
tabla_param = pd.DataFrame(filas)
tabla_param.to_csv("resultados/prueba4_parametros.csv", index=False)

print("\nPruebas terminadas, todo quedo en la carpeta resultados")
