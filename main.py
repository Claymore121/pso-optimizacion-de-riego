# main.py
# programa principal: corre el PSO con los datos reales de Guasave, Sinaloa
# imprime donde poner cada sensor, compara contra ponerlos al azar o en cuadricula
# y guarda las graficas en la carpeta resultados

import os
import time
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from funciones import (cargar_datos, calcular_prioridad, ejecutar_pso, evaluar,
                       ubicacion_aleatoria, ubicacion_cuadricula, km_a_coordenadas,
                       RADIO_COBERTURA)

# parametros que se pueden cambiar
NUM_SENSORES = 10
NUM_PARTICULAS = 80
ITERACIONES = 200
SEMILLA = 42

os.makedirs("resultados", exist_ok=True)


# 1. cargamos los datos
datos = cargar_datos("datos.csv")
print("Primeras filas de los datos:\n")
print(datos[['Humedad', 'Cultivo', 'Elevacion', 'Salinidad', 'Temperatura', 'Latitud', 'Longitud']].head())
print("\nPuntos por cultivo:")
print(datos['Cultivo'].value_counts().to_string())
print(f"\nTamano del campo: {datos['x_km'].max():.1f} km x {datos['y_km'].max():.1f} km")


# 2. corremos el PSO
print(f"\nCorriendo PSO con {NUM_PARTICULAS} particulas, {ITERACIONES} iteraciones y {NUM_SENSORES} sensores...")
inicio = time.time()
sensores_pso, mejor_costo, historial = ejecutar_pso(datos, NUM_SENSORES, NUM_PARTICULAS,
                                                   ITERACIONES, semilla=SEMILLA, mostrar=True)
tiempo = time.time() - inicio
print(f"Tiempo de ejecucion: {tiempo:.2f} segundos")
print(f"Mejor costo encontrado: {mejor_costo:.4f}")

print("\nUbicacion de los sensores (latitud, longitud):")
for i, (x, y) in enumerate(sensores_pso, start=1):
    lat, lon = km_a_coordenadas(x, y, datos)
    print(f"Sensor {i}: Latitud {lat:.6f}, Longitud {lon:.6f}")


# 3. comparamos contra las formas manuales
# la aleatoria la repetimos 30 veces y sacamos el promedio para que sea justo
np.random.seed(SEMILLA)
res_aleatorias = [evaluar(ubicacion_aleatoria(datos, NUM_SENSORES), datos) for _ in range(30)]
res_aleatoria = {k: np.mean([r[k] for r in res_aleatorias]) for k in res_aleatorias[0]}
sensores_cuad = ubicacion_cuadricula(datos, NUM_SENSORES)
res_cuadricula = evaluar(sensores_cuad, datos)
res_pso = evaluar(sensores_pso, datos)

print("\n" + "=" * 70)
print(f"{'Metrica':<28}{'Aleatoria':>13}{'Cuadricula':>13}{'PSO':>13}")
print("=" * 70)
for clave in res_pso:
    print(f"{clave:<28}{res_aleatoria[clave]:>13.2f}{res_cuadricula[clave]:>13.2f}{res_pso[clave]:>13.2f}")

mejora = (res_cuadricula['costo'] - res_pso['costo']) / res_cuadricula['costo'] * 100
print(f"\nEl PSO baja el costo {mejora:.1f}% contra la cuadricula")
print(f"Ahorro de agua estimado con los sensores del PSO: {res_pso['ahorro_agua_%']:.1f}%")


# 4. graficas
colores = {'Maíz': 'green', 'Chile': 'red', 'Tomate': 'orange'}

# mapa de cultivos con los sensores y su radio de cobertura
plt.figure(figsize=(10, 8))
for cultivo, color in colores.items():
    d = datos[datos['Cultivo'] == cultivo]
    plt.scatter(d['x_km'], d['y_km'], c=color, label=cultivo, alpha=0.6)
for i, (x, y) in enumerate(sensores_pso, start=1):
    plt.scatter(x, y, c='blue', marker='X', s=150)
    plt.gca().add_patch(plt.Circle((x, y), RADIO_COBERTURA, color='blue', alpha=0.15))
    plt.text(x, y + 0.25, f'S{i}', color='blue', fontweight='bold')
plt.scatter([], [], c='blue', marker='X', s=100, label='Sensor PSO')
plt.xlabel('Este (km)')
plt.ylabel('Norte (km)')
plt.title(f'Ubicacion de sensores con PSO - cobertura {res_pso["cobertura_%"]:.0f}%')
plt.axis('equal')
plt.grid(True, alpha=0.3)
plt.legend()
plt.savefig("resultados/mapa_sensores_pso.png", dpi=120)

# mapa de prioridad: donde mas se necesita un sensor
plt.figure(figsize=(10, 8))
prioridad = calcular_prioridad(datos)
puntos = plt.scatter(datos['x_km'], datos['y_km'], c=prioridad, cmap='YlOrRd', s=80, edgecolors='gray')
plt.colorbar(puntos, label='Prioridad (topografia + cultivo + suelo + humedad)')
plt.scatter(sensores_pso[:, 0], sensores_pso[:, 1], c='blue', marker='X', s=150, label='Sensor PSO')
plt.xlabel('Este (km)')
plt.ylabel('Norte (km)')
plt.title('Prioridad de cada punto de muestreo')
plt.axis('equal')
plt.legend()
plt.savefig("resultados/mapa_prioridad.png", dpi=120)

# convergencia del PSO
plt.figure(figsize=(9, 5))
plt.plot(historial, linewidth=2)
plt.xlabel('Iteracion')
plt.ylabel('Mejor costo (km ponderados)')
plt.title('Convergencia del PSO')
plt.grid(True, alpha=0.3)
plt.savefig("resultados/convergencia_pso.png", dpi=120)

# comparacion de metodos
fig, ejes = plt.subplots(1, 3, figsize=(14, 4.5))
metodos = ['Aleatoria', 'Cuadricula', 'PSO']
for eje, clave, titulo in zip(ejes,
                              ['cobertura_%', 'criticos_cubiertos_%', 'ahorro_agua_%'],
                              ['Cobertura (%)', 'Puntos criticos cubiertos (%)', 'Ahorro de agua (%)']):
    valores = [res_aleatoria[clave], res_cuadricula[clave], res_pso[clave]]
    sns.barplot(x=metodos, y=valores, hue=metodos, palette=['gray', 'tan', 'steelblue'], legend=False, ax=eje)
    eje.set_title(titulo)
    for j, v in enumerate(valores):
        eje.text(j, v + 1, f'{v:.1f}', ha='center')
plt.tight_layout()
plt.savefig("resultados/comparacion_metodos.png", dpi=120)

print("\nGraficas guardadas en la carpeta resultados")
plt.show()
