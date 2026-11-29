# Optimizacion de Riego usando PSO
En este proyecto usamos el algoritmo de enjambre de particulas (PSO) para decidir donde poner los sensores de humedad en un campo agricola de Guasave, Sinaloa. La idea es poner los sensores donde mas se necesitan para regar mejor y gastar menos agua.

El PSO toma en cuenta las variables que pide el proyecto:

- **Topografia**: las micro variaciones de altura (lo alto se seca, lo bajo se encharca).
- **Cultivo**: maiz, tomate y chile necesitan diferente humedad y aguantan distinto la falta de agua.
- **Suelo**: salinidad, materia organica y erosion.
- **Humedad y temperatura** de cada punto de muestreo.

Los datos son los 100 puntos de la tabla del proyecto (`datos.csv`), con su latitud y longitud.

Alumnos:
Luis Angel Lopez Ibarra
Usiel Garcia Rodriguez

## Como correrlo

Necesitas Python 3 y tener `datos.csv` en la misma carpeta que los `.py`.

```
pip install -r requirements.txt
python main.py
python pruebas.py
```

