# Proyecto: Evacuación Escolar con Aprendizaje por Refuerzo

**Autor:** Andrés Rubio Ramos
**Asignatura:** Síntesis, Verificación y Razonamiento de Agentes Inteligentes
**Titulación:** Máster Universitario en Lógica, Computación e Inteligencia Artificial

## Descripción

Este proyecto implementa una simulación en **NetLogo 7.0.0** que integra un "cerebro" en **Python** para entrenar a un agente inteligente mediante **Q-Learning**. El objetivo es que el agente aprenda a evacuar un entorno escolar dinámico evitando colisiones y obstáculos.

## Estructura de Archivos

* `evacuacion.nlogox`: Modelo principal de simulación (Interfaz y entorno).
* `brain.py`: Módulo de Python que contiene la lógica de Aprendizaje por Refuerzo (Q-Table, funciones de actualización).
* `modelo_entrenado.pkl`: Archivo de estado que contiene la Q-Table y la memoria del agente tras 130.000 iteraciones de entrenamiento.

## Requisitos Previos

1. **NetLogo 7.0.0** instalado.
2. **Python 3** instalado y configurado en la extensión `py` de NetLogo.
3. Librerías de Python necesarias:
```bash
pip install numpy matplotlib

```



## Guía de Uso e Importación del Modelo

Sigue estos pasos para cargar el conocimiento adquirido por el agente y probar la simulación sin necesidad de re-entrenar:

### 1. Ubicación de Archivos

Asegúrate de que los tres archivos principales estén en la **misma carpeta**:

* `evacuacion.nlogox`
* `brain.py`
* `modelo_entrenado.pkl`

### 2. Carga en NetLogo

1. Abre el archivo `evacuacion.nlogox`.
2. Espera a que la extensión de Python se inicie (al presionar `Setup`).
3. Utiliza el botón de `Importar Estado` seleccionando el archivo `modelo_entrenado.pkl`.


4. Si la carga es exitosa, la variable de exploración (`EPSILON`) se ajustará automáticamente a su valor mínimo (explotación), indicando que el agente usará su conocimiento previo.

### 3. Ejecución

* Pulsa **Go** / **Ejecutar**.
* El agente navegará hacia la salida utilizando la política óptima aprendida, tratando de evitar en lo posible las zonas de conflicto identificadas durante el entrenamiento.

---

## Bibliografía y Referencias

### Temario de la Asignatura

Este trabajo se fundamenta en los siguientes bloques teóricos del curso:

* **1.1. Agentes Inteligentes:** Definición de la arquitectura del agente y su interacción con el entorno.
* **1.2. Modelado MAS/ABM con NetLogo:** Implementación del entorno de simulación multi-agente.
* **3.3. Procesos de Decisión de Markov (MDP):** Formalización del problema de evacuación (Estados, Acciones, Transiciones).
* **3.5. Aprendizaje por Refuerzo:** Implementación del algoritmo Q-Learning para la resolución del MDP sin modelo previo.

### Bibliografía Externa

* **Sutton, R. S., & Barto, A. G. (2018).** *Reinforcement Learning: An Introduction* (2.ª ed.). The MIT Press.
* **Aplicación en el proyecto:** Esta obra ha sido la referencia principal para la formulación de la **Ecuación de Bellman**, el diseño de la estrategia de selección de acciones **Epsilon-Greedy** (balance entre exploración y explotación) y las técnicas de **Reward Shaping** para optimizar la convergencia del agente.