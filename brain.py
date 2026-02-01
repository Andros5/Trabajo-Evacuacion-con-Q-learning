import numpy as np
import random
import matplotlib.pyplot as plt
import os
import pickle

# Variables globales
q_table = {}
q_table_history = []

# --- Configuración del Modelo de Aprendizaje ---
ALPHA = 0.2        # Controla la velocidad de actualización de la Tabla Q 
GAMMA = 0.99       # Factor de descuento aplicado a las recompensas futuras 
EPSILON = 0.3      # Probabilidad inicial establecida para la exploración 
EPSILON_MIN = 0.05 # Límite inferior del azar en la toma de decisiones 
DECAY_RATE = 0.995 # Factor de enfriamiento para reducir el épsilon gradualmente

def reset_brain():
    global q_table, q_table_history, EPSILON
    q_table = {}
    q_table_history = []
    EPSILON = 0.3
    return "Cerebro reiniciado"

def choose_action(state):
    state = tuple(state)
    if state not in q_table:
        q_table[state] = np.zeros(4)
    if random.random() < EPSILON:
        return random.randint(0, 3)
    return int(np.argmax(q_table[state]))

def update(s, a, r, s_next):
    s, s_next = tuple(s), tuple(s_next)
    if s_next not in q_table:
        q_table[s_next] = np.zeros(4)
    q_predict = q_table[s][a]
    q_target = r + GAMMA * np.max(q_table[s_next])
    q_table[s][a] += ALPHA * (q_target - q_predict)
    return True

def decay_epsilon():
    global EPSILON
    q_table_history.append(len(q_table))
    if EPSILON > EPSILON_MIN:
        EPSILON *= DECAY_RATE
    return EPSILON


# Todo lo anterior es implementación propia del algoritmo de Q-Learning.
# Lo siguiente de temas de gráficos es generado por Gemini ya que no influía en la lógica del cerebro.
def generar_metricas(recompensas_list, tiempos_list, hito=0):
    # Convertimos a numpy arrays de forma segura
    r_arr = np.array(recompensas_list)
    t_arr = np.array(tiempos_list)
    n = len(r_arr)
    
    window = 10
    if n <= window:
        return f"Error: Pocos datos ({n} episodios). Necesitas más de {window}."

    if not os.path.exists('imagenes'):
        os.makedirs('imagenes')
    
    estados_evolucion = q_table_history[:n]
    rev_avg = np.convolve(r_arr, np.ones(window)/window, mode='valid')
    time_avg = np.convolve(t_arr, np.ones(window)/window, mode='valid')

    # Parámetros de estilo
    T_TITLE = 40      
    T_LABEL = 35      
    T_TICKS = 30      
    T_LEGEND = 25     
    L_WIDTH = 6       
    V_LINE_W = 5

    def plot_recompensa(ax):
        ax.plot(r_arr, alpha=0.2, color='#3498db')
        ax.plot(np.arange(window-1, n), rev_avg, color='#2980b9', linewidth=L_WIDTH, label='Media móvil')
        if 0 < hito < n:
            ax.axvline(x=hito, color='black', linestyle='--', linewidth=V_LINE_W, label='Cambio Entorno')
        ax.set_title('Convergencia de Recompensa', fontsize=T_TITLE, fontweight='bold', pad=40)
        ax.set_xlabel('Episodios', fontsize=T_LABEL, labelpad=20)
        ax.set_ylabel('Recompensa', fontsize=T_LABEL, labelpad=20)
        ax.tick_params(axis='both', labelsize=T_TICKS)
        ax.legend(fontsize=T_LEGEND)
        ax.grid(True, alpha=0.3)

    def plot_tiempo(ax):
        ax.plot(t_arr, alpha=0.2, color='#e74c3c')
        ax.plot(np.arange(window-1, n), time_avg, color='#c0392b', linewidth=L_WIDTH, label='Media móvil')
        if 0 < hito < n:
            ax.axvline(x=hito, color='black', linestyle='--', linewidth=V_LINE_W, label='Cambio Entorno')
        ax.set_title('Eficiencia Temporal (Ticks)', fontsize=T_TITLE, fontweight='bold', pad=40)
        ax.set_xlabel('Episodios', fontsize=T_LABEL, labelpad=20)
        ax.set_ylabel('Ticks', fontsize=T_LABEL, labelpad=20)
        ax.tick_params(axis='both', labelsize=T_TICKS)
        ax.legend(fontsize=T_LEGEND)
        ax.grid(True, alpha=0.3)

    def plot_estados(ax):
        ax.plot(estados_evolucion, color='#27ae60', linewidth=L_WIDTH)
        if 0 < hito < n:
            ax.axvline(x=hito, color='black', linestyle='--', linewidth=V_LINE_W, label='Cambio Entorno')
        ax.set_title('Crecimiento de la Tabla Q', fontsize=T_TITLE, fontweight='bold', pad=40)
        ax.set_xlabel('Episodios', fontsize=T_LABEL, labelpad=20)
        ax.set_ylabel('Estados Únicos', fontsize=T_LABEL, labelpad=20)
        ax.tick_params(axis='both', labelsize=T_TICKS)
        ax.grid(True, alpha=0.3)

    # Guardar Imagen 1: Rendimiento
    fig_r, (ax1, ax2) = plt.subplots(1, 2, figsize=(30, 12))
    plot_recompensa(ax1)
    plot_tiempo(ax2)
    plt.tight_layout(pad=7.0)
    fig_r.savefig('imagenes/2_rendimiento_evacuacion.png', dpi=300)
    plt.close(fig_r)

    # Guardar Imagen 2: Estados
    fig_e, ax = plt.subplots(1, 1, figsize=(16, 12))
    plot_estados(ax)
    plt.tight_layout(pad=7.0)
    fig_e.savefig('imagenes/3_complejidad_modelo.png', dpi=300)
    plt.close(fig_e)
    
    return f"OK: {n} episodios. Hito en {hito}."

# Funciones de guardado y carga de estado (Generadas por Gemini)

def guardar_estado(filepath, datos_netlogo):
    """
    Guarda la Q-Table, el historial y las variables de NetLogo en un archivo .pkl
    """
    global q_table, q_table_history, EPSILON
    
    paquete_guardado = {
        "q_table": q_table,
        "q_table_history": q_table_history,
        "epsilon": EPSILON,
        "netlogo_data": datos_netlogo  # Aquí guardamos lo que venga de NetLogo
    }
    
    try:
        with open(filepath, 'wb') as f:
            pickle.dump(paquete_guardado, f)
        return True
    except Exception as e:
        return str(e)

def cargar_estado(filepath):
    """
    Carga el archivo, restaura la memoria en Python y devuelve los datos de NetLogo
    """
    global q_table, q_table_history, EPSILON
    
    try:
        with open(filepath, 'rb') as f:
            datos = pickle.load(f)
            
        # 1. Restaurar cerebro (Python)
        q_table = datos["q_table"]
        q_table_history = datos["q_table_history"]
        EPSILON = datos["epsilon"]
        
        # 2. Devolver datos del cuerpo (para NetLogo)
        return datos["netlogo_data"]
    except Exception as e:
        return f"Error: {str(e)}"