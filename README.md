# School Evacuation with Reinforcement Learning

**Author:** Andrés Rubio Ramos  
**Course:** Synthesis, Verification, and Reasoning of Intelligent Agents  
**Degree:** Master’s Degree in Logic, Computation, and Artificial Intelligence

## Overview

This project combines a **NetLogo 7.0.0** simulation with a **Python** module that trains an agent using **Q-learning**. The agent learns to evacuate a dynamic school environment while avoiding collisions and obstacles.

## Files

* `evacuacion.nlogox`: Main simulation model, including the interface and environment.
* `brain.py`: Python module with the reinforcement learning logic, including the Q-table and update functions.
* `modelo_entrenado.pkl`: Saved state containing the Q-table and the agent’s memory after 130,000 training iterations.

## Prerequisites

1. Install **NetLogo 7.0.0**.
2. Install **Python 3** and configure it for NetLogo’s `py` extension.
3. Install the required Python packages:

```bash
pip install numpy matplotlib
```

## Loading and running the trained model

Follow these steps to run the simulation with the agent’s learned policy without retraining it.

### 1. Put the files in the same folder

* `evacuacion.nlogox`
* `brain.py`
* `modelo_entrenado.pkl`

### 2. Load the model in NetLogo

1. Open `evacuacion.nlogox`.
2. Click `Setup` and wait for the Python extension to initialize.
3. Click `Importar Estado` (Import State) and select `modelo_entrenado.pkl`.
4. After a successful import, the exploration parameter (`EPSILON`) automatically drops to its minimum value so the agent primarily exploits its learned policy.

### 3. Run the simulation

* Click **Go** / **Ejecutar**.
* The agent follows its learned policy toward the exit, trying to avoid conflict zones it encountered during training.

---

## References

### Course topics

This project builds on the following course topics:

* **1.1. Intelligent Agents:** The agent architecture and its interaction with the environment.
* **1.2. MAS/ABM Modeling with NetLogo:** Implementing the multi-agent simulation environment.
* **3.3. Markov Decision Processes (MDPs):** Modeling the evacuation in terms of states, actions, and transitions.
* **3.5. Reinforcement Learning:** Using Q-learning to solve the MDP without a model of the environment.

### External reference

* **Sutton, R. S., & Barto, A. G. (2018).** *Reinforcement Learning: An Introduction* (2nd ed.). The MIT Press.
* **How it informed this project:** The book was the main reference for the Bellman equation, the epsilon-greedy strategy for balancing exploration and exploitation, and reward shaping techniques used to improve convergence.
