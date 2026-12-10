import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# CONFIGURACIÓN DE LA PÁGINA
# ==========================================
st.set_page_config(page_title="Simulador de Presión", layout="wide")
st.title("Perfil de Presión en Medio Poroso")
st.markdown("Parámetros para ver el perfil de presión.")

# ==========================================
# BARRA LATERAL (INPUTS DEL USUARIO)
# ==========================================
st.sidebar.header("Parámetros: ")

k_md = st.sidebar.number_input("Permeabilidad (mD)", value=10.0, step=1.0)
mu_cp = st.sidebar.number_input("Viscosidad (cp)", value=10.0, step=1.0)
c_psi = st.sidebar.number_input("Compresibilidad (psi⁻¹)", value=20e-6, format="%.6f", step=1e-6)
L_ft = st.sidebar.number_input("Longitud (ft)", value=400.0, step=10.0)
phi = st.sidebar.number_input("Porosidad (fracción)", value=0.20, step=0.01)

st.sidebar.header("Condiciones de Frontera e Iniciales")
p_init = st.sidebar.number_input("Presión Inicial (psi)", value=1000.0, step=10.0)
p_left = st.sidebar.number_input("Presión en X=0 (psi)", value=0.0, step=10.0)
p_right = st.sidebar.number_input("Presión en X=L (psi)", value=1000.0, step=10.0)

st.sidebar.header("Parámetros del Modelo (Malla)")
dx = st.sidebar.number_input("Delta X (ft)", value=100.0, step=10.0)
IMAX = st.sidebar.number_input("Número de celdas (IMAX)", value=5, step=1)

st.sidebar.header("Tiempos")
metodo = st.sidebar.selectbox("Selecciona el Método", ["Implícito (Thomas)", "Explícito"])
dt_dias = st.sidebar.number_input("Delta t (días)", value=5.0 if metodo == "Implícito (Thomas)" else 2.5, step=0.5)

# Tiempos a graficar (el usuario puede escribir una lista)
tiempos_str = st.sidebar.text_input("Tiempos a graficar (separados por coma)", "0, 5, 10, 20, 30, 80")
try:
    tiempos_graficar = [float(t.strip()) for t in tiempos_str.split(',')]
except:
    st.sidebar.error("Error en el formato de tiempos. Usa números separados por coma.")
    tiempos_graficar = [0, 5, 10, 20, 30, 80]

# ==========================================
# LÓGICA DE CÁLCULO
# ==========================================
# Cálculo del coeficiente de difusividad (alpha)
# alpha = (0.00633 * k) / (mu * phi * c)
alpha = (0.00633 * k_md) / (mu_cp * phi * c_psi)

def resolver_flujo(dt_dias, metodo_elegido):
    x = np.linspace(0, L_ft, int(IMAX) + 2)
    N_nodos = len(x)
    lam = alpha * dt_dias / (dx**2)
    
    advertencia = None
    if metodo_elegido == "Explícito" and lam > 0.5:
        advertencia = f"ADVERTENCIA: Lambda = {lam:.2f} > 0.5. El método explícito es INESTABLE con este dt. Disminuye el dt o usa el método implícito."
        st.warning(advertencia)
    
    pasos_totales = int(max(tiempos_graficar) / dt_dias) + 2
    P = np.zeros((pasos_totales, N_nodos))
    
    P[0, :] = p_init
    P[0, 0] = p_left
    P[0, -1] = p_right
    
    for n in range(0, pasos_totales - 1):
        if metodo_elegido == "Explícito":
            for i in range(1, N_nodos - 1):
                P[n+1, i] = P[n, i] + lam * (P[n, i+1] - 2*P[n, i] + P[n, i-1])
        else:
            # Método Implícito (Thomas)
            a = np.full(N_nodos - 2, -lam)
            b = np.full(N_nodos - 2, 1 + 2*lam)
            c = np.full(N_nodos - 2, -lam)
            
            d = np.zeros(N_nodos - 2)
            for i in range(1, N_nodos - 1):
                d[i-1] = P[n, i]
            d[0] += lam * p_left
            d[-1] += lam * p_right
            
            n_int = len(d)
            c_prima = np.zeros(n_int)
            d_prima = np.zeros(n_int)
            x_sol = np.zeros(n_int)
            
            c_prima[0] = c[0] / b[0]
            d_prima[0] = d[0] / b[0]
            for i in range(1, n_int):
                if i < n_int - 1:
                    c_prima[i] = c[i] / (b[i] - a[i] * c_prima[i-1])
                d_prima[i] = (d[i] - a[i] * d_prima[i-1]) / (b[i] - a[i] * c_prima[i-1])
            
            x_sol[-1] = d_prima[-1]
            for i in range(n_int - 2, -1, -1):
                x_sol[i] = d_prima[i] - c_prima[i] * x_sol[i+1]
            
            P[n+1, 1:-1] = x_sol
            
        P[n+1, 0] = p_left
        P[n+1, -1] = p_right

    return x, P, lam

# ==========================================
# EJECUCIÓN Y VISUALIZACIÓN
# ==========================================
if st.sidebar.button("Calcular y Graficar", type="primary"):
    
    x, P, lam = resolver_flujo(dt_dias, metodo)
    
    # Mostrar datos calculados
    col1, col2, col3 = st.columns(3)
    col1.metric("Difusividad (α)", f"{alpha:.2f} ft²/día")
    col2.metric("Número de Courant (λ)", f"{lam:.3f}")
    col3.metric("Método", metodo)
    
    # Gráfica
    fig, ax = plt.subplots(figsize=(10, 6))
    
    colores = plt.cm.viridis(np.linspace(0, 1, len(tiempos_graficar)))
    
    for idx, t_dias in enumerate(tiempos_graficar):
        paso = int(t_dias / dt_dias)
        if paso < len(P):
            ax.plot(x, P[paso, :], marker='o', color=colores[idx], label=f't = {t_dias} días')
    
    ax.set_title(f"Perfil de Presión - Método {metodo}")
    ax.set_xlabel('Distancia x (ft)')
    ax.set_ylabel('Presión (psi)')
    ax.grid(True, linestyle='--', alpha=0.7)
    ax.legend()
    ax.set_ylim(min(p_left, p_init)-50, max(p_right, p_init)+50)
    
    st.pyplot(fig)
    
    # Mostrar tabla de datos (opcional)
    with st.expander("Ver tabla de datos (Presiones en nodos)"):
        st.write("Filas = Pasos de tiempo, Columnas = Nodos (x=0 a x=L)")
        st.dataframe(P[:int(max(tiempos_graficar)/dt_dias)+1, :])

else:
    st.info("Ajusta los parámetros en la barra lateral y presiona 'Calcular y Graficar'.")