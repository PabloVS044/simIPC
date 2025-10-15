# app.py
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from io import BytesIO

sns.set(style="whitegrid")

# -------------------------
# Funciones del modelo
# -------------------------
TRANSPORT_MODES = {
    "walk": {"speed_kmh": 5, "cost": 0.0},
    "bike": {"speed_kmh": 15, "cost": 0.3},
    "bus":  {"speed_kmh": 25, "cost": 0.8},
    "car":  {"speed_kmh": 40, "cost": 1.5},
}

DEFAULTS = {
    "extra_food_cost_per_hour": 0.5,
    "material_cost_prob": 0.1,
    "material_cost_amount": 0.5,
    "health_cost_prob": 0.02,
    "health_cost_amount": 2.0,
    "base_delay_sd": 0.05,
    "incident_prob": 0.05,
    "incident_extra_mean": 0.25,
    "incident_extra_sd": 0.15,
}

def travel_time_hours(distance_km, mode):
    base_speed = TRANSPORT_MODES[mode]["speed_kmh"]
    variability = np.random.normal(1.0, 0.08)
    effective_speed = max(1e-3, base_speed * variability)
    return distance_km / effective_speed

def create_population(n_students, radius_km, mode_probs):
    angles = np.random.uniform(0, 2*np.pi, size=n_students)
    distances = np.abs(np.random.normal(loc=radius_km*0.6, scale=radius_km*0.4, size=n_students))
    xs = distances * np.cos(angles)
    ys = distances * np.sin(angles)
    modes = np.random.choice(list(TRANSPORT_MODES.keys()), size=n_students, p=mode_probs)
    start_times = np.random.normal(8.0, 0.5, size=n_students)
    stay_hours = np.random.normal(6.0, 1.0, size=n_students)
    return pd.DataFrame({
        "student_id": np.arange(n_students),
        "x": xs, "y": ys,
        "mode": modes,
        "start_time": start_times,
        "stay_hours": stay_hours.clip(1.0, 12.0)
    })

def simulate_day(pop_df, params):
    results = []
    for _, s in pop_df.iterrows():
        dist = np.sqrt(s["x"]**2 + s["y"]**2)
        t_out = travel_time_hours(dist, s["mode"])
        t_back = travel_time_hours(dist, s["mode"])
        delay_out = max(0.0, np.random.normal(0, params["base_delay_sd"]))
        delay_back = max(0.0, np.random.normal(0, params["base_delay_sd"]))
        if np.random.random() < params["incident_prob"]:
            delay_out += max(0, np.random.normal(params["incident_extra_mean"], params["incident_extra_sd"]))
        if np.random.random() < params["incident_prob"]:
            delay_back += max(0, np.random.normal(params["incident_extra_mean"], params["incident_extra_sd"]))
        total_travel_time_h = t_out + t_back + delay_out + delay_back
        travel_cost = 2 * TRANSPORT_MODES[s["mode"]]["cost"]
        extra_food_cost = params["extra_food_cost_per_hour"] * s["stay_hours"]
        material_cost = params["material_cost_amount"] if np.random.random() < params["material_cost_prob"] else 0.0
        health_cost = params["health_cost_amount"] if np.random.random() < params["health_cost_prob"] else 0.0
        total_extra_cost = travel_cost + extra_food_cost + material_cost + health_cost
        lost_study_hours = total_travel_time_h
        results.append({
            "student_id": int(s["student_id"]),
            "mode": s["mode"],
            "distance_km": dist,
            "travel_time_h": total_travel_time_h,
            "travel_cost": travel_cost,
            "extra_food_cost": extra_food_cost,
            "material_cost": material_cost,
            "health_cost": health_cost,
            "total_extra_cost": total_extra_cost,
            "lost_study_hours": lost_study_hours
        })
    return pd.DataFrame(results)

def run_simulation(n_students=500, n_days=30, radius_km=12.0, mode_probs=None, params=None):
    if mode_probs is None:
        mode_probs = [0.15, 0.2, 0.45, 0.2]  # walk, bike, bus, car
    if params is None:
        params = DEFAULTS.copy()
    pop = create_population(n_students, radius_km, mode_probs)
    all_days = []
    for day in range(n_days):
        day_res = simulate_day(pop, params)
        day_res["day"] = day + 1
        all_days.append(day_res)
    df = pd.concat(all_days, ignore_index=True)
    return df, pop

# -------------------------
# Helpers para UI y descargas
# -------------------------
def fig_to_bytes(fig):
    buf = BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    buf.seek(0)
    return buf

# -------------------------
# Streamlit UI
# -------------------------
st.set_page_config(layout="wide", page_title="Simulación - Transporte Estudiantil")
st.title("Simulación: Transporte y Costos Indirectos para Estudiantes")

with st.sidebar:
    st.header("Parámetros de simulación")
    n_students = st.number_input("Número de estudiantes", min_value=50, max_value=5000, value=500, step=50)
    n_days = st.number_input("Número de días a simular", min_value=1, max_value=365, value=30)
    radius_km = st.slider("Radio máximo desde el campus (km)", 1.0, 50.0, 12.0)
    st.markdown("**Probabilidades por modo (suma 1.0)**")
    p_walk = st.number_input("Prob. caminar", 0.0, 1.0, 0.15, 0.01)
    p_bike = st.number_input("Prob. bicicleta", 0.0, 1.0, 0.20, 0.01)
    p_bus  = st.number_input("Prob. bus", 0.0, 1.0, 0.45, 0.01)
    p_car  = st.number_input("Prob. auto", 0.0, 1.0, 0.20, 0.01)
    # normalize if needed
    total_p = p_walk + p_bike + p_bus + p_car
    if total_p <= 0:
        st.error("Las probabilidades deben sumar > 0")
    mode_probs = [p_walk/total_p, p_bike/total_p, p_bus/total_p, p_car/total_p]

    st.markdown("---")
    st.header("Costos indirectos")
    extra_food = st.number_input("Costo extra comida por hora fuera (moneda/h)", 0.0, 10.0, 0.5, 0.1)
    material_prob = st.number_input("Prob. gasto adicional en materiales", 0.0, 1.0, 0.1, 0.01)
    material_amount = st.number_input("Monto material (promedio)", 0.0, 50.0, 0.5, 0.1)
    health_prob = st.number_input("Prob. gasto salud", 0.0, 1.0, 0.02, 0.01)
    health_amount = st.number_input("Monto salud (promedio)", 0.0, 200.0, 2.0, 0.1)
    st.markdown("---")
    st.header("Retrasos / incidentes")
    base_delay_sd = st.number_input("SD delay base (horas)", 0.0, 1.0, 0.05, 0.01)
    incident_prob = st.number_input("Prob. incidente que añade tiempo", 0.0, 1.0, 0.05, 0.01)
    incident_mean = st.number_input("Horas extra por incidente (mean)", 0.0, 5.0, 0.25, 0.05)
    incident_sd = st.number_input("Horas extra por incidente (sd)", 0.0, 2.0, 0.15, 0.05)

    run_button = st.button("Ejecutar simulación")

if run_button:
    params = {
        "extra_food_cost_per_hour": extra_food,
        "material_cost_prob": material_prob,
        "material_cost_amount": material_amount,
        "health_cost_prob": health_prob,
        "health_cost_amount": health_amount,
        "base_delay_sd": base_delay_sd,
        "incident_prob": incident_prob,
        "incident_extra_mean": incident_mean,
        "incident_extra_sd": incident_sd,
    }

    with st.spinner("Corriendo simulación — esto puede tardar unos segundos..."):
        df, pop = run_simulation(n_students=n_students, n_days=n_days, radius_km=radius_km,
                                mode_probs=mode_probs, params=params)

    st.success("Simulación completada ✅")
    st.markdown("### Resumen agregado (por modo)")
    agg = df.groupby("mode").agg(
        travel_time_h_mean=("travel_time_h", "mean"),
        travel_time_h_median=("travel_time_h", "median"),
        total_extra_cost_mean=("total_extra_cost", "mean"),
        total_extra_cost_median=("total_extra_cost", "median"),
        lost_study_hours_mean=("lost_study_hours", "mean")
    ).reset_index()
    numeric_cols = agg.select_dtypes(include=['float', 'int']).columns
    st.dataframe(agg.style.format({col: "{:.3f}" for col in numeric_cols}))


    # gráficos en columnas
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Distribución: tiempo total de viaje (horas)**")
        fig1, ax1 = plt.subplots(figsize=(6,3))
        sns.kdeplot(df["travel_time_h"], fill=True, ax=ax1)
        ax1.set_xlabel("Horas por día (ida + vuelta)")
        st.pyplot(fig1)

        # permitir descargar figura
        buf1 = fig_to_bytes(fig1)
        st.download_button("Descargar gráfico (PNG)", data=buf1, file_name="travel_time_dist.png", mime="image/png")

    with col2:
        st.markdown("**Costos totales por modo (boxplot)**")
        fig2, ax2 = plt.subplots(figsize=(6,3))
        sns.boxplot(x="mode", y="total_extra_cost", data=df, ax=ax2)
        ax2.set_ylabel("Costo total diario")
        st.pyplot(fig2)
        buf2 = fig_to_bytes(fig2)
        st.download_button("Descargar gráfico (PNG)", data=buf2, file_name="costs_boxplot.png", mime="image/png")

    st.markdown("### Datos de la simulación")
    st.dataframe(df.head(200))

    # Botón para descargar CSV completo
    csv_bytes = df.to_csv(index=False).encode('utf-8')
    st.download_button("Descargar resultados (CSV)", data=csv_bytes, file_name="simulation_results.csv", mime="text/csv")

    # Métricas adicionales y percentiles
    st.markdown("### Estadísticas y percentiles globales")
    stats = df[["travel_time_h", "total_extra_cost", "lost_study_hours"]].describe(percentiles=[0.25,0.5,0.75,0.9]).T
    st.dataframe(stats.style.format("{:.3f}"))

    st.markdown("---")
    st.info("Puedes ajustar parámetros en la barra lateral y volver a ejecutar para comparar escenarios.")
else:
    st.write("Configura los parámetros en la barra lateral y presiona **Ejecutar simulación**.")
