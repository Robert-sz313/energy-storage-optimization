import pandas as pd
from pulp import LpMaximize, LpProblem, LpVariable, lpSum, LpBinary
import plotly.graph_objects as go


# ==========================
# 1️⃣ Wczytanie danych
# ==========================
def load_prices(file_path):
    df_data = pd.read_csv(file_path, parse_dates=['timestamp'])
    prices_sc = df_data['price_pln_mwh'].values
    return df_data, prices_sc, len(prices_sc)


# ==========================
# 2️⃣ Tworzenie i rozwiązanie problemu MILP
# ==========================
def optimize_energy_storage(prices_val, end_with_max_SoC, delta_t=0.25,
                            SoC_max=1.5, P_charge_max=0.5, P_discharge_max=0.5,
                            eta_charge=0.9, eta_discharge=1.0, SoC_start=1.5):
    n_steps_num = len(prices_val)
    SoC_min = 0.2 * SoC_max

    # Problem MILP
    prob = LpProblem("Energy_Storage_Optimization", LpMaximize)

    # --------------------------
    # Zmienne decyzyjne
    # --------------------------
    u = [LpVariable(f"u_{t}", cat=LpBinary) for t in range(n_steps_num)]
    P_charge = [LpVariable(f"P_charge_{t}", lowBound=0, upBound=P_charge_max) for t in range(n_steps_num)]
    P_discharge = [LpVariable(f"P_discharge_{t}", lowBound=0, upBound=P_discharge_max) for t in range(n_steps_num)]

    # Zmienne pomocnicze (linearization)
    P_charge_eff = [LpVariable(f"P_charge_eff_{t}", lowBound=0, upBound=P_charge_max) for t in range(n_steps_num)]
    P_discharge_eff = [LpVariable(f"P_discharge_eff_{t}", lowBound=0, upBound=P_discharge_max) for t in range(n_steps_num)]

    # SoC
    SoC = [LpVariable(f"SoC_{t}", lowBound=SoC_min, upBound=SoC_max) for t in range(n_steps_num + 1)]
    prob += SoC[0] == SoC_start

    # --------------------------
    # Ograniczenia
    # --------------------------
    for t in range(n_steps_num):
        # linearization
        prob += P_charge_eff[t] <= P_charge[t]
        prob += P_charge_eff[t] <= u[t] * P_charge_max
        prob += P_charge_eff[t] >= P_charge[t] - (1 - u[t]) * P_charge_max

        prob += P_discharge_eff[t] <= P_discharge[t]
        prob += P_discharge_eff[t] <= (1 - u[t]) * P_discharge_max
        prob += P_discharge_eff[t] >= P_discharge[t] - u[t] * P_discharge_max

        # SoC
        prob += SoC[t + 1] == SoC[t] + P_charge_eff[t] * delta_t * eta_charge - P_discharge_eff[
            t] * delta_t / eta_discharge

        # minimalny SoC
        prob += SoC[t + 1] >= SoC_min
    if end_with_max_SoC:
        prob += SoC[-1] == SoC_max
    # --------------------------
    # Funkcja celu
    # --------------------------
    profit = lpSum(
        - P_charge_eff[t] * delta_t * prices_val[t] + P_discharge_eff[t] * delta_t * prices_val[t]
        for t in range(n_steps_num)
    )
    prob += profit

    # --------------------------
    # Rozwiązanie
    # --------------------------
    prob.solve()
    status = prob.status

    # Wyciągnięcie wyników
    results_sc = {
        "SoC": [v.varValue for v in SoC],
        "P_charge": [v.varValue for v in P_charge_eff],
        "P_discharge": [v.varValue for v in P_discharge_eff],
        "u": [v.varValue for v in u],
        "profit": sum([-P_charge_eff[t].varValue * delta_t * prices_val[t] +
                       P_discharge_eff[t].varValue * delta_t * prices_val[t] for t in range(n_steps_num)]),
        "status": status
    }
    return results_sc


# ==========================
# 3️⃣ Funkcja do wykresów
# ==========================


def plot_results(df_data, results_sc):
    df_data['timestamp'] = pd.to_datetime(df_data['timestamp'])
    df_data['timestamp'] = df_data['timestamp'].dt.tz_localize(None)

    time = df_data['timestamp'].values  # używamy timestampów jako osi X
    prices_sc = df_data['price_pln_mwh'].values

    # ==========================
    # Wykres ceny i harmonogramu
    # ==========================
    fig1 = go.Figure()
    fig1.add_trace(go.Scatter(x=time, y=prices_sc, mode='lines', name='Cena [PLN/MWh]', line=dict(color='orange'), yaxis='y1'))

    fig1.add_trace(go.Scatter(
        x=time,
        y=results_sc["P_charge"],
        mode='lines',
        name='P_charge',
        line=dict(color='green'),
        yaxis='y2',
        line_shape='hv',
        opacity=0.4
    ))

    fig1.add_trace(go.Scatter(
        x=time,
        y=results_sc["P_discharge"],
        mode='lines',
        name='P_discharge',
        line=dict(color='red'),
        yaxis='y2',
        line_shape='hv',
        opacity=0.4
    ))

    fig1.update_layout(
        title="Cena energii i harmonogram magazynu",
        xaxis=dict(title="Czas"),
        yaxis=dict(
            title="Cena [PLN/MWh]",
            side='left'
        ),
        yaxis2=dict(
            title="Moc [MW]",
            overlaying='y',
            side='right'
        ),
        legend=dict(
            x=1,
            y=1.1,
            xanchor='right',
            yanchor='top'
        ),
        template="plotly_white"
    )
    fig1.show()

    # ==========================
    # Wykres SoC
    # ==========================
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(
        x=time,
        y=results_sc["SoC"],
        mode='lines',
        name='SoC',
        line=dict(color='blue')
    ))

    fig2.update_layout(
        title="Stan magazynu energii (SoC)",
        xaxis_title="Czas",
        yaxis_title="SoC [MWh]",
        yaxis=dict(range=[0, 1.6]),
        template="plotly_white"
    )

    fig2.show()


# ==========================
# 4️⃣ Main
# ==========================
if __name__ == "__main__":
    df, prices, n_steps = load_prices('../data/sample_prices.csv')
    results = optimize_energy_storage(prices, end_with_max_SoC=False)
    print(f"Status solvera: {results['status']}, Zysk: {results['profit']:.2f} PLN")
    plot_results(df, results)
