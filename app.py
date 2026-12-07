import os
import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from ledger import Blockchain

st.set_page_config(page_title="P2P Solar Energy Trading", layout="wide")

PEAK_KW = 1411.0   # highest AC_POWER seen per inverter in the dataset, used to scale to a household

# Simulated neighbours who want to buy power
BUYERS = [
    {"Buyer": "House B", "Needs (kWh)": 1.5, "Max price (PKR/kWh)": 40},
    {"Buyer": "House C", "Needs (kWh)": 2.0, "Max price (PKR/kWh)": 35},
    {"Buyer": "House D", "Needs (kWh)": 1.0, "Max price (PKR/kWh)": 28},
]

# Example weather situations (hand-picked values, for demos)
SCENARIOS = {
    "Custom": None,
    "Clear noon": dict(irr=1.00, amb=34.0, mod=55.0, hr=12.0),
    "Morning": dict(irr=0.30, amb=26.0, mod=30.0, hr=8.0),
    "Cloudy afternoon": dict(irr=0.25, amb=30.0, mod=35.0, hr=15.0),
    "Night": dict(irr=0.00, amb=24.0, mod=23.0, hr=20.0),
}


@st.cache_resource
def load_model():
    return joblib.load("model.pkl"), joblib.load("features.pkl")


def predict_plant_power(model, features, irr, amb, mod, hr):
    if irr == 0:
        return 0.0                                   # no sunlight, no power
    values = {"IRRADIATION": irr, "AMBIENT_TEMPERATURE": amb,
              "MODULE_TEMPERATURE": mod, "hour": hr}
    X = pd.DataFrame([[values[f] for f in features]], columns=features)
    return max(0.0, float(model.predict(X)[0]))


def apply_scenario():
    s = SCENARIOS[st.session_state.scenario]
    if s:
        for key, val in s.items():
            st.session_state[key] = val


def ledger_dataframe(chain):
    rows = []
    for b in chain.chain[1:]:
        rows.append({"Block": b.index, "Time": b.timestamp,
                     "Seller": b.data.get("seller"), "Buyer": b.data.get("buyer"),
                     "kWh": b.data.get("kwh"), "Price (PKR/kWh)": b.data.get("price_per_kwh"),
                     "Total (PKR)": b.data.get("total"),
                     "Previous hash": b.previous_hash, "Hash": b.hash})
    return pd.DataFrame(rows)


model, features = load_model()

for key, val in dict(irr=0.60, amb=28.0, mod=40.0, hr=12.0, house_kw=5.0, demand=1.5).items():
    st.session_state.setdefault(key, val)
if "chain" not in st.session_state:
    st.session_state.chain = Blockchain()
chain = st.session_state.chain

# Sidebar: inputs 
with st.sidebar:
    st.header("Inputs")
    st.selectbox("Quick scenario", list(SCENARIOS), key="scenario", on_change=apply_scenario,
                 help="Fills the weather sliders with example values. You can still change them.")
    st.subheader("Weather")
    st.slider("Sunlight (irradiation, kW/m²)", 0.0, 1.2, step=0.01, key="irr")
    st.slider("Ambient temperature (°C)", 15.0, 45.0, step=0.5, key="amb")
    st.slider("Solar panel temperature (°C)", 15.0, 75.0, step=0.5, key="mod")
    st.slider("Time of day (hour)", 5.0, 20.0, step=0.25, key="hr")
    st.subheader("Household")
    st.number_input("Solar system size (kW)", 1.0, 20.0, step=0.5, key="house_kw")
    st.number_input("Household demand (kW)", 0.0, 20.0, step=0.1, key="demand")

irr, amb, mod, hr = st.session_state.irr, st.session_state.amb, st.session_state.mod, st.session_state.hr
house_kw, demand_kw = st.session_state.house_kw, st.session_state.demand

plant_power = predict_plant_power(model, features, irr, amb, mod, hr)
house_power = plant_power / PEAK_KW * house_kw      # scale plant output to this house
surplus_kwh = max(0.0, house_power - demand_kw) * 1.0   # energy available over one hour

# Header 
st.title("P2P Solar Energy Trading")
st.write("Sell your extra solar power directly to neighbours. **AI** forecasts the output "
         "and a **simulated blockchain** records every trade.")

m1, m2, m3 = st.columns(3)
m1.metric("Predicted solar output", f"{house_power:.2f} kW")
m2.metric("Household demand", f"{demand_kw:.2f} kW")
m3.metric("Surplus to sell (1 hour)", f"{surplus_kwh:.2f} kWh")

tab1, tab2, tab3, tab4 = st.tabs(["Forecast", "Sell power", "Ledger", "Model results"])

# Tab 1: forecast 
with tab1:
    st.subheader("How the model sees sunlight")
    st.write("The curve shows the predicted output of your system for different sunlight levels, "
             "using your current temperature and time inputs. The red dot is your current input.")
    xs = [i / 50 for i in range(0, 61)]
    ys = [predict_plant_power(model, features, x, amb, mod, hr) / PEAK_KW * house_kw for x in xs]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.plot(xs, ys, label="Predicted output")
    ax.axhline(demand_kw, color="gray", linestyle="--", label="Your demand")
    ax.scatter([irr], [house_power], color="red", zorder=3, label="Current input")
    ax.set_xlabel("Sunlight (kW/m²)")
    ax.set_ylabel("Output (kW)")
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)
    if surplus_kwh == 0:
        st.info("No surplus right now: the household uses all the power it produces.")

# Tab 2: sell 
with tab2:
    st.subheader("Sell your surplus")
    c1, c2 = st.columns(2)
    seller = c1.text_input("Seller name", "House A")
    price = c2.number_input("Your price (PKR per kWh)", 5, 100, 30, 1)

    st.write("Neighbours who want to buy (simulated):")
    buyers_df = pd.DataFrame(BUYERS)
    buyers_df["Accepts your price?"] = ["Yes" if b["Max price (PKR/kWh)"] >= price else "No" for b in BUYERS]
    st.dataframe(buyers_df, hide_index=True)

    if st.button("Sell surplus power", type="primary"):
        if surplus_kwh <= 0:
            st.warning("You have no surplus to sell.")
        else:
            remaining, sold = surplus_kwh, 0
            eligible = sorted([b for b in BUYERS if b["Max price (PKR/kWh)"] >= price],
                              key=lambda b: b["Max price (PKR/kWh)"], reverse=True)
            for b in eligible:
                if remaining <= 0:
                    break
                kwh = round(min(b["Needs (kWh)"], remaining), 3)
                chain.add_block({"seller": seller, "buyer": b["Buyer"], "kwh": kwh,
                                 "price_per_kwh": price, "total": round(kwh * price, 2)})
                remaining -= kwh
                sold += 1
            if sold == 0:
                st.warning("No buyer accepts this price. Try a lower price.")
            else:
                st.success(f"{sold} trade(s) recorded on the ledger. See the Ledger tab.")

# Tab 3: ledger 
with tab3:
    st.subheader("Blockchain ledger (simulated)")
    trades = ledger_dataframe(chain)
    t1, t2, t3 = st.columns(3)
    t1.metric("Trades recorded", len(trades))
    t2.metric("Energy sold (kWh)", f"{trades['kWh'].sum():.2f}" if len(trades) else "0.00")
    t3.metric("Earnings (PKR)", f"{trades['Total (PKR)'].sum():.2f}" if len(trades) else "0.00")

    ok, message = chain.is_valid()
    if ok:
        st.success(message)
    else:
        st.error(message)

    st.dataframe(pd.DataFrame(chain.to_table()), hide_index=True)

    if len(trades):
        with st.expander("Show full trade details and hashes"):
            st.dataframe(trades, hide_index=True)
        st.download_button("Download ledger (CSV)", trades.to_csv(index=False),
                           file_name="ledger.csv", mime="text/csv")

    b1, b2 = st.columns(2)
    with b1:
        if st.button("Tamper with block 1 (demo)") and len(chain.chain) > 1:
            chain.chain[1].data["kwh"] = 999
            st.rerun()
    with b2:
        if st.button("Reset ledger"):
            st.session_state.chain = Blockchain()
            st.rerun()

#  Tab 4: model results 
with tab4:
    st.subheader("How well does the model work?")
    if os.path.exists("figures/results.csv"):
        st.dataframe(pd.read_csv("figures/results.csv"), hide_index=True)
        st.caption("MAE and RMSE are in the same units as AC power (lower is better). R² closer to 1 is better.")
    if os.path.exists("figures/actual_vs_predicted.png"):
        st.image("figures/actual_vs_predicted.png", caption="Actual vs predicted AC power on the test set")
