# P2P Solar Energy Trading (AI + Simulated Blockchain)

A software prototype that lets a solar household **forecast its surplus power with a machine-learning model** and **sell it to neighbours**, with every trade stored in a **tamper-evident hash-chain ledger**. Everything is shown on a single Streamlit page.

## The idea

Many homes in Pakistan have rooftop solar but produce more power at midday than they use. The surplus is wasted or exported to the grid at a low net-metering rate, while neighbours without solar pay the full tariff.

This project joins two things:

- **AI:** a Random Forest model forecasts solar power from sunlight and temperature.
- **Blockchain idea:** each trade is stored as a block linked to the previous one by a SHA-256 hash, so changing an old trade is detected.

## Screenshots

| Forecast | Ledger after a sale | Tamper detected |
|---|---|---|
| ![Forecast](screenshots/forecast.png) | ![Ledger](screenshots/ledger.png) | ![Tamper](screenshots/tamper.png) |

## How it works

![Architecture](figures/architecture.png)

| Phase | Script | What happens |
|---|---|---|
| 1. Data preparation | `train_model.py` | Merge the generation and weather files on DATE_TIME, average power over the inverters that reported, remove night rows, add the hour feature |
| 2. Model training | `train_model.py` | Time-based split, train Random Forest and Linear Regression, compare them, save the best as `model.pkl` |
| 3. Forecast and surplus | `app.py` | The model predicts power from the user's inputs. Surplus = forecast minus household demand |
| 4. Trading and ledger | `app.py`, `ledger.py` | The seller sets a price, buyers who accept it are matched, and each trade is added to the hash chain |

## Dataset

[Solar Power Generation Data (Kaggle)](https://www.kaggle.com/datasets/anikannal/solar-power-generation-data) by A. Kannal. It has generation and weather sensor files from two solar plants in India, recorded every 15 minutes over 34 days. This project uses **Plant 1**.

The dataset is **not included** in this repository. See "How to run" to download it.

## Results

The data was split by time: the first 80% of rows (15 May to 11 June 2020) for training and the last 20% (11 to 17 June 2020) for testing.

| Model | MAE | RMSE | R² |
|---|---|---|---|
| **Random Forest** | **18.44** | **30.10** | **0.993** |
| Linear Regression | 35.80 | 45.99 | 0.983 |

- After cleaning, 1,737 daytime rows remain (1,389 for training, 348 for testing).
- Random Forest R² is 0.998 on the training set and 0.993 on the test set, so there is no sign of overfitting.
- Sunlight (irradiation) is the dominant feature.
- Adding the day of the month as a feature changed the MAE only from 18.448 to 18.399, so it was left out.

![Actual vs predicted](figures/actual_vs_predicted.png)

## How to run

**1. Clone the repo and install the packages**

```
git clone https://github.com/YOUR-USERNAME/solar-p2p-trading.git
cd solar-p2p-trading
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

(On Linux or macOS, activate with `source .venv/bin/activate`.)

**2. Run the app**

The trained model (`model.pkl`) is included, so the app runs without the dataset:

```
python -m streamlit run app.py
```

**3. (Optional) Retrain the model**

Download the two Plant 1 files from the Kaggle link above, put them in a `data/` folder, then run:

```
python train_model.py
```

This recreates `model.pkl`, `features.pkl` and the files in `figures/`.

## Project structure

```
solar-p2p-trading/
├── app.py              Streamlit page
├── ledger.py           Simulated blockchain (hash chain)
├── train_model.py      Data preparation and model training
├── model.pkl           Trained model
├── features.pkl        Feature order used by the model
├── notebooks/          Exploration and cleaning notebooks
├── figures/            Result charts and the architecture diagram
├── screenshots/        Screenshots of the app
├── requirements.txt
└── README.md
```

## Limitations

- **The blockchain is simulated.** It is a hash chain on one computer. There is no network, no consensus and no smart contract.
- **The buyers are simulated.** The page uses three fixed neighbours, and no real payment happens.
- **The data is from India and covers only 34 days.** Real Pakistani data would be better.
- **The model predicts from current sunlight.** It does not forecast future weather.
- **Plant output is scaled to a household.** The dataset's power is per large inverter, so the app scales it by a constant (`PEAK_KW`).
- **Household demand is a number entered by the user,** not a prediction.
- **Direct sale between neighbours is not clearly allowed** under current NEPRA net-metering rules, so this is a prototype, not a market.

## Future work

Real smart contracts (for example Solidity on a test network), local Pakistani data, a demand forecasting model, and live smart-meter data.

## References

1. W. Tushar, T. K. Saha, C. Yuen, D. Smith and H. V. Poor, "Peer-to-peer trading in electricity networks: An overview," *IEEE Transactions on Smart Grid*, vol. 11, no. 4, pp. 3185-3200, 2020.
2. J. Antonanzas, N. Osorio, R. Escobar, R. Urraca, F. J. Martinez-de-Pison and F. Antonanzas-Torres, "Review of photovoltaic power forecasting," *Solar Energy*, vol. 136, pp. 78-111, 2016.
3. M. Rahman, S. Chowdhury, M. Shorfuzzaman, M. K. Hossain and M. Hammoudeh, "Peer-to-peer power energy trading in blockchain using efficient machine learning model," *Sustainability*, vol. 15, no. 18, art. 13640, 2023, doi: 10.3390/su151813640.
4. A. Kannal, "Solar Power Generation Data," Kaggle dataset, https://www.kaggle.com/datasets/anikannal/solar-power-generation-data.
