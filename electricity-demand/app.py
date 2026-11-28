import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

if __name__ == "__main__":
    rng = np.random.default_rng(42)
    t = np.arange(24 * 90)
    hour = t % 24
    temp = 25 + 6 * np.sin(2*np.pi*(hour-6)/24) + rng.normal(0, 2, len(t))
    weekend = (t//24 % 7 >= 5).astype(int)
    demand = 100 + 2*temp + 20*np.sin(2*np.pi*(hour-12)/24) - 10*weekend + rng.normal(0, 5, len(t))
    X = np.column_stack([hour, temp, weekend])
    split = int(len(t)*0.8)
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X[:split], demand[:split])
    pred = model.predict(X[split:])
    print("Test MAE (synthetic kW):", mean_absolute_error(demand[split:], pred))
    print("Mean baseline MAE:", mean_absolute_error(demand[split:], np.full(len(pred), demand[:split].mean())))
