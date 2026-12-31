
import pandas as pd
import numpy as np

FORECAST_HORIZONS = [7, 14, 30]
SEASONAL_PERIOD = 7

def naive_forecast(train_df, forecast_dates):
    last_sales = (
        train_df.sort_values("date")
        .groupby(["store", "item"])["sales"]
        .last()
        .reset_index()
    )
    forecasts = last_sales.merge(
        pd.DataFrame({"date": forecast_dates}),
        how="cross"
    )
    return forecasts.rename(columns={"sales": "naive_forecast"})

def seasonal_naive_forecast(train_df, forecast_dates):
    sorted_train = train_df.sort_values(["store", "item", "date"])
    last_7_days = sorted_train.groupby(["store", "item"]).tail(7).copy()
    forecasts = []

    for date in forecast_dates:
        previous_week = last_7_days[
            last_7_days["date"].dt.dayofweek == date.dayofweek
        ][["store", "item", "sales"]].copy()

        previous_week["date"] = date
        forecasts.append(previous_week)

    result = pd.concat(forecasts, ignore_index=True)
    return result.rename(columns={"sales": "seasonal_forecast"})

def calculate_metrics(actual, predicted):
    mae = np.mean(np.abs(actual - predicted))
    rmse = np.sqrt(np.mean((actual - predicted) ** 2))
    total_actual = np.sum(actual)

    wape = (
        np.sum(np.abs(actual - predicted)) / total_actual * 100
        if total_actual != 0 else np.nan
    )

    return {
        "MAE": round(mae, 3),
        "RMSE": round(rmse, 3),
        "WAPE (%)": round(wape, 2)
    }
