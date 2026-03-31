import pandas as pd 
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib import style
from statsmodels.tsa.arima_model import ARIMA

call = pd.read_csv("ETH_day.csv")
call.head(10)


call.describe()

close = call['Close']
date = call['Date']
date = pd.to_datetime(call['Date'])



plt.figure(figsize=(13,6))
plt.plot(date,close)
plt.title("Ethereum Price Over Time")
plt.xlabel("Date")
plt.ylabel("Close")
plt.show()



plt.figure(figsize=(13,6))
plt.plot(close)
plt.title("Ethereum Close Prices")
plt.style.use('ggplot')
plt.show()



sns.boxplot(data=call,x='Close')
plt.title("Outliers in Ethereum Close Price")
plt.style.use('default')
plt.show()




q1 = call['Close'].quantile(0.25)
q3 = call['Close'].quantile(0.75)
q1,q3
iqr = q1-q3
iqr
min = q1-(1.5*iqr)
max = q3+(1.5*iqr)
min , max



# ADF test (Augmented Dickey-Fuller test)
# Check your data is stationary or not it chnages over time or not it your data has chnages over time s it non-statinary and then you convert in to stationary
from statsmodels.tsa.stattools import adfuller
test = adfuller(close)


# ADF test statistic
test[0]

# p-value
# p-value of 0.3069, you conclude that your 'Close' price series is non-stationary.
test[1]


# Since your data is non-stationary, you need to apply differencing to make it stationary. 
# This means creating a new series by subtracting the previous day's closing price from the current day's closing price.(.diff do this)
close_diff = close.diff()


# Showing Error because in result of .diff first value is null so it shows error so using .dropna to remove the null value
close_diff = close_diff.dropna()
close_diff


# Again do the ADF Test
retest = adfuller(close_diff)

# 0 IS ADF Statistic
retest[0]

# P-Value
retest[1]

# Since your p-value (2.695...e-08) is much less than the common significance level of 0.05, you can reject the null hypothesis.

# The null hypothesis of the ADF test is that the time series is non-stationary. By rejecting the null hypothesis, you conclude that the differenced time series is stationary!


# Making ACF and PACF Plot
from statsmodels.graphics.tsaplots import plot_acf,plot_pacf


plt.figure(figsize=(13,6))
plot_acf(close_diff)
plt.title("Autocorrelation Function (ACF) Plot of Differenced Close Price")
plt.xlabel('Lags')
plt.ylabel('Autocorrelation')
plt.show()


plt.figure(figsize=(13,6))
plot_pacf(close_diff)
plt.title('Partial Autocorrelation Function (PACF) of Differenced Close Price')
plt.xlabel('Lags')
plt.ylabel('Partial Autocorrelation')
plt.show()



# Okie Apply Arima Model
from statsmodels.tsa.arima.model import ARIMA
# Use Original data because close_diff data ia used in only making other work and making plot_acf and plot_pacf to know about arima model values
model = ARIMA(close,order=(1,1,1))


model_done = model.fit()


model_done.summary()


# Residuals 
residuals = model_done.resid


# --- Plot 1: Residuals Over Time ---
plt.figure(figsize=(14, 7))
plt.plot(residuals)
plt.axhline(0, color='red', linestyle='--', label='Zero Line') # Add a line at zero for reference
plt.title('Time Plot of ARIMA(1,1,1) Model Residuals')
plt.xlabel('Date') # Assuming your residuals index is date-based
plt.ylabel('Residual Value')
plt.grid(True)
plt.legend()
plt.show()





# --- Plot 2: ACF of Residuals ---
plt.figure(figsize=(12, 6))
plot_acf(residuals, ax=plt.gca(), lags=40) # Plot ACF of residuals
plt.title('ACF of ARIMA(1,1,1) Model Residuals')
plt.xlabel('Lags')
plt.ylabel('Autocorrelation')
plt.show()




# --- Plot 3: PACF of Residuals ---
plt.figure(figsize=(12, 6))
plot_pacf(residuals, ax=plt.gca(), lags=40) # Plot PACF of residuals
plt.title('PACF of ARIMA(1,1,1) Model Residuals')
plt.xlabel('Lags')
plt.ylabel('Partial Autocorrelation')
plt.show()



# price prediction for 30 days
forecast_periods = 30

predict = model_done.get_forecast(steps=forecast_periods)

mean_forecast = predict.predicted_mean

confidence_intervals = predict.conf_int()

plt.figure(figsize=(15, 8))

plt.plot(close.index, close, label='Historical Data')

plt.plot(mean_forecast.index, mean_forecast, color='red', label='30-Day Forecast')

# --- CORRECTED LINE FOR PLOTTING CONFIDENCE INTERVAL ---
# Accessing bounds by index (0 for lower, 1 for upper)
plt.fill_between(confidence_intervals.index, confidence_intervals.iloc[:, 0], confidence_intervals.iloc[:, 1], color='pink', alpha=0.3, label='Confidence Interval (95%)')



plt.title('ARIMA Model Forecast for Ethereum Close Price for 30 Days')
plt.xlabel('Date')
plt.ylabel('Close Price (USD)')
plt.legend()
plt.grid(True)
plt.show()
