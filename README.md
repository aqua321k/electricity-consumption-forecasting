# Electricity Consumption Forecasting using Machine Learning

## Overview

This project uses Machine Learning to predict the next hour's electricity consumption using historical energy consumption and environmental data.

The project uses the Appliances Energy Prediction dataset from the UCI Machine Learning Repository.

## Problem Statement

Electricity consumption changes depending on time, weather, and recent consumption patterns.

The objective of this project is to build a Machine Learning model that predicts appliance electricity consumption for the next hour.

The model uses:

- Previous electricity consumption
- Previous-day consumption
- Recent consumption trends
- Time of day
- Day of week
- Temperature
- Humidity
- Atmospheric pressure
- Wind speed
- Visibility

## Dataset

### UCI Appliances Energy Prediction Dataset

Dataset source:

https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction

The dataset contains 19,735 observations collected at 10-minute intervals over approximately 4.5 months.

The target variable is:

`Appliances`

which represents appliance energy consumption in Wh.

### Citation

Candanedo, L. M. (2017). Appliances Energy Prediction.

UCI Machine Learning Repository.

https://doi.org/10.24432/C5VC8G

## Machine Learning Approach

The original dataset contains measurements every 10 minutes.

The project converts these measurements into hourly data and creates additional time-series features.

### Feature Engineering

Important features include:

- `lag_1` - previous hour consumption
- `lag_24` - consumption from approximately the same hour on the previous day
- `rolling_3` - average consumption over the previous three hours
- `rolling_24` - average consumption over the previous 24 hours
- `hour` - hour of the day
- `dayofweek` - day of the week
- `month` - month
- `is_weekend` - whether the day is a weekend

Environmental variables such as temperature, humidity, pressure, wind speed and visibility are also used.

## Model

The project uses:

**HistGradientBoostingRegressor**

from Scikit-learn.

This model can capture nonlinear relationships between electricity consumption, time-series information and environmental conditions.

## Train/Test Strategy

Since this is a forecasting problem, the data is not randomly shuffled.

Instead, the data is split chronologically:

```text
Past observations → Training data
Future observations → Testing data
