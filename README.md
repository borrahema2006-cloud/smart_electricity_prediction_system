# Smart Electricity Prediction System

A software-only household electricity dashboard built with Streamlit. It includes daily consumption monitoring, short-term forecasts, a basic bill estimate, explainable energy-saving suggestions, and simulated appliance switches.

## Architecture

```text
CSV upload or generated demo history
              |
       electricity.data
       clean and aggregate
              |
 electricity.forecasting ------> Linear Regression / Random Forest
       daily lag features              |
              +------------------------+
                           |
                       app.py
       charts, bill, recommendations, virtual switches
```

### Project layout

```text
app.py                      Streamlit interface and page flow
electricity/data.py         Demo data and CSV normalization
electricity/forecasting.py  Feature building, model fitting, forecast
electricity/recommendations.py
electricity/simulation.py   Virtual appliance wattage model
requirements.txt
```

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Use your data

Upload a CSV with a date/time field and a numeric consumption field. Common headers such as `Date`, `datetime`, `kWh`, `consumption`, `energy`, and `usage` are detected. Hourly readings are summed into daily kWh. At least 21 daily records are required. If readings are in watts or another unit, convert them to kWh before upload.

## Model notes

Both models use the weekday, month, day of year, recent lag values, and rolling averages. Forecasting is recursive, so later forecast days use earlier predictions as lag inputs. The displayed MAE comes from a chronological holdout split. The demo dataset is synthetic and intended to demonstrate the interface; it is not evidence of real household model accuracy.

Bill estimates use a single rate entered in the sidebar and a fixed charge. Virtual appliance switches only simulate software state and estimated load; they do not connect to or control physical devices.
