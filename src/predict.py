import joblib
import pandas as pd

model = joblib.load("models/house_price_model.pkl")

house = pd.DataFrame([{
    "MedInc": 4.5,
    "HouseAge": 25,
    "AveRooms": 6.0,
    "AveBedrms": 1.1,
    "Population": 1200,
    "AveOccup": 3.0,
    "Latitude": 34.0,
    "Longitude": -118.0
}])

prediction = model.predict(house)
price = prediction[0] * 100000

print(f"Predicted house value: ${price:,.2f}")