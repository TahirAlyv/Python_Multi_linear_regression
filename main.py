import numpy as np
import pandas as pd
from pyexpat import model
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import  LinearRegression
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from  sklearn.preprocessing import StandardScaler,OneHotEncoder
from  sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score
from unicodedata import category


df=pd.read_excel('car_sales_1000.xlsx')
print(df.head())
print(df.info())
print(df.describe())
print(df.sum(numeric_only=True))

#################################

df = pd.read_excel('car_sales_1000.xlsx')
X = df.drop('Price_AZN', axis=1)
y = df['Price_AZN']


num_cols = ["ModelYear", "EngineSize_L", "Mileage_km", "Seats"]
cat_cols = ["Brand", "FuelType", "Transmission"]

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, num_cols),
        ('cat', categorical_transformer, cat_cols)
    ]
)

model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', LinearRegression())
])


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)


model.fit(X_train, y_train)

pred = model.predict(X_test)

mea=mean_squared_error(y_test,pred)
mse=mean_squared_error(y_test,pred)
r2=r2_score(y_test,pred)

print(mea)
print(mse)
print(r2)


encoder = model.named_steps["preprocessor"].named_transformers_["cat"].named_steps["encoder"]
encoded_feature_names = encoder.get_feature_names_out(cat_cols)

feature_names = num_cols + list(encoded_feature_names)

coef = model.named_steps["regressor"].coef_
importance = pd.Series(coef, index=feature_names).sort_values(ascending=False)

print("\nƏn çox təsir edən sütunlar:\n")
print(importance.head(10))





brand = input("Marka (Toyota, BMW, Kia...): ")
year = int(input("Buraxılış ili: "))
engine = float(input("Mühərrik həcmi (L): "))
fuel = input("Yanacaq növü (Petrol, Diesel, Hybrid, Electric): ")
trans = input("Transmissiya (Automatic, Manual): ")
mileage = int(input("Yürüş (km): "))
seats = int(input("Oturacaq sayı: "))

new_df = pd.DataFrame({
    "Brand": [brand],
    "ModelYear": [year],
    "EngineSize_L": [engine],
    "FuelType": [fuel],
    "Transmission": [trans],
    "Mileage_km": [mileage],
    "Seats": [seats]
})

predicted_price = model.predict(new_df)
print(f"📊 Təxmin edilən satış qiyməti: {predicted_price[0]:,.2f} AZN")



import matplotlib.pyplot as plt
import seaborn as sns


df.groupby("Brand")["Price_AZN"].mean().plot(kind="bar")
plt.show()


plt.scatter(df["Mileage_km"], df["Price_AZN"])
plt.xlabel("Mileage_km")
plt.ylabel("Price_AZN")
plt.show()


sns.boxplot(x="FuelType", y="Price_AZN", data=df)
plt.show()