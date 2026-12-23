
import pandas as pd
import numpy as np

# Generate random data
np.random.seed(42)

n = 200

data = {
    "Date": pd.date_range(
        start="2025-01-01",
        periods=n,
        freq="D"
    ),
    "Advertising": np.random.randint(1000, 20000, n),
    "Price": np.random.randint(100, 1000, n),
    "Discount": np.random.randint(0, 40, n),
    "Units_Sold": np.random.randint(50, 500, n)
}

df = pd.DataFrame(data)

# Calculate sales
df["Sales"] = (
    df["Units_Sold"] * df["Price"] *
    (1 - df["Discount"] / 100)
    + df["Advertising"] * 2
    + np.random.normal(0, 5000, n)
).round(2)

# Save dataset
df.to_csv("sample_sales_dataset.csv", index=False)

print("Dataset generated successfully!")
print(df.head(10))
print("Total records:", len(df))
