# Big-Data-Project
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, mean, stddev, when
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.regression import LinearRegression

# Spark session
spark = SparkSession.builder \
    .appName("WeatherSparkProject") \
    .getOrCreate()

# Load CSV
df = spark.read.csv("weather.csv", header=True, inferSchema=True)

# Drop duplicates
df = df.dropDuplicates()

# Remove rows with many nulls
threshold = len(df.columns) - 2
df = df.na.drop(thresh=threshold)

# Fill numeric nulls with mean
num_cols = [c for c, t in df.dtypes if t in ["double", "int"]]
for c in num_cols:
    m = df.select(mean(col(c))).first()[0]
    df = df.na.fill({c: m})

# Remove outliers (Z-score)
stats = df.select(
    *[mean(c).alias(f"{c}_mean") for c in num_cols],
    *[stddev(c).alias(f"{c}_std") for c in num_cols]
).first()

for c in num_cols:
    m = stats[f"{c}_mean"]
    s = stats[f"{c}_std"]
    if s is not None and s != 0:
        df = df.withColumn(
            c,
            when(((col(c) - m) / s).abs() < 3, col(c)).otherwise(m)
        )

# Encode categorical as index (simple)
cat_cols = [c for c, t in df.dtypes if t == "string"]
for c in cat_cols:
    df = df.withColumn(c, col(c).cast("string"))

# Target and features
target_col = "Temperature"
feature_cols = [c for c in df.columns if c != target_col]

assembler = VectorAssembler(inputCols=feature_cols, outputCol="features_raw")
df = assembler.transform(df)

scaler = StandardScaler(inputCol="features_raw", outputCol="features", withMean=True, withStd=True)
scaler_model = scaler.fit(df)
df = scaler_model.transform(df)

# Train-test split
train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)

# Model
lr = LinearRegression(featuresCol="features", labelCol=target_col)
model = lr.fit(train_df)

# Evaluate
predictions = model.transform(test_df)
predictions.select("Temperature", "prediction").show(10)

print("RMSE:", model.summary.rootMeanSquaredError)
print("R2:", model.summary.r2)

spark.stop()
