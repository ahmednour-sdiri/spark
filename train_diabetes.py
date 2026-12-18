from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator

spark = SparkSession.builder.appName("BRFSSDiabetesRiskPrediction").getOrCreate()
spark.sparkContext.setLogLevel("WARN")

DATA_PATH = "/opt/app/data/diabetes_binary_health_indicators_BRFSS2015.csv"
df = spark.read.option("header", True).option("inferSchema", True).csv(DATA_PATH)

print(f"Total rows: {df.count()}")
df.groupBy("Diabetes_binary").count().show()

feature_cols = [
    "HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke",
    "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
    "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "GenHlth",
    "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age", "Education", "Income"
]
target_col = "Diabetes_binary"

df_clean = df.dropna().withColumn(target_col, F.col(target_col).cast("double"))
train_df, test_df = df_clean.randomSplit([0.8, 0.2], seed=42)

assembler = VectorAssembler(
    inputCols=feature_cols,
    outputCol="raw_features",
    handleInvalid="skip"
)
scaler = StandardScaler(
    inputCol="raw_features",
    outputCol="features",
    withStd=True,
    withMean=True
)

models = {
    "LogisticRegression": LogisticRegression(
        featuresCol="features", labelCol=target_col, maxIter=50
    ),
    "RandomForest": RandomForestClassifier(
        featuresCol="features", labelCol=target_col, numTrees=100, maxDepth=8, seed=42
    ),
}

roc_eval = BinaryClassificationEvaluator(
    labelCol=target_col, rawPredictionCol="rawPrediction", metricName="areaUnderROC"
)
f1_eval = MulticlassClassificationEvaluator(
    labelCol=target_col, predictionCol="prediction", metricName="f1"
)
acc_eval = MulticlassClassificationEvaluator(
    labelCol=target_col, predictionCol="prediction", metricName="accuracy"
)

best_model = None
best_auc = -1.0

for name, clf in models.items():
    pipeline = Pipeline(stages=[assembler, scaler, clf])
    model = pipeline.fit(train_df)
    preds = model.transform(test_df)

    auc = roc_eval.evaluate(preds)
    f1 = f1_eval.evaluate(preds)
    acc = acc_eval.evaluate(preds)

    tp = preds.filter((F.col(target_col) == 1.0) & (F.col("prediction") == 1.0)).count()
    fn = preds.filter((F.col(target_col) == 1.0) & (F.col("prediction") == 0.0)).count()
    recall_1 = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    print(
        f"[{name}] AUC={auc:.4f} | F1={f1:.4f} | "
        f"Accuracy={acc:.4f} | Recall(Class 1)={recall_1:.4f}"
    )

    if auc > best_auc:
        best_auc = auc
        best_model = model

best_model.write().overwrite().save("/opt/app/models/brfss_diabetes_pipeline")
print("Best model saved successfully.")
spark.stop()