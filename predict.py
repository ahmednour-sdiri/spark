from pyspark.ml import PipelineModel
from pyspark.sql import SparkSession

spark = SparkSession.builder.appName("BRFSSDiabetesPredict").getOrCreate()
spark.sparkContext.setLogLevel("WARN")

model = PipelineModel.load("/opt/app/models/brfss_binary_pipeline")
df = (
    spark.read.option("header", True)
    .option("inferSchema", True)
    .csv("/opt/app/data/diabetes_binary_health_indicators_BRFSS2015.csv")
    .limit(10)
)

preds = model.transform(df)
preds.select("Diabetes_binary", "probability", "prediction").show(truncate=False)

spark.stop()