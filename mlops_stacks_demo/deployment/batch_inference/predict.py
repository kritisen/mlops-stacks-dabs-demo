import mlflow
from pyspark.sql.functions import lit, to_timestamp, col
from pyspark.sql.window import Window
import pyspark.sql.functions as F


def _lookup_tables_from_model(model_uri):
    """Derive the two Feature Store table names from the model's schema (catalog.schema)."""
    # model_uri looks like models:/<catalog>.<schema>.<model>@alias
    body = model_uri.split(":/", 1)[1].split("@", 1)[0]
    catalog, schema, _model = body.split(".", 2)
    return (
        f"{catalog}.{schema}.trip_pickup_features",
        f"{catalog}.{schema}.trip_dropoff_features",
    )


def predict_batch(
    spark_session, model_uri, input_table_name, output_table_name, model_version, ts
):
    """
    Apply the model at the specified URI for batch inference on the table with name input_table_name,
    writing results to the table with name output_table_name.

    NOTE: The model is logged with the Feature Store (fe.log_model). The Feature Store's
    native `fe.score_batch()` internally calls `mlflow.pyfunc.spark_udf`, which currently
    fails on serverless compute (cannot parse the serverless runtime tag, e.g.
    '18.x-photon-scala2'). To keep batch inference runnable on this serverless-only
    workspace, we resolve the feature lookups ourselves and score with a plain
    `mlflow.pyfunc` model loaded on the driver.
    """
    pickup_tbl, dropoff_tbl = _lookup_tables_from_model(model_uri)

    inputs = spark_session.table(input_table_name)

    # Latest feature row per zip (the feature tables are time-series; for batch scoring we
    # take the most recent computed features per zip rather than a point-in-time join).
    def latest_per_zip(tbl, ts_col):
        df = spark_session.table(tbl)
        w = Window.partitionBy("zip").orderBy(col(ts_col).desc())
        return (
            df.withColumn("_rn", F.row_number().over(w))
            .filter(col("_rn") == 1)
            .drop("_rn", ts_col, "yyyy_mm")
        )

    pickup_feats = latest_per_zip(pickup_tbl, "tpep_pickup_datetime")
    dropoff_feats = latest_per_zip(dropoff_tbl, "tpep_dropoff_datetime")

    joined = (
        inputs.join(pickup_feats, inputs["pickup_zip"] == pickup_feats["zip"], "left")
        .drop(pickup_feats["zip"])
        .join(dropoff_feats, inputs["dropoff_zip"] == dropoff_feats["zip"], "left")
        .drop(dropoff_feats["zip"])
    )

    # Model input schema (7 cols) with exact dtypes expected by the logged signature.
    features = joined.select(
        col("trip_distance").cast("double"),
        col("pickup_zip").cast("int"),
        col("dropoff_zip").cast("int"),
        col("mean_fare_window_1h_pickup_zip").cast("float"),
        col("count_trips_window_1h_pickup_zip").cast("int"),
        col("count_trips_window_30m_dropoff_zip").cast("int"),
        col("dropoff_is_weekend").cast("int"),
    ).na.drop()

    # Load the RAW model on the driver and score. We deliberately bypass both
    # fe.score_batch() and pyfunc.load_model(<fe model>): on serverless, the Feature
    # Store wrapper routes through score_batch(local_uri=...), which serverless rejects.
    # The fe-logged model nests the raw estimator under data/feature_store/raw_model,
    # which loads and predicts as an ordinary pyfunc model.
    import os

    local_path = mlflow.artifacts.download_artifacts(model_uri)
    raw_model_path = os.path.join(local_path, "data", "feature_store", "raw_model")
    model = mlflow.pyfunc.load_model(raw_model_path)
    pdf = features.toPandas()
    pdf["prediction"] = model.predict(pdf)

    output_df = (
        spark_session.createDataFrame(pdf)
        .withColumn("model_id", lit(model_version))
        .withColumn("timestamp", to_timestamp(lit(ts)))
    )
    output_df.display()

    # Model predictions are written to the Delta table provided as input.
    output_df.write.format("delta").mode("overwrite").option(
        "mergeSchema", "true"
    ).saveAsTable(output_table_name)
