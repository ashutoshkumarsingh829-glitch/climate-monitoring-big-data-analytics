from __future__ import annotations

import os
import sys
import time

from pyspark.sql import SparkSession


def create_spark_session(
    app_name: str = "ClimateMonitoring",
    hdfs_namenode_rpc_url: str | None = None,
    hdfs_user: str | None = None,
) -> SparkSession:
    java_home = os.getenv("JAVA_HOME")
    if java_home:
        os.environ["JAVA_HOME"] = java_home
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
    if hdfs_user:
        os.environ["HADOOP_USER_NAME"] = hdfs_user

    builder = (
        SparkSession.builder.appName(app_name)
        .master(os.getenv("SPARK_MASTER", "local[*]"))
        .config("spark.ui.enabled", "false")
        .config("spark.sql.session.timeZone", "UTC")
    )
    if hdfs_namenode_rpc_url:
        builder = (
            builder.config("spark.hadoop.fs.defaultFS", hdfs_namenode_rpc_url)
            .config("spark.hadoop.dfs.client.use.datanode.hostname", "true")
        )
    return builder.getOrCreate()


def stop_spark_session(spark: SparkSession) -> None:
    spark.stop()


def timed_action(action):
    started = time.perf_counter()
    result = action()
    elapsed_seconds = time.perf_counter() - started
    return result, elapsed_seconds
