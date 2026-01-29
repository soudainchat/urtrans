from pyspark import SparkConf
from pyspark.sql import SparkSession


def get_spark_session(app_name: str, exec_mem: int):
    conf = SparkConf().setAppName(app_name) \
        .set('spark.executor.memory', f'{exec_mem}g') \
        .set('spark.driver.memory', '10g') \
        .set('spark.driver.maxResultSize', '5g') \
        .set('spark.port.maxRetries', '150') \
        .set('spark.dynamicAllocation.enabled', 'true') \
        .set('spark.dynamicAllocation.maxExecutors', '100') \
        .set('spark.dynamicAllocation.minExecutors', '20') \
        .set('spark.network.timeout', '500') \
        .set("spark.memory.fraction", "0.7") \
        .set('spark.sql.broadcastTimeout', '-1') \
        .set("spark.sql.sources.partitionOverwriteMode", "dynamic") \
        .set("spark.shuffle.service.enabled", "true") \
        .set("spark.sql.legacy.timeParserPolicy", "LEGACY") \
        .set("spark.network.timeout", 10_000_000) \
        .set("spark.executor.heartbeatInterval", 10_000_000) \
        .set('spark.sql.execution.arrow.pyspark.enabled', 'true') \
        .set('spark.shuffle.useOldFetchProtocol', 'true')

    return SparkSession.builder.config(conf=conf).getOrCreate()
