import pyspark.sql.functions as f
import pandas as pd
from pyspark.ml.feature import QuantileDiscretizer
from pyspark.sql import Window
from pyspark.sql.types import *
from t2_pipeline.feature_store import FeatureStoreClient
from pyspark.sql import DataFrame as SparkDataFrame
from datetime import datetime


def get_last_partition(spark, table_name):
    df = pd.DataFrame(spark.sql(f"SHOW PARTITIONS {table_name}").collect())
    df[0] = df[0].apply(lambda x: datetime.strptime(x, "udt=%Y-%m-%d"))
    return df.sort_values(0).tail(1)[0].iloc[0]


class DataCollector:
    def __init__(self, spark, target_name: any, val: any, target_date: str, middle_path: str):
        self.spark = spark
        self.target_name = target_name
        self.root_path = 'transformer_prod/'
        self.val = val
        self.target_date = target_date
        self.middle_path = middle_path

    def get_hosts(self, all_hosts_directory: str, adv_hosts_directory: str, mapping: pd.DataFrame, target_id: int):
        adv_hosts = self.spark.read.parquet(
            'hdfs://T2-HDFS-HA-PROD/warehouse/products/advertising.db/dmp_interests_numbers_hosts') \
            .filter(f.col('trigger_type') == 'host') \
            .filter(f.col('interest_id') == target_id) \
            .select(f.col('trigger_name').alias('host'), f.lit(self.target_name).alias('category_name')) \
            .join(f.broadcast(mapping), 'category_name', 'left')
        all_hosts = self.spark.table('leadgen.host_scoring').filter(f.col('score') > 0.9) \
            .select('host', 'category_name').join(f.broadcast(mapping), 'category_name', 'left') \
            .fillna(2).distinct()
        all_hosts.write.mode('overwrite').parquet(f'{all_hosts_directory}_{self.target_date}')
        all_hosts = self.spark.read.parquet(f'{all_hosts_directory}_{self.target_date}')

        adv_hosts.write.mode('overwrite').parquet(f'{adv_hosts_directory}_{self.target_date}')
        adv_hosts = self.spark.read.parquet(f'{adv_hosts_directory}_{self.target_date}')
        return adv_hosts, all_hosts

    def get_ones(self, adv_hosts: SparkDataFrame):
        tms = self.spark.read.parquet('/warehouse/integration/service_layer/dds.db/tms_raw') \
                        .filter(f.col('udt') == self.target_date) \
                        .join(f.broadcast(adv_hosts), 'host', 'inner') \
                        .select('msisdn', 'udt', 'starttime', 'category_name')\
                        .dropDuplicates() \
                        .repartition(3000, ['msisdn', 'udt', 'starttime']) \
                        .groupby('msisdn', 'udt', 'starttime') \
                        .pivot('category_name', [self.target_name]).agg(f.lit(1)) \
                        .withColumnRenamed('starttime', 'target_starttime')\
                        .drop('udt').repartition(300)
        if self.val:
            tms.write.mode('overwrite').parquet(f'{self.root_path}{self.target_name}/labels_val')
            tms = self.spark.read.parquet(f'{self.root_path}{self.target_name}/labels_val')
        else:
            tms.write.mode('overwrite').parquet(f'{self.root_path}{self.target_name}/labels_train')
            tms = self.spark.read.parquet(f'{self.root_path}{self.target_name}/labels_train')
        return tms

    def get_zeros(self, ones: SparkDataFrame):
        ones_count = ones.count()
        tms = self.spark.read.parquet('/warehouse/integration/service_layer/dds.db/tms_raw') \
            .filter(f.col('udt') == self.target_date) \
            .join(f.broadcast(ones.select('msisdn')), 'msisdn', 'leftanti') \
            .select('msisdn', 'udt', 'starttime', f.lit(0).alias(self.target_name)) \
            .withColumnRenamed('starttime', 'target_starttime').drop('udt') \
            .dropDuplicates(subset=['msisdn']).limit(ones_count).repartition(300)

        if self.val:
            tms.write.mode('append').parquet(f'{self.root_path}{self.target_name}/labels_val')
            tms = self.spark.read.parquet(f'{self.root_path}{self.target_name}/labels_val')
        else:
            tms.write.mode('append').parquet(f'{self.root_path}{self.target_name}/labels_train')
            tms = self.spark.read.parquet(f'{self.root_path}{self.target_name}/labels_train')
        return tms

    @staticmethod
    def get_discretizer(path, sample=None, fitted=True):
        if not fitted:
            discretizer = QuantileDiscretizer(numBuckets=20, inputCols=['uploadbytes', 'downloadbytes'],
                                              outputCols=['uploadbuckets', 'downloadbuckets'])
            discretizer.fit(sample).save(path)
        return QuantileDiscretizer().load(path)

    def get_history(self, targets: SparkDataFrame, loc: str, all_hosts: SparkDataFrame):
        w = Window.partitionBy('msisdn').orderBy(f.desc('starttime'))
        history = self.spark.read.parquet('/warehouse/integration/service_layer/dds.db/tms_raw') \
                            .filter(f.col('location') == loc) \
                            .join(f.broadcast(all_hosts), 'host', 'inner') \
                            .join(f.broadcast(targets), 'msisdn', 'inner') \
                            .filter(f.col('endtime') < f.col('target_starttime'))

        history.write.mode('overwrite').parquet(f'{self.root_path}tmp/history_tmp_p1')
        history = self.spark.read.parquet(f'{self.root_path}tmp/history_tmp_p1') \
                            .repartition(2000, 'msisdn') \
                            .withColumn('row', f.row_number().over(w)) \
                            .filter(f.col('row') <= 200) \
                            .withColumn('category_id', f.when(f.col('category_name') == 'other', 2) \
                                                        .otherwise(f.col('category_id'))) \
                            .select('udt', 'msisdn', 'host','category_name',
                                    f.col('category_id').alias('cat_token'), 'downloadbytes', 'uploadbytes') \
                            .repartition(100)

        history.write.mode('overwrite').parquet(f'{self.root_path}tmp/history_tmp_p2')
        history = self.spark.read.parquet(f'{self.root_path}tmp/history_tmp_p2')

        discretizer = self.get_discretizer(sample=history, fitted=True, path=f'{self.root_path}/discretizer')
        history = discretizer.transform(history)

        get_labels = f.udf(lambda x: x + 2, IntegerType())
        history = history.withColumn('uploadbuckets', get_labels('uploadbuckets')) \
            .withColumn('downloadbuckets', get_labels('downloadbuckets')) \
            .repartition(5000, ['msisdn', 'udt']) \
            .groupby('msisdn', 'udt') \
            .agg(f.collect_list('category_name').alias('category_names'),
                 f.collect_list('cat_token').alias('cat_token'),
                 f.collect_list('host').alias('host'),
                 f.collect_list('uploadbuckets').alias('uploadbytes'),
                 f.collect_list('downloadbuckets').alias('downloadbytes')) \
            .drop('category_name').repartition(300)

        if self.target_name:
            if self.val:
                history.write.mode('append').parquet(f'{self.root_path}{self.middle_path}/history_val')
                history = self.spark.read.parquet(f'{self.root_path}{self.middle_path}/history_val')
            else:
                history.write.mode('append').parquet(f'{self.root_path}{self.middle_path}/history_train')
                history = self.spark.read.parquet(f'{self.root_path}{self.middle_path}/history_train')
        else:
            history.write.mode('append').parquet(f'{self.root_path}{self.middle_path}/history')
            history = self.spark.read.parquet(f'{self.root_path}{self.middle_path}/history')
        return history

    def datahub_features(self, data):
        matching_table = self.spark.table("prd_dm.imsi_subs_msisdn")
        sample = data.withColumn('udt', f.to_date('udt', 'yyyyMMdd'))
        subs_data = sample.join(matching_table, "msisdn") \
            .filter(f.unix_timestamp('udt').between(f.col('stime'), f.col('etime'))) \
            .select(*sample.columns, 'subs_id').withColumn('udt', f.col('udt').cast(StringType()))

        subs_data.write.mode('overwrite').parquet(f'{self.root_path}tmp/subs')
        subs_data = self.spark.read.parquet(f'{self.root_path}tmp/subs')

        fs = FeatureStoreClient()
        fs.set_date_shift(views={'dmx_subs_features_v1': 2, 'dmx_web_embeddings_wide': 1})
        feature_set = fs.get_features(views=['dmx_subs_features_v1', 'dmx_web_embeddings_wide'])
        feature_table = fs.load_features(self.spark, entity_df=subs_data, features=feature_set).to_df()

        if self.target_name:
            if self.val:
                feature_table.write.mode('overwrite').parquet(
                    f'{self.root_path}{self.middle_path}/features_val')
                feature_table = self.spark.read.parquet(
                    f'{self.root_path}{self.middle_path}/features_val')
            else:
                feature_table.write.mode('overwrite').parquet(
                    f'{self.root_path}{self.middle_path}/features_train')
                feature_table = self.spark.read.parquet(
                    f'{self.root_path}{self.middle_path}/features_train')
        else:
            feature_table.write.mode('overwrite').parquet(
                f'{self.root_path}{self.middle_path}/features')
            feature_table = self.spark.read.parquet(
                f'{self.root_path}{self.middle_path}/features')
        return feature_table

    def preprocess(self, data):
        @f.udf(ArrayType(IntegerType()))
        def pad_array_int(arr, length=200):
            return arr + [0] * (length - len(arr)) if len(arr) < length else arr[:length]

        @f.udf(ArrayType(StringType()))
        def pad_array_str(arr, length=200):
            return arr + ['0'] * (length - len(arr)) if len(arr) < length else arr[:length]

        @f.udf(ArrayType(ArrayType(IntegerType())))
        def get_matrices(x):
            return [x[0], x[1], x[2]]

        int_vectors = ['cat_token', 'uploadbytes', 'downloadbytes']
        for c in int_vectors:
            data = data.withColumn(c, pad_array_int(f.col(c)))

        data = data.fillna(2)
        data = data.withColumn("features", get_matrices(f.array('cat_token', 'uploadbytes', 'downloadbytes')))
        tabular_columns = [e for i, e in enumerate(data.columns) if
                           (e not in ['msisdn', 'subs_id', 'features', 'udt', 'category_names', 'host',
                                      self.target_name, 'last_action_time', 'cat_token', 'uploadbytes',
                                      'downloadbytes']) and (data.dtypes[i][1] != 'string')]
        data = data.select('msisdn', 'subs_id', 'features', 'udt', self.target_name, *tabular_columns)
        discretizer = self.get_discretizer(sample=data, fitted=True, path='artifacts/discretizer')
        data = discretizer.transform(data) \
            .withColumn('tabular_features', f.array(*[f'{c}_binned' for c in tabular_columns])) \
            .drop(*tabular_columns + [f'{c}_binned' for c in tabular_columns]) \
            .withColumn('tabular_features', f.expr('TRANSFORM(tabular_features, el -> el + 3)'))

        if self.target_name:
            if self.val:
                data.repartition(1).write.mode('overwrite').parquet(
                    f'{self.root_path}{self.middle_path}/val')
                data = self.spark.read.parquet(f'{self.root_path}{self.middle_path}/val')
            else:
                data.repartition(1).write.mode('overwrite').parquet(
                    f'{self.root_path}{self.middle_path}/train')
                data = self.spark.read.parquet(f'{self.root_path}{self.middle_path}/train')
        else:
            data.repartition(1).write.mode('overwrite').parquet(
                f'{self.root_path}{self.middle_path}/ready')
            data = self.spark.read.parquet(f'{self.root_path}{self.middle_path}/ready')
        return data

    @staticmethod
    def get_label_id(target_name):
        cut_mapping = pd.read_excel('scripts/utils/mapping/new_mapping.xlsx')
        label_id = cut_mapping[cut_mapping['category_name'] == target_name]['interest_id'].values[0]
        return label_id

    def collect(self, scoring_base=None):

        full_mapping = self.spark.createDataFrame(pd.read_csv('mapping/cat_id_mapping.csv'))
        locations = ['nsk', 'ros', 'nin', 'spb', 'mos', 'huawei_spb', 'huawei_nsk', 'huawei_ekt', 'roam', 'huawei_mos',
                     'protei', 'ekt']

        if self.target_name:
            print(f'[TARGET] {self.target_name} \n---------------')
            target_id = self.get_label_id(self.target_name)
            adv_hosts, all_hosts = self.get_hosts(f'{self.root_path}all_hosts',
                                                  f'{self.root_path}{self.target_name}/adv_hosts',
                                                  target_id, full_mapping)
            print('hosts collected.....')
            targets = self.get_ones(adv_hosts)
            print('ones collected.....')

            targets = self.get_zeros(targets)
            print('targets in sample: ')
            targets.groupby(self.target_name).count().show()
            targets = self.spark.read.parquet(f'{self.root_path}{self.target_name}/labels_train')

        else:
            all_hosts = self.spark.read.parquet(f'{self.root_path}all_hosts')
            targets = scoring_base

        for loc in locations:
            print('history location: ', loc)
            df = self.get_history(targets, loc, all_hosts)
            print('history collected.....')
        df = self.datahub_features(df)
        df = df.drop_duplicates()
        print('features collected.....')
        df = self.preprocess(df)
        print(f'[END] {self.target_name} \n---------------')

        return df
