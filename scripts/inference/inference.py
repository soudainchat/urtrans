from scripts.utils.spark_session import get_spark_session
from scripts.utils.data_collector import *
from scripts.utils.utils import *
from datetime import datetime
import pandas as pd
from configs.blocks_config import *
from blocks.model import Model
from configs.config import *
import torch
import pyspark.sql.functions as F
import os


spark = get_spark_session(app_name="transformer_scores", exec_mem=4)
spark.sparkContext.addPyFile('dist/urtrans-0.1-py3-none-any.whl')

# udt_clrd = get_last_partition(spark, table_name='prd2_bds_v2.subs_clr_d').strftime('%Y-%m-%d')
# udt_flash = get_last_partition(spark, table_name='prd2_odw_v.flash5_flash_data').strftime('%Y-%m-%d')
# starttime = datetime.now().timestamp()
current_date =datetime.today().date().strftime("%Y%m%d")

# scoring_base = spark.read.table("prd2_odw_v.flash5_flash_data") \
#     .where(F.col("udt") == udt_flash).where(F.col("flash_active") == 1).select("udt", "subs_id") \
#     .join(spark.read.table("prd2_bds_v2.subs_clr_d").where(F.col("udt") == udt_clrd) \
#           .select("subs_id", F.col("msisdn").cast("bigint")), on="subs_id", how="inner")\
#     .select('subs_id', 'msisdn', F.lit(starttime).alias('target_starttime'))

collector = DataCollector(spark=spark, target_date=current_date, middle_path="scoring", val=None, target_name=None)
# df = collector.collect(scoring_base=scoring_base)

df = spark.read.parquet('mfo_research/mfo/transformer_v2/dating/20260114__val')
print('df collected')

directory = 'checkpoints/heads'
targets = {}
for head in os.scandir(directory):
    label_name = head.name.split('_')[1]
    label_id = collector.get_label_id(label_name)
    targets[label_name]=label_id

@F.pandas_udf(ArrayType(FloatType()))
def predict_udf(cont_features, tab_features):
    from URTrans.blocks.model import Model
    from URTrans.configs.blocks_config import ModelConfig
    from URTrans.configs.config import DEVICE
    from URTrans.scripts.utils.utils import load_head_checkpoints
    
    model_config = ModelConfig()
    device =  f'cuda:{DEVICE}'
    model = Model(config=model_config).to(device)
    print(model)

    pretrain_state = torch.load('checkpoints/pretrain_best_smaller.pt', map_location='cpu')
    model.load_state_dict(pretrain_state, strict=False)

    for label_name, label_id in targets.items:
        load_head_checkpoints(model, device, label_name=label_name, label_id=label_id)

    model.eval()

    with torch.no_grad():
        with torch.cuda.amp.autocast(enabled=True, dtype=torch.float32):
            logits_list = model(cont_features.to(device), tab_features.to(device), task="cls")
        output = torch.sigmoid(logits_list[label_id])
    return output

df = df.withColumn('output', predict_udf(df.features, df.tabular_features))
df.show(3)

