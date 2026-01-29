from scripts.utils.spark_session import get_spark_session
from scripts.utils.data_collector import DataCollector
from datetime import datetime, timedelta
import pandas as pd
from blocks.dataloader import get_balanced_dataloader
from configs.blocks_config import *
from blocks.model import Model
from blocks.mlm_trainer import MLMTrainer
from configs.config import *
import torch
from blocks.finetune_trainer import MultiLabelTrainer

TARGET_TRAIN_DATE = (datetime.today() - timedelta(days=1)).strftime('%Y%m%d')
TARGET_VAL_DATE = datetime.today().strftime('%Y%m%d')
TARGET_NAME = "dating"
model_config = ModelConfig()
mlm_config = MLMConfig()
ft_config = FTConfig()

spark = get_spark_session(app_name="transformer_train", exec_mem=10)
train_collector = DataCollector(spark=spark, target_name=TARGET_NAME, target_date=TARGET_TRAIN_DATE, val=False)
val_collector = DataCollector(spark=spark, target_name=TARGET_NAME, target_date=TARGET_VAL_DATE, val=False)

train_collector.collect()
val_collector.collect()

#-----------------------------------------------
#После этого переносим выборки из hdfs в локальную fs

cut_mapping = pd.read_excel('utils/mapping/new_mapping.xlsx')
labels = cut_mapping['category_name'].values.tolist()
label_id = labels.index(TARGET_NAME)

train_path = f"artifacts/{TARGET_NAME}/train.parquet"
val_path = f"artifacts/{TARGET_NAME}/val.parquet"

train_loader = get_balanced_dataloader(train_path, TARGET_NAME, batch_size=BATCH_SIZE, shuffle=True)
val_loader = get_balanced_dataloader(val_path, TARGET_NAME, batch_size=BATCH_SIZE, shuffle=False)

#-----------------------------------------------

model = Model(config=model_config).to(f'cuda:{DEVICE}')
model._freeze_binary_heads()
mlm_trainer = MLMTrainer(base_model=model, train_loader=train_loader, val_loader=val_loader, train_config=mlm_config)
mlm_trainer.fit()

#-----------------------------------------------

state = torch.load('checkpoints/pretrain_best_smaller.pt', map_location='cpu')
model.load_state_dict(state, strict=False)

trainer = MultiLabelTrainer(model=model, train_loader=train_loader, val_loader=val_loader,
							label_id=label_id, label_name=TARGET_NAME, train_config=ft_config)
trainer.train_heads_separately()

val_loader = get_balanced_dataloader(val_path, TARGET_NAME, batch_size=1, shuffle=False)
trainer.load_head_checkpoints(label_id=label_id, label_name=TARGET_NAME, suffix='.pt')
pred_df = trainer.predict_dataset_labels(val_loader=val_loader, label_id=label_id)
pred_df.to_csv(f'artifacts/{TARGET_NAME}/{TARGET_NAME}_predictions.csv', index=False)
