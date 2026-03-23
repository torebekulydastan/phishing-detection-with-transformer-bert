import os 
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    EarlyStoppingCallback
    
)
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
import pandas as pd
import torch
import numpy as np 
import logging 
from typing import List ,Tuple
from sklearn.metrics import accuracy_score,precision_recall_fscore_support
logging.basicConfig(level = logging.INFO)

logger =logging.getLogger(__name__)

class PushingTextDataset(Dataset):
    def __init__(
        self,
        texts:List[str],
        labels:List[int],
        tokenizer,
        max_length: int = 256  

    ):
        """text: textual data of the pushing
           labels: the labels of whether is pushing or not
           tokenizer: is  the bert 
           max_length: max len of the tokens 


        """
        self.texts = texts
        self.labels = labels 
        self.tokenizer = tokenizer 
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self,idx):
        text = str(self.texts[idx]) 
        label = self.labels[idx]

        encoding = self.tokenizer(
            text,
            truncation = True,
            max_length = self.max_length,
            return_tensors = None
        )
        return {'input_ids': encoding['input_ids'],
        'attention_mask': encoding['attention_mask'],
        'labels':torch.tensor(label,dtype= torch.long)}


def compute_metrics(eval_pred):
    """comptes the metrics for the ecaluation of the model"""
    predictions,labels = eval_pred
    predictions = np.argmax(predictions,axis = 1)
    precision,recall,f1, _= precision_recall_fscore_support(
        labels,predictions,average = 'weighted',zero_division = 0
    )
    accuracy = accuracy_score(labels,predictions)
    
    return{
        'accuracy':accuracy,
        'f1':f1,
        'precision':precision,
        'recall':recall
    }

def load_and_prepare_data(
    csv_path: str,
    text_column:str = 'text_combined',
    label_column:str = 'label',
    test_size:float = 0.1,
    val_size:float = 0.1,
    random_state :int = 42):
    '''loads the data 
    returns the:
    train_text, val_text, test_texts,
    train_labels,val_labels,test_labels 
    '''
    logger.info(f'loading the csv from{csv_path}')
    df = pd.read_csv(csv_path)

    logger.info(f'the size of dataset {len(df)} rows')
    logger.info(f'the distrubution of the labels:\n{df[label_column].value_counts()}')

    texsts = df[text_column].fillna('').astype(str).tolist()
    labels = df[label_column].astype(int).tolist()

    train_text,temp_text,train_labels,temp_labels = train_test_split(
        texsts,labels,test_size = (test_size + val_size),
        random_state  =random_state,
        stratify = labels
    )

    val_texst,test_texst,val_labels,test_labels = train_test_split(temp_text,temp_labels,test_size  = test_size / (test_size + val_size),random_state = random_state,stratify = temp_labels)

    logger.info(f'Train : {len(train_text)},val: {len(val_texst)},test: {len(test_texst)}')

    return (
        train_text,val_texst,test_texst,
        train_labels,val_labels,test_labels
    )

def train_model(
    model_name:str = "bert-base-uncased",
    csv_path:str  = None,
    output_dir:str = './results',
    num_epochs:int = 3,
    batch_size:int  = 8,
    learning_rate:float = 0.00002,
    max_length:int = 256,
    warmup_steps:int = 500,
    weight_decay:float  =0.01,
    save_steps:int = 500,
    eval_steps:int = 500,
    logging_steps:int = 100,
    text_column:str = 'text_combined',
    label_column:str = 'label'

):

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Используется устройство: {device}")

    import os

    if csv_path is None:
        csv_path = r"C:\Users\toreb\Desktop\phishing  detection\phishing_clean.csv"

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Файл не найден: {csv_path}")


    logger.info(f'inisaliazint the tokenizator:{model_name}')
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    logger.info(f'loading and preparing the data')


    train_texsts,val_texsts,test_texsts,train_labels,val_labels,test_labels = load_and_prepare_data(csv_path,
    text_column = text_column,label_column = label_column)   


    logger.info(f'inisializing the model: {model_name}')

    model =  AutoModelForSequenceClassification.from_pretrained(model_name,num_labels=2)
    model.to(device)


    train_dataset = PushingTextDataset(train_texsts,train_labels,tokenizer,max_length)
    val_dataset = PushingTextDataset(val_texsts, val_labels, tokenizer, max_length)
    test_dataset = PushingTextDataset(test_texsts, test_labels, tokenizer, max_length)

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)


    training_args = TrainingArguments(
        output_dir = output_dir,
        num_train_epochs = num_epochs,
        per_device_train_batch_size = batch_size,
        per_device_eval_batch_size = batch_size,
        warmup_steps = warmup_steps,
        weight_decay = weight_decay,
        learning_rate = learning_rate,
        logging_dir = f'{output_dir}/logs',
        logging_steps = logging_steps,
        evaluation_strategy = 'steps',
        eval_steps  = eval_steps,
        save_strategy = 'steps',
        save_steps = save_steps,
        load_best_model_at_end = True,
        metric_for_best_model="eval_f1",
        greater_is_better=True,
        save_total_limit=3,
        fp16=torch.cuda.is_available(),
        dataloader_num_workers=0,
        report_to="none" 
    )


    trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]
)


    logger.info("Начало обучения")
    trainer.train()

    logger.info("Оценка на тестовом наборе")
    test_results = trainer.evaluate(test_dataset)
    logger.info(f"Результаты на тестовом наборе: {test_results}")

    logger.info(f"Сохранение модели в {output_dir}")
    trainer.save_model()
    tokenizer.save_pretrained(output_dir)

    logger.info("Обучение завершено")

    return trainer, test_results

if __name__ == "__main__":

    train_model()

        


        




