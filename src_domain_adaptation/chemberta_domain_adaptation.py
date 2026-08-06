import pandas as pd
from datasets import Dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForMaskedLM, 
    DataCollatorForLanguageModeling, 
    TrainingArguments, 
    Trainer,
    EarlyStoppingCallback 
)

def main():
    print("Loading data...")
    # 1. Load your TSV file 
    df = pd.read_csv('resources/hmdb_smiles.tsv', sep='\t', header=None, names=['ID', 'SMILES'])

    # 2. Convert to a Hugging Face Dataset and split
    dataset = Dataset.from_pandas(df)
    dataset = dataset.train_test_split(test_size=0.1)
    print("Dataset split successful!")

    print("\nStarting tokenization...")
    # 3. Initialize Tokenizer
    model_name = "DeepChem/ChemBERTa-100M-MLM"
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # 4. Tokenize Function
    def tokenize_function(examples):
        return tokenizer(examples["SMILES"], padding="max_length", truncation=True, max_length=128)

    # 5. Apply Tokenization
    tokenized_datasets = dataset.map(tokenize_function, batched=True)
    print("Tokenization complete!")

    print("\nPreparing model for training...")
    
    # 6. Set up the Data Collator (The 15% Masking Rule)
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer, 
        mlm=True, 
        mlm_probability=0.15
    )

    # 7. Load the Base Model
    model = AutoModelForMaskedLM.from_pretrained(model_name)

    # 8. Training Rules
    training_args = TrainingArguments(
        output_dir="./domain_adaptation/chemberta/training_checkpoints", 
        eval_strategy="epoch",
        save_strategy="epoch",             
        save_total_limit=5,                
        load_best_model_at_end=True,       
        metric_for_best_model="eval_loss", 
        learning_rate=2e-5,
        num_train_epochs=50,               
        weight_decay=0.01,
        per_device_train_batch_size=32, 
        per_device_eval_batch_size=32,
        fp16=True, 
        logging_dir='./domain_adaptation/chemberta/logs',
        logging_steps=100,
    )

    # 9. Initialize the Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["test"],
        data_collator=data_collator,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)] 
    )

    print("\nSTARTING FINE-TUNING...")
    
    # 10. Train the model
    trainer.train()
    # Use this to keep training from checkpoint
    # trainer.train(resume_from_checkpoint=True)

    print("\nTraining Complete! Saving best model...")
    
    # 11. Save best model
    final_model_path = "./domain_adaptation/chemberta/models/chemberta_model_adaptation_best_model" 
    trainer.save_model(final_model_path)
    tokenizer.save_pretrained(final_model_path)

    # 12. Save training history
    trainer.save_state()
    
    print(f"Model and tokenizer safely saved to: {final_model_path}")

if __name__ == "__main__":
    main()