import os
import argparse
os.environ["KERAS_BACKEND"] = "torch"

from src_domain_adaptation.FileManager import UnifyEmbeddings
from src_domain_adaptation.Encoders import GenerateEmbeddings
from src_domain_adaptation.CCSTrainer import CCSTrainer

if __name__ == "__main__":
    print(f"Environment variable KERAS_BACKEND = {os.environ.get('KERAS_BACKEND')}")

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, help="Target model to run")
    args = parser.parse_args()

    GenerateEmbeddings(target_model=args.model)
    UnifyEmbeddings(target_model=args.model)
    CCSTrainer(target_model=args.model)