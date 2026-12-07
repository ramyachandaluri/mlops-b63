"""Prefect orchestration. Run: python flow.py"""
from prefect import flow, task
from generate_data import main as generate
from train import main as train

@task(name="generate-versioned-data", retries=1)
def generate_task():
    generate()

@task(name="train-evaluate-register", retries=0)
def train_task():
    train()

@flow(name="SET07-network-latency-mlops")
def network_latency_flow():
    generate_task()
    train_task()

if __name__ == "__main__":
    network_latency_flow()
