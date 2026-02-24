import os
import matplotlib.pyplot as plt
import pandas as pd

def plot_training_loss(train_losses, save_path="outputs/plots/training_loss.png"):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    plt.figure(figsize=(8, 5))
    plt.plot(train_losses, label="Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss (MSE)")
    plt.title("Training Loss Curve")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_anomaly_scores(anomaly_scores, threshold=None, save_path="outputs/plots/anomaly_scores.png"):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    plt.figure(figsize=(10, 5))
    plt.plot(anomaly_scores, label="Anomaly Score")

    if threshold is not None:
        plt.axhline(y=threshold, linestyle="--", label="Threshold")

    plt.xlabel("Window Index")
    plt.ylabel("Reconstruction Error")
    plt.title("Anomaly Scores Over Time")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_anomaly_from_csv(csv_path="outputs/plots/anomaly_scores.csv", threshold=None,
                          save_path="outputs/plots/anomaly_scores_from_csv.png"):
    df = pd.read_csv(csv_path)
    scores = df["anomaly_score"].values
    plot_anomaly_scores(scores, threshold=threshold, save_path=save_path)