PREDICTIVE MAINTENANCE USING LSTM AUTOENCODER
->Unsupervised Fault Detection for Motor Vibration and Pump Sensor Systems

OVERVIEW
->In order to identify abnormalities in industrial motor and pump systems, this project uses an LSTM autoencoder to implement an end-to-end predictive maintenance system. Since the system is completely unsupervised, it can identify deviations and learn typical operating behavior without the need for labeled fault data. It is compatible with: 1D motor vibration signals Time-series multivariate sensor data (pump) Time-based sliding window modeling Anomaly detection based on reconstruction errors The process of statistical thresholding Plotting, CSV exports, and model saving This repository is set up like an ML pipeline that is ready for the industry.

PROBLEM STATEMENT
In practical industrial settings:

* Fault occurrences are infrequent.
* Failure events often lack proper labeling.
* Operating conditions fluctuate (such as changes in * incline, additional weight, or varying loads).
* Performance deterioration happens progressively over time.

The goal is to develop a system that:

* Understands the normal time-dependent behavior of    motors and pumps.
* Identifies unusual degradation trends.
* Differentiates genuine faults from slowdowns caused by * varying load conditions.
* Functions effectively without the need for labeled data.

WHY UNSUPERVISED LEARNING?

In industrial settings:

* The vast majority of data—about 99%—represents normal operation.
* Fault instances are scarce or sometimes missing entirely.
* Annotating sensor data streams is costly and time-consuming.
An LSTM Autoencoder captures normal sequential patterns during training. When presented with new data that deviates from these learned patterns, it struggles to reconstruct it accurately, resulting in a higher reconstruction error that signals a potential anomaly.

ARCHITECTURE

Motor Pipeline (1D Vibration)

Raw vibration data
* Data normalization
* Sliding window segmentation (2048 samples)
* LSTM encoder
* Encoded latent features
* LSTM decoder
* Reconstruction error calculation
* Anomaly detection via thresholding

Pump Pipeline (Multivariate Sensors)

Sensor data CSV
* Handling missing values
* Data normalization
* Sliding window segmentation (50 time steps × 52 sensors)
* LSTM encoder
* Encoded latent features
* LSTM decoder
* Reconstruction error calculation
* Anomaly detection via thresholding

MODEL DETAILS

Model Architecture: LSTM Autoencoder
Development Framework: PyTorch
Supported Hardware: CPU, CUDA-enabled GPUs, Apple MPS

Encoder:
Stacked LSTM layers
Compressed latent bottleneck representation

Decoder:
Latent vector broadcasted across the input sequence length
LSTM layers for sequence reconstruction

Loss Function:
Mean Squared Error (MSE) between input and reconstructed output

Anomaly Metric:
Average reconstruction error computed per sliding window

THRESHOLDING STATERGY

Two statistical thresholds are calculated:
* 95th Percentile (p95)
* Mean plus three times the standard deviation (mean + 3σ)

These thresholds enable:
* Sensitive anomaly detection using the p95 value
* Conservative fault identification with the mean + 3σ threshold

PROJECT STRUCTURE

predictive_maintenance/
│
├── data/
│   ├── raw/motor/
│   └── raw/pump/
│
├── outputs/
│   ├── models/
│   └── plots/
│
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── windowing.py
│   ├── model_autoencoder.py
│   ├── thresholds.py
│   ├── train.py
│   ├── evaluate.py
│   └── utils_logging.py
│
└── README.md

HOW TO RUN

1. Create a Virtual Environment

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

2. Train Models 

python src/train.py

This will generate:
* outputs/models/lstm_autoencoder_motor.pth
* outputs/models/lstm_autoencoder_pump.pth
* training loss plots

3. Evaluate And Generate Anomaly Scores

python src/evaluate.py

This will generate:
* anomaly_scores_motor.csv
* anomaly_scores_pump.csv
* anomaly plots with threshold lines

SAMPLE RESULTS

Motor:
* Clear abnormal vibration clusters detected
* Sustained high reconstruction error indicates degradation

Pump:
* Sparse spikes above threshold
* Clear separation between normal and abnormal behavior

KEY ENGINEERING FEATURES

* Config-driven architecture
* Modular pipeline design
* Memory-safe evaluation (batch-based scoring)
* MPS acceleration support (Mac M1/M2)
* Logging system
* Clean error handling
* Reproducibility with fixed seeds
* Automatic output directory creation
* CSV + visualization export

WHAT MAKE THIS INDUSTRY READY

* Handles missing sensor values
* Works for both 1D and multivariate time series
* Fully unsupervised
* Scalable window-based modeling
* Statistical thresholding for deployment
* Structured for production extension 

FUTURE IMPROVEMENTS 

* Early stopping
* Real-time streaming inference
* Online threshold adaptation
* Model versioning
* Deployment with FastAPI
* Dashboard integration