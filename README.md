# Local Autonomous Machine Learning Agent

## Project Overview

This project implements a local autonomous Machine Learning agent using
the ReAct (Reasoning and Acting) architecture.

The agent uses the Llama 3.2 3B model through Ollama to understand user
requests, select appropriate Python tools, execute machine learning
operations, observe results, and provide final answers.

The system runs locally using WSL2 Ubuntu and supports GPU acceleration
when CUDA is available.

## Technologies Used

- Python
- WSL2 Ubuntu
- Ollama
- Llama 3.2 3B
- PyTorch
- Scikit-learn
- NumPy
- Pandas
- CUDA

## Main Features

### 1. Autonomous ReAct Agent

The agent follows this process:

Thought -> Action -> Observation -> Final Answer

It can select and execute available machine learning tools based on
the user's request.

### 2. Machine Learning Tools

The project provides six tools:

1. load_dataset_summary
2. train_sklearn_model
3. tune_model
4. apply_pca
5. select_features
6. train_pytorch_mlp

### 3. Model Optimization

GridSearchCV is used to tune Support Vector Machine and Decision Tree
models.

### 4. Dimensionality Reduction

Principal Component Analysis (PCA) reduces the number of features
while measuring the retained explained variance.

### 5. Feature Selection

Sequential Feature Selection identifies useful dataset features.

### 6. PyTorch Neural Network

The configurable MLP includes:

- Fully connected layers
- Batch Normalization
- ReLU activation
- Dropout
- Adam optimizer
- Step learning-rate scheduler

### 7. Self-Healing Error Recovery

The agent can observe tool errors, reason about the cause, correct
arguments, and retry.

Tested recovery scenarios include:

- Invalid learning-rate parameter
- Invalid dataset feature selection
- NaN loss during PyTorch training

### 8. Benchmarking

Three classification algorithms are compared using five-fold
stratified cross-validation on Iris and Wine datasets.

## Project Structure

cse445_agent/
|
|-- ml_tools.py
|-- react_agent.py
|-- benchmark_runner.py
|-- benchmark_results.md
|-- requirements.txt
|-- README.md
|-- .gitignore
|
|-- logs/
|   |-- trace1.txt
|   |-- trace2.txt
|   |-- trace3.txt
|   |-- self_healing_invalid_parameter.txt
|   |-- self_healing_shape_mismatch.txt
|   |-- self_healing_nan_loss.txt
|   |-- self_healing_nan_recovery.txt

## Available Datasets

The project supports:

- Iris
- Wine
- Breast Cancer Wisconsin

These datasets are provided by Scikit-learn.

## Installation and Setup

### 1. Install WSL2 and Ubuntu

Install WSL2 and an Ubuntu distribution on Windows.

### 2. Install Ollama

Install Ollama inside Ubuntu and download the model:

ollama pull llama3.2:3b

### 3. Create a Python Virtual Environment

python3 -m venv venv

source venv/bin/activate

### 4. Install Python Dependencies

pip install -r requirements.txt

Install a PyTorch build compatible with your CUDA environment
if GPU acceleration is required.

### 5. Run the Agent

python react_agent.py

Enter a machine learning request when prompted.

Type exit to stop the agent.

## Run Benchmarking

Execute:

python benchmark_runner.py

The benchmark results are saved in benchmark_results.md.

## Execution Logs

The logs directory contains ReAct execution traces and self-healing
test results.

These logs demonstrate multi-step tool execution, error observation,
parameter correction, and successful retries.

## Benchmark Results

Five-fold stratified cross-validation results:

| Dataset | SVM | Decision Tree | Random Forest |
|---------|-----|---------------|---------------|
| Iris | 96.00% | 94.67% | 95.33% |
| Wine | 98.33% | 89.32% | 97.75% |

The values represent mean cross-validation accuracy.
See benchmark_results.md for standard deviations and details.

## Local LLM Latency

An initial Ollama API request on the local system recorded:

- Total duration: approximately 49.34 seconds
- Model loading duration: approximately 47.84 seconds

This was an initial model-loading measurement, not a warm-request
average.

## Privacy

The language model is hosted locally through Ollama. User prompts
are processed by the local model rather than a remote LLM API.

## Project Purpose

This project demonstrates the integration of local language models,
autonomous tool execution, machine learning workflows, and
self-healing error recovery.
