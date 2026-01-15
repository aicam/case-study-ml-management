# MLflow Exploration

This project explores `mlflow` for managing machine learning model configuration, environment, and usage.

## project Structure

- `src/`: Contains source code for training and prediction.
  - `train.py`: Trains a RandomForest model on the Wine dataset and logs it to MLflow.
  - `predict.py`: Loads a trained model using its Run ID and performs inference.
- `venv/`: Python virtual environment.
- `mlruns/`: Directory where MLflow logs runs, params, metrics, and artifacts (locally).

## Setup

1.  **Create Virtual Environment & Install Dependencies**
    The virtual environment is located in the root directory (`../venv` relative to this folder).
    ```bash
    # Go to root directory
    cd ..
    # Create venv (if python3-venv is missing, try without-pip and get-pip.py)
    python3 -m venv venv
    source venv/bin/activate
    pip install mlflow scikit-learn pandas
    ```

    *Note: The environment is already set up in the root of the repository.*

## Usage

### 1. Training a Model

Run the training script (make sure venv is activated):

```bash
# From the root directory:
source venv/bin/activate
# Then navigate to the project or run with path:
python mlflow_exploration/src/train.py
```

Arguments are relative, so if you are in `mlflow_exploration`:
```bash
source ../venv/bin/activate
python src/train.py
```

This will:
- Load the Wine dataset.
- Train a RandomForestClassifier.
- Log parameters (n_estimators, max_depth), metrics (accuracy), and the model itself.
- Output a **Run ID** (e.g., `ce919b4056ea45d0a4e618c0e8333f71`).

### 2. Making Predictions

Use the **Run ID** from the training step to load the model and make predictions:

```bash
python src/predict.py <RUN_ID>
```

Example:
```bash
python src/predict.py ce919b4056ea45d0a4e618c0e8333f71
```

### 3. Exploring with MLflow UI

MLflow provides a web interface to inspect runs, compare models, and view artifacts.

To launch the UI:
```bash
mlflow ui
```

Then open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser.

## Future Exploration

### Docker
MLflow can package models as Docker containers for deployment.
To build a Docker image for a specific run:
```bash
mlflow models build-docker -m "runs:/<RUN_ID>/model" -n "my-wine-model"
```

### Model Serving
Serve the model as a local REST API:
```bash
mlflow models serve -m "runs:/<RUN_ID>/model" -p 1234
```
Then query it:
```bash
curl -X POST -H "Content-Type: application/json" --data '{"inputs": [[13.2, 1.78, 2.14, 11.2, 100, 2.65, 2.76, 0.26, 1.28, 4.38, 1.05, 3.4, 1050]]}' http://127.0.0.1:1234/invocations
```
