
import sys
import mlflow
import mlflow.sklearn
import numpy as np
from sklearn.datasets import load_wine

def main():
    if len(sys.argv) < 2:
        print("Usage: python predict.py <RUN_ID>")
        sys.exit(1)

    run_id = sys.argv[1]
    
    # Construct the model URI
    # We assume the model was logged as 'model' (default behavior of autolog or manual logging)
    # The path usually looks like runs:/<run_id>/model
    model_uri = f"runs:/{run_id}/model"
    
    # Set tracking URI to ensure we look in the right place
    mlflow.set_tracking_uri("file:///home/ali/UCI/case-study-ml-management/mlflow_exploration/mlruns")

    print(f"Loading model from: {model_uri}")
    try:
        model = mlflow.sklearn.load_model(model_uri)
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    # Load some sample data to predict on
    print("Loading sample data for prediction...")
    wine = load_wine()
    # Let's take the first 5 samples
    samples = wine.data[:5]
    actuals = wine.target[:5]

    print(f"Predicting on {len(samples)} samples...")
    predictions = model.predict(samples)

    for i, (pred, actual) in enumerate(zip(predictions, actuals)):
        print(f"Sample {i+1}: Predicted class {pred}, Actual class {actual}")

if __name__ == "__main__":
    main()
