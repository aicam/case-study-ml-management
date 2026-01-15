
import mlflow
import mlflow.sklearn
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

def main():
    # Set our tracking server uri for logging
    mlflow.set_tracking_uri("file:///home/ali/UCI/case-study-ml-management/mlflow_exploration/mlruns")
    
    # Enable autologging
    mlflow.sklearn.autolog()

    print("Loading data...")
    wine = load_wine()
    X = wine.data
    y = wine.target

    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Define hyperparameters
    n_estimators = 100
    max_depth = 6
    
    print(f"Starting training run with n_estimators={n_estimators}, max_depth={max_depth}")

    with mlflow.start_run() as run:
        # Create and train the model
        rf = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
        rf.fit(X_train, y_train)

        # Predict and evaluate
        predictions = rf.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)
        
        # Log specific metrics that might not be captured by autolog (though autolog does a lot)
        mlflow.log_metric("custom_accuracy", accuracy)

        print(f"Model trained. Accuracy: {accuracy}")
        print(f"Run ID: {run.info.run_id}")
        print(f"Artifact URI: {mlflow.get_artifact_uri()}")
        
if __name__ == "__main__":
    main()
