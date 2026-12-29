"""
AI for Drug Discovery - Educational Demo
This project uses a small SYNTHETIC dataset to demonstrate a machine-learning
workflow for classifying fictional compounds as "higher" or "lower" activity.

Important: This is not biomedical research, does not predict real drug efficacy,
and must not be used to select compounds for medical or laboratory use.
"""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

DATA_PATH = Path(__file__).parent / "data" / "toy_compounds.csv"

def main():
    print("=" * 55)
    print("       AI FOR DRUG DISCOVERY - TOY ML DEMO")
    print("=" * 55)
    print("Educational simulation using fictional compound data only.\\n")

    df = pd.read_csv(DATA_PATH)
    print("Dataset preview:")
    print(df.head(), "\\n")

    features = ["molecular_weight", "logp", "h_bond_donors", "h_bond_acceptors", "rotatable_bonds"]
    X = df[features]
    y = df["activity_class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print("Model: Random Forest Classifier")
    print(f"Test accuracy on toy data: {accuracy_score(y_test, predictions):.2%}")
    print("\\nClassification report:")
    print(classification_report(y_test, predictions, zero_division=0))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, predictions))

    importance = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)
    print("\\nFeature importance (demo only):")
    print(importance.to_string())

    # Predict one fictional example using descriptor values entered below.
    example = pd.DataFrame([{
        "molecular_weight": 310,
        "logp": 2.1,
        "h_bond_donors": 2,
        "h_bond_acceptors": 5,
        "rotatable_bonds": 4
    }])
    result = model.predict(example)[0]
    print("\\nFictional example prediction:")
    print(f"Predicted activity class: {result}")
    print("This result is only a demonstration and has no real-world drug meaning.")

if __name__ == "__main__":
    main()
