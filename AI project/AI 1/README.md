# AI for Drug Discovery — VS Code Python Project

## About
A beginner-friendly machine-learning demonstration inspired by the drug-discovery workflow.
It trains a Random Forest model on a **synthetic, fictional dataset** and predicts a toy
activity label. It demonstrates data loading, feature selection, train/test split,
model training, evaluation, and feature importance.

**Safety and scientific limitation:** This is not a real drug-discovery tool. The data,
labels, and example prediction are fictional. It cannot identify real medicines, predict
human safety or effectiveness, or guide laboratory work or treatment decisions.

## Run in Visual Studio Code
1. Install Python 3.10 or newer.
2. Open this extracted project folder in VS Code.
3. Open **Terminal → New Terminal**.
4. Create a virtual environment (recommended):

   Windows:
   ```powershell
   python -m venv .venv
   .venv\\Scripts\\activate
   ```

   macOS/Linux:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

5. Install libraries:
   ```bash
   pip install -r requirements.txt
   ```
6. Run:
   ```bash
   python app.py
   ```

If `python` is not recognized on Windows, try `py app.py`.

## Project files
- `app.py` — model training and evaluation
- `data/toy_compounds.csv` — synthetic sample data
- `requirements.txt` — Python libraries
- `README.md` — setup instructions

## What the program demonstrates
- Reads compound-like numeric descriptors from CSV
- Splits data into training and testing sets
- Trains a Random Forest classifier
- Prints accuracy, classification report, confusion matrix, and feature importance
- Makes a prediction for one fictional sample

Accuracy on a small synthetic dataset is not evidence of scientific validity.
