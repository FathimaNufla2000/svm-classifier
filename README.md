# 🧠 SVM Classifier - Iris Dataset

A Support Vector Machine (SVM) Classifier built to predict Iris flower species based on sepal and petal measurements, using Python and scikit-learn.

🔗 **Repository:** [github.com/FathimaNufla2000/svm-classifier](https://github.com/FathimaNufla2000/svm-classifier)

---

## 📌 Project Overview

This project builds an SVM Classifier with an RBF (Radial Basis Function) kernel to predict the species of an Iris flower (setosa, versicolor, or virginica) from its sepal and petal dimensions. It covers data cleaning, model training, evaluation, and prediction on new data.

---

## ✨ Features

- 📥 **Data Loading & Preview**: Load and inspect the Iris dataset (shape, structure)
- ❓ **Missing Value Handling**: Detects and removes rows with null values
- 🎯 **Feature Selection**: Drops non-predictive columns (`Id`) and separates features (`X`) from target (`y`)
- ✂️ **Train-Test Split**: 70/30 split for training and evaluation
- 🧠 **Model Training**: Fits an `SVC` (Support Vector Classifier) with RBF kernel on the training data
- 📈 **Model Evaluation**: Accuracy score on the test set
- 🔮 **Prediction on New Data**: Demonstrates predicting the species of a new, unseen flower sample

---

## 🛠 Technology Stack

- **Language**: Python 3
- **Libraries**: Pandas, scikit-learn
- **Environment**: Jupyter Notebook

---

## 📂 Project Structure

```text
svm-classifier/
├── SVM_Classifier_code.ipynb   # Main notebook
├── Iris.csv                     # Iris flower dataset
└── README.md
```

---

## 📊 Dataset

The dataset (`Iris.csv`) contains **154 records** (before cleaning) with the following features:

- `Id` - Row identifier (excluded from model training)
- `SepalLengthCm`, `SepalWidthCm` - Sepal dimensions
- `PetalLengthCm`, `PetalWidthCm` - Petal dimensions
- **Target variable**: `Species` (Iris_setosa / Iris_versicolor / Iris_virginica)

---

## ⚙️ Prerequisites

- Python 3.x
- Jupyter Notebook
- Pandas, scikit-learn

---

## 🚀 Installation & Running Instructions

### Method 1: Clone and Run Locally

```bash
git clone https://github.com/FathimaNufla2000/svm-classifier.git
cd svm-classifier
pip install pandas scikit-learn jupyter
jupyter notebook SVM_Classifier_code.ipynb
```
Make sure `Iris.csv` is in the same folder as the notebook before running.

### Method 2: Using an IDE (VS Code)

1. Open the project folder in VS Code
2. Install the **Jupyter** extension
3. Open the notebook file
4. Select a Python kernel and run cells sequentially

---

## 🔑 Model Configuration

```python
svm = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42)
```

- **kernel='rbf'** - Radial Basis Function kernel, handles non-linear decision boundaries well
- **C=1.0** - Regularization strength (controls trade-off between margin width and misclassification)
- **gamma='scale'** - Kernel coefficient, automatically scaled based on feature variance

---

## 🔑 Key Results

| Metric | Value |
|---|---|
| **Accuracy** | ~0.9778 |

The model correctly classifies about 98% of test samples.

### Sample Prediction
```python
new_data = pd.DataFrame({
    'SepalLengthCm': [4.6],
    'SepalWidthCm': [3.1],
    'PetalLengthCm': [1.5],
    'PetalWidthCm': [0.2]
})
prediction = svm.predict(new_data)
print(prediction)
# Output: ['Iris_setosa']
```

---

## 🩺 Troubleshooting

**`FileNotFoundError: Iris.csv`** → Ensure the CSV is in the same directory as the notebook.

**`ModuleNotFoundError: No module named 'sklearn'`** → Run `pip install scikit-learn`.

**`UserWarning: X has feature names, but ... was fitted without feature names`** → Ensure `new_data` column names exactly match the training feature names.

---

## 🚧 Future Enhancements

- Tune hyperparameters (`C`, `gamma`, `kernel`) using GridSearchCV
- Try different kernels (`linear`, `poly`) and compare performance
- Feature scaling (StandardScaler) - SVMs are sensitive to feature scale
- Cross-validation for more robust accuracy estimates
- Compare performance with Decision Tree and Random Forest classifiers

---

## 👩‍💻 Author

**Fathima Nufla**
[GitHub](https://github.com/FathimaNufla2000) · [LinkedIn](https://www.linkedin.com/in/fathima-nufla-a8a421243/)

---

## 📄 License

This project was developed for educational and academic purposes.