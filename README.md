# Iris Flower Classification Using Machine Learning

## Project Overview

This project uses Machine Learning to classify Iris flowers into three species based on their measurements.

The classification is performed using the Random Forest Classifier algorithm.

## Objective

To build a Machine Learning model that predicts the species of an Iris flower using sepal and petal measurements.

## Dataset Description

The project uses the Iris.csv dataset.

- Total records: 150
- Total original columns: 6
- Input features: 4
- Target variable: Species
- Flower species:
  - Iris-setosa
  - Iris-versicolor
  - Iris-virginica

The Id column is excluded during model training.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Visual Studio Code

## Machine Learning Algorithm

Random Forest Classifier is used for training and predicting flower species.

The dataset is divided into:

- 80% Training data
- 20% Testing data

## Project Implementation

1. Dataset loading
2. Data exploration and preprocessing
3. Data visualization
4. Training and testing data splitting
5. Random Forest model training
6. Flower species prediction
7. Model evaluation
8. Confusion matrix visualization

## Results

- Training accuracy: 100%
- Testing accuracy: 100%
- Evaluation metrics: Precision, Recall and F1-score
- Confusion matrix used to visualize classification results

## How to Run the Project

1. Install Python.
2. Install the required libraries using:

   `pip install -r requirements.txt`

3. Keep Iris.csv in the same folder as main.py.
4. Run the program:

   `python main.py`

## Conclusion

The Random Forest Classifier successfully classified Iris flowers using their sepal and petal measurements. The model achieved 100% accuracy on the training and testing datasets for the selected data split.
