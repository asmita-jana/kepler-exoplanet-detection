# Exoplanet Detection Using Machine Learning and Deep Learning

A supervised machine learning project that explores the classification of exoplanet signals using stellar brightness time-series data from NASA's Kepler mission.

This project develops and compares two classification models:

- **Random Forest Classifier** — uses statistical features extracted from stellar light curves.
- **1D Convolutional Neural Network (CNN)** — learns patterns directly from sequential light-curve measurements.

The project investigates how traditional machine learning and deep learning techniques can be applied to labelled astronomical time-series data.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Objectives](#objectives)
- [Dataset](#dataset)
- [Project Workflow](#project-workflow)
- [Data Preprocessing](#data-preprocessing)
- [Models](#models)
- [Evaluation Metrics](#evaluation-metrics)
- [Final Test Results](#final-test-results)
- [Saved Outputs](#saved-outputs)
- [Technologies Used](#technologies-used)
- [How to Run](#how-to-run)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)
- [References](#references)
- [License](#license)

---

## Project Overview

An **exoplanet** is a planet that orbits a star outside our Solar System. One method used to detect exoplanets is the *transit method*.

When a planet passes in front of its host star, it can cause a small decrease in the star's observed brightness. Astronomers study these changes over time using a graph called a **light curve**.

NASA's Kepler mission collected extensive stellar brightness measurements to help identify potential planetary transits.

This project uses labelled Kepler light-curve data to build binary classification models that distinguish between two dataset classes:

- **Non-Exoplanet:** a record labelled as a non-exoplanet.
- **Exoplanet:** a record labelled as an exoplanet.

Two different approaches are explored: statistical feature-based classification using Random Forest and sequence-based classification using a 1D CNN.

The models are evaluated using a separate test dataset to examine their performance on unseen records.

> **Important:** This is an experimental classification project using an existing labelled dataset. Model predictions are not independent astronomical confirmations or discoveries of exoplanets.

## Objectives

- Understand and visualize stellar brightness time-series data.
- Explore the structure and class distribution of the Kepler dataset.
- Clean and normalize the light-curve measurements.
- Extract statistical features from each light curve.
- Develop a Random Forest classification model.
- Build a 1D CNN for time-series classification.
- Address class imbalance using class-weighting techniques.
- Compare model performance using classification metrics.
- Evaluate both models on a separate test dataset.
- Save trained models, predictions, evaluation results, and project configuration.

## Dataset

**Dataset:** [Kepler Labelled Time Series Data – Kaggle](https://www.kaggle.com/datasets/keplersmachines/kepler-labelled-time-series-data)

The project uses two CSV files from the dataset:

| File | Purpose |
|---|---|
| `exoTrain.csv` | Used for model development, training, and validation |
| `exoTest.csv` | Reserved for final evaluation on separate test records |

Each row represents a stellar observation and contains:

- One target column named `LABEL`.
- 3,197 brightness measurements representing the light curve.

### Dataset dimensions

| Dataset | Records | Brightness measurements | Total columns |
|---|---:|---:|---:|
| Training | 5,087 | 3,197 | 3,198 |
| Testing | 570 | 3,197 | 3,198 |

### Target labels

The original dataset uses the following labels:

| Original label | Encoded label | Class |
|---|---:|---|
| 1 | 0 | Non-Exoplanet |
| 2 | 1 | Exoplanet |

The labels are converted into binary values before model training.

### Class imbalance

The training dataset contains substantially more non-exoplanet records than exoplanet records.

| Class | Training records |
|---|---:|
| Non-Exoplanet | 5,050 |
| Exoplanet | 37 |

The test dataset also contains a very small number of exoplanet examples: 5 out of 570 records.

This imbalance is an important consideration throughout model training and evaluation. A model could achieve high overall accuracy while failing to identify a meaningful proportion of the minority class.

## Project Workflow

The notebook follows a supervised machine learning workflow:

1. Import libraries and load the datasets.
2. Inspect dataset structure, missing values, duplicates, and labels.
3. Explore the class distribution.
4. Visualize sample light curves from both classes.
5. Clean and normalize brightness measurements.
6. Convert the original labels into binary values.
7. Split the training data into training and validation subsets using stratified sampling.
8. Calculate class weights to address class imbalance.
9. Extract statistical features for the Random Forest model.
10. Build and train the Random Forest classifier.
11. Prepare normalized sequential inputs for the 1D CNN.
12. Build and train the CNN using class weights and training callbacks.
13. Evaluate both models on the validation data.
14. Evaluate both trained models on the separate test data.
15. Compare model performance and export the results and trained artifacts.

## Data Preprocessing

Preprocessing is performed to prepare the brightness measurements for model training and to reduce numerical instability.

### 1. Handling invalid values

Infinite values are replaced with missing values. Missing values are handled during normalization, and the CNN preprocessing includes an additional cleaning step to replace invalid observations using the median of the corresponding light curve.

### 2. Light-curve normalization

Each light curve is normalized independently using its median brightness:

- The median is calculated for each record.
- Brightness values are divided by the corresponding median.
- One is subtracted from the normalized values.
- Remaining missing values are filled with zero.

This reduces differences in brightness scale between individual stars.

### 3. Binary label encoding

The original labels are converted as follows:

- Original label `1` becomes `0` (Non-Exoplanet).
- Original label `2` becomes `1` (Exoplanet).

### 4. Train-validation split

The training dataset is divided using an 80:20 train-validation split.

Stratified sampling is used to preserve class proportions in both subsets.

The split uses `random_state=42` to make the experiment reproducible.

### 5. CNN-specific preprocessing

For the CNN, the light curves are reshaped into the following input format:

`(samples, 3197, 1)`

Robust normalization is applied using the median and interquartile range (IQR). Additional safeguards handle very small scale values, and normalized observations are clipped to the range `[-10, 10]`.

## Models

### 1. Random Forest Classifier

Random Forest is an ensemble learning algorithm that combines multiple decision trees to produce a classification result.

In this project, the model does not receive the complete light-curve sequence directly. Instead, 12 statistical features are extracted from each normalized light curve.

#### Statistical feature extraction

The following features are calculated:

| No. | Feature | Description |
|---:|---|---|
| 1 | Mean | Average brightness value |
| 2 | Standard Deviation | Variation in brightness values |
| 3 | Minimum | Lowest brightness value |
| 4 | Maximum | Highest brightness value |
| 5 | Median | Middle brightness value |
| 6 | 25th Percentile | First quartile |
| 7 | 75th Percentile | Third quartile |
| 8 | Range | Difference between maximum and minimum |
| 9 | Interquartile Range | Difference between the 75th and 25th percentiles |
| 10 | Mean Absolute Difference | Average absolute difference between consecutive observations |
| 11 | Standard Deviation of Differences | Variation in consecutive differences |
| 12 | Skewness | Measure of distribution asymmetry |

#### Model configuration

| Parameter | Value |
|---|---|
| Number of estimators | 300 |
| Maximum depth | 8 |
| Minimum samples per leaf | 2 |
| Class weighting | `balanced_subsample` |
| Random state | 42 |

The trained model is evaluated using classification metrics and a confusion matrix. Feature importance is also examined to understand the contribution of the extracted statistical features.

### 2. One-Dimensional Convolutional Neural Network (1D CNN)

A 1D CNN is a deep learning architecture designed to learn patterns from sequential data.

Unlike Random Forest, the CNN receives the normalized light-curve measurements directly and learns relevant patterns through convolutional layers.

#### CNN architecture

The model consists of:

1. Input layer with shape `(3197, 1)`.
2. Conv1D layer with 32 filters and kernel size 5.
3. MaxPooling1D layer.
4. Conv1D layer with 64 filters and kernel size 5.
5. MaxPooling1D layer.
6. Conv1D layer with 128 filters and kernel size 3.
7. GlobalAveragePooling1D layer.
8. Dense layer with 64 neurons and ReLU activation.
9. Dropout layer with a rate of 0.4.
10. Sigmoid output layer for binary classification.

#### Training configuration

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Learning rate | 0.0005 |
| Loss function | Binary cross-entropy |
| Batch size | 32 |
| Maximum epochs | 50 |
| Output activation | Sigmoid |
| Class weighting | Balanced class weights |

Early stopping and learning-rate reduction callbacks are used during training.

Training and validation loss and accuracy are plotted to monitor the model's learning behaviour.

## Evaluation Metrics

Both models are evaluated using the following metrics:

| Metric | Description |
|---|---|
| Accuracy | Overall proportion of correctly classified records |
| Precision | Proportion of predicted exoplanet records that are actually labelled exoplanets |
| Recall | Proportion of actual exoplanet records correctly identified |
| F1-score | Harmonic mean of precision and recall |
| PR-AUC | Area under the Precision-Recall curve |
| ROC-AUC | Area under the Receiver Operating Characteristic curve |

Confusion matrices and classification reports are also used to examine correct predictions, false positives, and false negatives.

PR-AUC and recall are particularly relevant because the dataset contains very few positive examples.

## Final Test Results

The final comparison is performed using `exoTest.csv`, which is kept separate from model training and validation.

The previously shared final test output reported the following results:

| Metric | Random Forest | 1D CNN |
|---|---:|---:|
| Accuracy | 99.65% | 99.65% |
| Precision | 1.00 | 1.00 |
| Recall | 0.60 | 0.60 |
| F1-score | 0.75 | 0.75 |
| PR-AUC | 0.6035 | 0.6035 |
| ROC-AUC | 0.80 | 0.80 |

### Interpretation

Both models achieved the same reported test metrics in this experiment.

Although the accuracy is high, the test dataset contains only five exoplanet records. A recall of 0.60 means that three of those five positive records were correctly identified.

This illustrates why accuracy alone is not sufficient for evaluating a highly imbalanced classification problem.

Precision, recall, F1-score, and PR-AUC provide additional information about the models' performance on the minority class.

The results should be interpreted cautiously because a very small number of positive test examples makes the metrics sensitive to individual predictions.

## Saved Outputs

The notebook includes code to export the trained models and experiment results to the Kaggle working directory.

| File | Description |
|---|---|
| `random_forest_model.pkl` | Trained Random Forest model saved using Joblib |
| `exoplanet_cnn.keras` | Trained 1D CNN model saved in Keras format |
| `validation_results.csv` | Validation performance comparison |
| `final_test_results.csv` | Final test performance comparison |
| `exoplanet_test_predictions.csv` | Actual labels, predicted labels, and prediction probabilities for both models |
| `project_config.json` | Project configuration, input shape, model names, training settings, and classification threshold |

These files are generated by the notebook. They are not necessarily included in this GitHub repository.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| NumPy | Numerical computation and array operations |
| Pandas | Dataset loading and manipulation |
| Matplotlib | Data visualization |
| Scikit-learn | Random Forest, data splitting, class weighting, and evaluation metrics |
| TensorFlow / Keras | CNN architecture and model training |
| Joblib | Random Forest model serialization |
| Jupyter Notebook | Interactive development environment |
| Kaggle Notebooks | Cloud-based development and execution |

## How to Run

### Option 1: Run on Kaggle

The project was developed using Kaggle Notebooks.

1. Open the [Kaggle project notebook](https://www.kaggle.com/code/asmitajana/exoplanet-detection-using-random-forest-and-1d-cnn/script).
2. Select **Copy & Edit** to create an editable notebook.
3. Add the [Kepler Labelled Time Series dataset](https://www.kaggle.com/datasets/keplersmachines/kepler-labelled-time-series-data) as notebook input.
4. Run the notebook cells in order.
5. Review the visualizations, model evaluation results, and exported artifacts.

### Option 2: Run Locally

Clone the repository:

```bash
git clone https://github.com/asmita-jana/kepler-exoplanet-detection-ml.git
cd kepler-exoplanet-detection-ml
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Or activate it on macOS / Linux:

```bash
source .venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Download the dataset from Kaggle and make the CSV files available locally.

**Note:** The notebook currently uses Kaggle-specific input paths under `/kaggle/input/`. When running locally, update the dataset paths in the data-loading cell to match the location of your downloaded CSV files.

Launch Jupyter:

```bash
jupyter notebook
```

Open the notebook and execute the cells in order.

## Limitations

- The dataset is highly imbalanced.
- The training dataset contains only 37 exoplanet records.
- The independent test dataset contains only five exoplanet records.
- The small number of positive examples makes recall and other minority-class metrics sensitive to individual predictions.
- High accuracy can be misleading when the majority class dominates the dataset.
- Model performance may be sensitive to preprocessing choices and the limited number of labelled examples.
- The classification output reflects the labels and patterns in the supplied dataset; it does not independently confirm the existence of an exoplanet.

The project should therefore be considered an experimental machine learning classification study rather than a validated astronomical detection system.

## Future Improvements

Potential directions for extending this project include:

- Evaluating model performance using repeated stratified cross-validation.
- Testing on larger and more diverse astronomical datasets.
- Experimenting with deeper CNN architectures.
- Exploring LSTM and other time-series models.
- Performing systematic hyperparameter optimization.
- Investigating decision-threshold selection to improve minority-class detection.
- Applying model interpretability techniques.
- Developing an interactive web-based interface for exploring light curves and model predictions.

## References

### Dataset

- [Kepler Labelled Time Series Data – Kaggle](https://www.kaggle.com/datasets/keplersmachines/kepler-labelled-time-series-data)

### Project Notebook

- [Exoplanet Detection Using Random Forest and 1D CNN – Kaggle Notebook](https://www.kaggle.com/code/asmitajana/exoplanet-detection-using-random-forest-and-1d-cnn/script)

### Documentation

- [NASA Kepler Mission](https://science.nasa.gov/mission/kepler/)
- [Scikit-learn Documentation](https://scikit-learn.org/)
- [TensorFlow Documentation](https://www.tensorflow.org/)
- [Keras Documentation](https://keras.io/)
- [NumPy Documentation](https://numpy.org/)
- [Pandas Documentation](https://pandas.pydata.org/)
- [Matplotlib Documentation](https://matplotlib.org/)

## Acknowledgements

This project uses publicly available Kepler-labelled time-series data and open-source Python libraries for machine learning, deep learning, and data analysis.

## License

The source code in this repository is licensed under the **MIT License**. You are free to use, copy, modify, merge, publish, distribute, sublicense, and sell copies of the software, subject to the conditions of the MIT License.

See the [LICENSE](LICENSE) file for the full license text.

**Note:** The Kepler labelled time-series dataset used in this project is provided separately and remains subject to its original license and terms of use. The MIT License in this repository does not change the dataset's licensing conditions.
