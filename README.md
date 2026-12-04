# Housing Price Prediction with Linear Regression

A housing price prediction project built with a simple linear regression model. The data handling is done with NumPy and pandas only.

## Project Structure

| File | Description |
|------|-------------|
| `dataset_exploration.ipynb` | Main notebook: data exploration, model definition, prediction and error calculation |
| `experiments.ipynb` | Experiments notebook: different feature engineering approaches and parameter testing |
| `Housing.csv` | Main dataset (545 rows, 13 columns) |
| `model.py` | Contains the `LinearRegression` model implementation |
| `requirements.txt` | Required Python packages |

## Notebooks

### `dataset_exploration.ipynb`
This is the main notebook. It covers the full pipeline from start to finish:

1. Data exploration
2. Model definition
3. Prediction
4. Error calculation

### `experiments.ipynb`
This notebook holds the exploratory side of the project, including:

- Testing different feature engineering approaches
- Parameter testing

Results from these experiments are kept separate so that the main notebook stays clean.

## Dataset

`Housing.csv` is the main dataset used for training and evaluation. It contains 545 entries and 13 columns describing house features and their prices.

## Model

`model.py` contains the `LinearRegression` model used by the notebooks.

## Setup

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd <repository-folder>
   ```

2. Create a virtual environment:
   ```bash
   python -m venv venv
   ```

3. Activate the virtual environment:
   - macOS / Linux:
     ```bash
     source venv/bin/activate
     ```

4. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```

5. Launch Jupyter and open the notebooks:
   ```bash
   jupyter lab
   ```
