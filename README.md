## Financial Product Recommendation System (Spark ALS)

This project builds a **financial product recommendation engine** using **Apache Spark’s ALS (Alternating Least Squares)** collaborative filtering algorithm.  
It is designed for a banking / fintech context where users interact with different products such as credit cards, loans, deposits, and mutual funds.  

The core implementation currently lives in the notebook `financial_product_recommendations.ipynb`, which trains and evaluates an ALS model on a synthetic transaction dataset and generates top‑N personalized product recommendations.

---

### Project Overview

- **Objective**: Recommend the most relevant financial products to each customer based on their historical interactions.
- **Technique**: Matrix factorization with **Spark MLlib ALS**, treating user–product interactions as explicit ratings.
- **Scale**: The dataset contains roughly **1 million user–product interaction records**, making Spark a good fit for scalable training and evaluation.

---

### Data

- **Source file**: `transactions (1).csv`
- **Schema**:
  - **User**: string identifier for the customer.
  - **Product**: string identifier for the financial product.
  - **Interaction**: numeric strength of interaction (e.g., number of clicks, applications, or a proxy rating).
  - **ProductName**: human–readable product name (e.g., *Travel Rewards Credit Card*, *Fixed Deposit*).

The notebook:

- Loads the CSV into a Spark DataFrame with an explicit schema.
- Drops rows with nulls in critical columns.
- Uses `StringIndexer` to map `User` and `Product` into numeric IDs required by ALS.
- Renames and casts columns into the standard `(userId, productId, rating)` format for Spark recommenders.

---

### Modeling Pipeline

1. **Data Preparation**
   - Casts indexed user and product IDs to integers.
   - Creates a `ratings_df` DataFrame with columns:
     - `userId`
     - `productId`
     - `rating` (renamed from `Interaction`)
   - Builds a `product_lookup` table mapping `productId` back to `ProductName` for readable recommendations.

2. **Train–Test Split**
   - Splits data into **80% training** and **20% test** using a fixed random seed for reproducibility.

3. **ALS Model & Hyperparameter Tuning**
   - Uses Spark’s `ALS` with:
     - `userCol="userId"`
     - `itemCol="productId"`
     - `ratingCol="rating"`
     - `nonnegative=True`
     - `implicitPrefs=False` (treating interactions as explicit ratings)
     - `coldStartStrategy="drop"` (drops NaN predictions during evaluation)
   - First runs a **minimal grid** to verify the flow.
   - Then runs a **full cross‑validation** using `CrossValidator` and `ParamGridBuilder`:
     - `rank` values: `[4, 10, 50]`
     - `regParam` values: `[0.001, 0.01, 0.1]`
     - `numFolds = 3`
   - Evaluation metric: **RMSE** via `RegressionEvaluator`.
   - Tracks average RMSE for each hyperparameter combination and visualizes RMSE vs. rank for each `regParam` using `matplotlib`.

4. **Model Selection & Evaluation**
   - Selects the best model from cross‑validation.
   - Reports best hyperparameters (e.g., `rank` and `regParam`).
   - Evaluates the best model on the held‑out test set, reporting **Test RMSE** (≈ **1.30** in the current run).

5. **Recommendation Generation**
   - Uses `best_model.recommendForAllUsers(3)` to generate **top‑3 product recommendations per user**.
   - Explodes the recommendation list so each row is one recommended product per user.
   - Joins back with `product_lookup` to attach `ProductName`.
   - Saves the final recommendations (user, product name, predicted rating) to:
     - `recommendations.csv` (a single consolidated CSV in this repository).

---

### Files in This Repository

- **`financial_product_recommendations.ipynb`**  
  Main notebook that:
  - Loads and preprocesses the data.
  - Trains and tunes the ALS model with cross‑validation.
  - Evaluates performance.
  - Generates and (optionally) saves recommendations.

- **`transactions (1).csv`**  
  Large synthetic dataset of user–product interactions used to train the recommender.

- **`recommendations.csv`**  
  Flattened output of top‑N recommendations: one row per `(userId, ProductName, predicted_rating)`.

- **`requirements.txt`**  
  Minimal Python dependencies required to run the notebook locally.

- **`.gitignore`**  
  Ignores typical Python artifacts, notebook checkpoints, virtual environments, and large Spark export directories.

---

### Environment & Dependencies

The project is designed to run on:

- **Google Colab** (recommended for quick experimentation; comes with Spark support).  
- A local environment with:
  - Python 3.9+ (recommended)
  - Java (for Spark)
  - Apache Spark via `pyspark`

Install Python dependencies with:

```bash
pip install -r requirements.txt
```

Key Python libraries:

- `pyspark` – Spark engine and MLlib for ALS & cross‑validation.
- `matplotlib` – Visualizing RMSE across hyperparameters.

---

### How to Run the Notebook Locally

1. **Clone or download the repo**
   - Place the project folder where you want to work.

2. **Create and activate a virtual environment (optional but recommended)**

   ```bash
   python -m venv .venv
   source .venv/Scripts/activate  # Windows PowerShell
   # or: source .venv/bin/activate  # macOS / Linux
   ```

3. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

4. **Launch Jupyter or VS Code**
   - Open `financial_product_recommendations.ipynb`.

5. **Ensure data is accessible**
   - Confirm that `transactions (1).csv` sits in the **same folder** as the notebook (as in this repo).
   - The notebook contains logic to use this local path when available; otherwise it can fall back to Google Drive when run in Colab.

6. **Run all cells**
   - This will:
     - Start a Spark session.
     - Load and preprocess data.
     - Perform hyperparameter tuning.
     - Evaluate the model.
     - Generate and display example recommendations.
     - Optionally write recommendations out to CSV.

---

### Running in Google Colab

1. Upload the notebook to Colab.
2. Upload `transactions (1).csv` to your Colab workspace **or** keep it in your Google Drive and adjust the configured path if needed.
3. Run cells in order.  
   - The notebook contains logic to attempt a local file first, then mount Google Drive (via `google.colab`) as a fallback.

---

### Interpreting the Recommendations

Each recommended row has:

- **userId** – Internal integer ID for the user (derived from the original `User` column).
- **ProductName** – Human‑readable name of the financial product.
- **predicted_rating** – Model’s estimate of how strongly the user will interact with / like this product.

These can be used to:

- Power **personalized product carousels** on a banking app.
- Generate **cross‑sell / up‑sell suggestions** for relationship managers.
- Support **campaign targeting**, e.g., recommending high‑yield deposits or mutual funds to users who show strong affinity.

---

### Possible Extensions

- Add **implicit feedback** modeling (e.g., clicks, page views) by setting `implicitPrefs=True`.
- Introduce **time‑aware** recommendations (recent interactions weighted more heavily).
- Add **business rules / constraints**, such as excluding products a user already owns or applying risk / suitability filters.
- Deploy as an **API** (e.g., using Flask or FastAPI) to serve real‑time recommendations.

---

### License

This repository is currently licensed under the **MIT License** (see `LICENSE`), which allows reuse with minimal restrictions.  
If you need a different license for coursework or corporate use, feel free to update the license file accordingly.


