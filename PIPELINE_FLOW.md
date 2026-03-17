# Manufacturing Data Pipeline — Flow

A simple modular data pipeline that cleans and transforms manufacturing data.

---

## Pipeline Architecture

```
main.py
   │
   ▼
pipeline/runner.py
   │
   ▼
cleaning/cleaning.py
   │
   ▼
transformations/transform.py
```

---

## Execution Flow

### 1. `main.py`

Entry point of the pipeline.

Run the pipeline using:

```bash
python main.py
```

---

### 2. `pipeline/runner.py`

Pipeline orchestrator.

Responsible for:

* Loading the raw dataset
* Calling the cleaning stage
* Calling the transformation stage
* Managing pipeline execution order

---

### 3. `cleaning/cleaning.py`

Handles data preprocessing.

Operations include:

* Removing duplicates
* Validating records
* Standardizing formats
* Handling missing values

Output file:

```
data/cleaned_manufacturing_data.csv
```

---

### 4. `transformations/transform.py`

Performs analytical transformations.

Tasks include:

* KPI calculations
* Aggregations
* Pareto chart generation

Output files:

```
data/transformed_manufacturing_data.csv
transformations/pareto_chart.png
```

---

## Project Structure

```
manufacturing_data_pipeline/
│
├── main.py
├── pipeline/
│   └── runner.py
│
├── cleaning/
│   ├── cleaning.py
│   └── validation.py
│
├── transformations/
│   ├── transform.py
│   └── pareto_chart.png
│
├── data/
│   ├── raw_manufacturing_data_final_distribution.csv
│   ├── cleaned_manufacturing_data.csv
│   └── transformed_manufacturing_data.csv
│
├── Notebook/
├── output/
├── requirements.txt
└── README.md
```

---

## Summary

Pipeline execution order:

```
main.py → runner.py → cleaning.py → transform.py
```

Each stage processes the data and saves its output before passing it to the next stage.
  