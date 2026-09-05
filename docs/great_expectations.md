# Great Expectations (GX): Complete Guide

**Great Expectations (GX)** is a popular Python library designed to help you validate, document, and profile your data. 

Think of it as **an alarm system for your machine learning pipeline**. 

When building AI models, a silent data failure—such as a broken sensor sending empty values, a column name changing unexpectedly, or negative electricity loads appearing—can cause your model to produce terrible predictions without throwing any Python errors. Great Expectations prevents this by halting the pipeline the moment the data looks "wrong."

---

## 1. Why do we need this in MLOps?

In traditional software engineering, you write "unit tests" to ensure your code works.
In MLOps, your code might work perfectly, but if the **data** fed into the code is garbage, the model's output will be garbage.

Great Expectations provides **Data Unit Tests**. We define strict boundaries for our data. If the daily data pull violates those boundaries, Great Expectations throws a literal "Red Light," crashes the pipeline, and prevents the bad data from ever reaching the model training script.

---

## 2. Core Concepts (The V1 Architecture)

Great Expectations recently released their **V1 API**, which is heavily optimized for robust engineering pipelines. It breaks data validation into a strict hierarchy:

### Concept A: The Data Context (The Engine)
The **Context** is the brain of the operation. It keeps track of where your data is and what rules to run.
> **Ephemeral Contexts:** In massive corporate setups, the Context is a giant folder of configuration files. For our lightweight pipeline, we use an *Ephemeral Data Context*. This means the brain is spun up purely in computer memory (`gx.get_context(mode="ephemeral")`) and vanishes when the script finishes. It is fast, clean, and requires no messy config files!

### Concept B: The Data Source
You cannot just hand a raw Pandas dataframe to GX. You must officially attach it to the Engine as a **Data Source**. This strictly separates the "Data" from the "Engine."

### Concept C: Expectations & Suites (The Rules)
An **Expectation** is a single, declarative rule (e.g., "The load must be between 20,000 and 100,000 MW"). 
Instead of running rules one by one, you bundle them into an **Expectation Suite** (a bucket of rules).

### Concept D: Validation Definitions (The Execution)
You have a Data Source, and you have an Expectation Suite. A **Validation Definition** is the glue that brings them together. When you call `.run()` on a Validation Definition, Great Expectations scans the data row-by-row and checks it against the suite.

---

## 3. Real-World Example: House Prices

Let's imagine we are building a model to predict the price of houses. We get a fresh Parquet file every day, and we want to validate it before running our model.

### The Data (`houses.parquet`)
| house_id | price | bedrooms |
| :--- | :--- | :--- |
| 101 | 350000 | 3 |
| 102 | 420000 | 4 |
| 103 | -5000 | 2 |

*Wait, house 103 has a negative price! This is terrible data.*

### The Validation Script (`validate_houses.py`)

Here is exactly how the V1 API catches this error:

```python
import pandas as pd
import great_expectations as gx
import great_expectations.expectations as gxe

# 1. Load Data
df = pd.read_parquet("houses.parquet")

# 2. Setup V1 Engine & Attach Data
context = gx.get_context(mode="ephemeral")
data_asset = context.data_sources.add_pandas("pandas").add_dataframe_asset("houses")
batch_definition = data_asset.add_batch_definition_whole_dataframe("my_batch")

# 3. Create the Rules Bucket (Suite)
suite = context.suites.add(gx.ExpectationSuite(name="house_suite"))

# Rule A: The house_id must be unique
suite.add_expectation(gxe.ExpectColumnValuesToBeUnique(column="house_id"))

# Rule B: Price must never be negative
suite.add_expectation(gxe.ExpectColumnValuesToBeBetween(column="price", min_value=0, max_value=10000000))

# 4. Bind Data & Rules Together and RUN
val_def = context.validation_definitions.add(
    gx.ValidationDefinition(name="val_def", data=batch_definition, suite=suite)
)
results = val_def.run(batch_parameters={"dataframe": df})

# 5. Act on Results
if results.success:
    print("Data looks perfectly clean! Proceeding to train the model...")
else:
    print("CRITICAL ERROR: Bad data detected! Stopping pipeline.")
    for result in results.results:
        if not result.success:
            print(f"Failed Rule: {result.expectation_config.type}")
    exit(1)
```

### What Happens?
When we run this script, Great Expectations scans the data:
- Checks Rule A: All `house_id`s are unique. (Passes ✅)
- Checks Rule B: Looks at the price column and immediately flags row 103 because `-5000` breaks the `min_value=0` boundary. (Fails ❌)

The script outputs:
```text
CRITICAL ERROR: Bad data detected! Stopping pipeline.
Failed Rule: expect_column_values_to_be_between
```
The script crashes (Exit code 1). By catching this *before* it reached the model, we saved our machine learning pipeline from attempting to learn how to predict negative house prices!
