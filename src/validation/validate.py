import sys
from pathlib import Path
import pandas as pd
import great_expectations as gx

# Set up project paths
project_root = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(project_root))
from src.validation.expectations import get_expectations

def main():
    processed_data_path = project_root / "data" / "processed" / "load_clean.parquet"
    
    if not processed_data_path.exists():
        print(f"Error: Data file not found at {processed_data_path}")
        sys.exit(1)

    # Load data
    df = pd.read_parquet(processed_data_path)
    
    # Attach rules 
    context = gx.get_context(mode="ephemeral")
    data_source = context.data_sources.add_pandas("pandas")
    data_asset = data_source.add_dataframe_asset("rte_load")
    batch_definition = data_asset.add_batch_definition_whole_dataframe("my_batch")
    
    suite = context.suites.add(gx.ExpectationSuite(name="rte_suite"))
    for exp in get_expectations():
        suite.add_expectation(exp)
        
    validation_definition = context.validation_definitions.add(
        gx.ValidationDefinition(name="rte_val_def", data=batch_definition, suite=suite)
    )
    
    # Validate
    print("Running validation...")
    results = validation_definition.run(batch_parameters={"dataframe": df})
    
    # Check results
    if not results.success:
        print("Validation Failed! Details:")
        for result in results.results:
            if not result.success:
                rule = result.expectation_config.type
                print(f" - Failed Rule: {rule}")
        sys.exit(1)

    print("Validation Succeeded! All checks passed.")
    sys.exit(0)

if __name__ == "__main__":
    main()
