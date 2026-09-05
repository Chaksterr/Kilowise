import great_expectations.expectations as gxe

def get_expectations():
    """Returns a list of Great Expectations rules for the dataset."""
    return [
        # Check Timestamp
        gxe.ExpectColumnValuesToNotBeNull(column="datetime"),
        gxe.ExpectColumnValuesToBeUnique(column="datetime"),
        
        # Check Load 
        gxe.ExpectColumnValuesToNotBeNull(column="load_mw"),
        gxe.ExpectColumnValuesToBeBetween(column="load_mw", min_value=20000, max_value=100000)
    ]
