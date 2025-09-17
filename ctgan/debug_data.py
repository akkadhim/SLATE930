import numpy as np

def debug_transformed_data(data, discrete_columns, continuous_columns, output_info_list):
    """
    Print summary statistics of transformed CTGAN data.
    
    Args:
        data (np.ndarray): Transformed dataset (rows x columns).
        output_info_list (list): From DataTransformer, describes each column.
    """
    n_rows, n_cols = data.shape
    print()
            
    print("=========================================================")
    print(f"Before Transformation data shape: {n_rows} rows x {discrete_columns + continuous_columns} cols")
    print(f"Included:")
    print(f"  Discrete columns: {discrete_columns}")
    print(f"  Continuous columns: {continuous_columns}")
    print("=========================================================")
    print("")
    print("=========================================================")
    print(f"After Transformation data shape: {n_rows} rows x {n_cols} cols")

    col_index = 0
    stats = []
    discrete_columns_count = 0
    continuous_columns_a_count = 0
    continuous_columns_b_count = 0

    for col_id, column_info in enumerate(output_info_list):
        isContinous = len(column_info) > 1
        for span_info in column_info:
            dim = span_info.dim
            col_slice = data[:, col_index:col_index + dim]

            if isContinous:
                if span_info.activation_fn == "tanh":
                    continuous_columns_a_count += dim
                    # α part (continuous scalar)
                    dtype = "α (float, continuous)"
                    sample_vals = col_slice[:8, 0]  # first few values for inspection
                elif span_info.activation_fn == "softmax":
                    continuous_columns_b_count += dim
                    # β part or categorical one-hot
                    dtype = "β / categorical (one-hot binary)"
                    # check how many ones
                    nonzero_counts = np.sum(col_slice == 1)
                    sample_vals = col_slice[:5]
                else:
                    dtype = f"Unknown ({span_info.activation_fn})"
                    sample_vals = col_slice[:5]
            else:
                discrete_columns_count += dim
                if span_info.activation_fn == "softmax":
                    dtype = "Discrete (one-hot binary)"
                    nonzero_counts = np.sum(col_slice == 1)
                    sample_vals = col_slice[:5]
                else:
                    dtype = f"Unknown ({span_info.activation_fn})"
                    sample_vals = col_slice[:5]

            stats.append({
                "col_id": col_id,
                "col_range": f"{col_index}-{col_index+dim-1}",
                "dim": dim,
                "type": dtype,
                "min": float(np.min(col_slice)),
                "max": float(np.max(col_slice)),
                "unique_vals": np.unique(col_slice).tolist()[:10],  # up to 10 unique
                "sample": sample_vals.tolist()
            })
            
            col_index += dim

    # Print summary table
    print(f"Included:")
    print(f"  Discrete columns: {discrete_columns_count}")
    print(f"  Continuous columns (α): {continuous_columns_a_count}")
    print(f"  Continuous columns (β): {continuous_columns_b_count}")
    print("=========================================================")
    print()
    print("=========================================================")
    print(f"Column summary:")
    print("----------------------------------------------------------")
    for s in stats:
        print(f"Column {s['col_id']}:")
        print(f"Cols {s['col_range']} ({s['dim']} dims): {s['type']}")
        print(f"  Min={s['min']:.4f}, Max={s['max']:.4f}, Unique={s['unique_vals']}")
        print(f"  Sample rows: {s['sample']}")
        print("----------------------------------------------------------")
        
    print("=========================================================")
    print(f"Finished checking {len(stats)} column spans.\n")
