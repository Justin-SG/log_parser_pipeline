import os
import re
from glob import glob
import pandas as pd
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from LogTemplateMatcher import LogTemplateMatcher


def get_dataset_files(root_folder):
    """
    Returns a list of tuples (dataset_name, log_file_path, template_csv_path)
    for datasets found in the root folder.
    """
    dataset_files = []

    # Look for all .log files in the structure
    log_files = glob(os.path.join(root_folder, '*', '*.log_structured_corrected.csv'))

    for log_file in log_files:
        dataset_name = os.path.basename(log_file).replace('.log_structured_corrected.csv', '')
        dataset_folder = os.path.dirname(log_file)
        template_csv = os.path.join(dataset_folder, f'{dataset_name}.log_templates_corrected.csv')

        # Check if the corresponding template file exists
        if os.path.isfile(template_csv):
            dataset_files.append((dataset_name, log_file, template_csv))
        else:
            print(f"Warning: Template CSV not found for {dataset_name}")

    return dataset_files


def process_logs_and_templates(root_folder):
    """
    Reads and returns a list of (dataset_name, log_lines, template_df)
    """
    results = []
    dataset_files = get_dataset_files(root_folder)

    for dataset_name, log_path, template_path in dataset_files:
        log_lines = pd.read_csv(log_path)
        template_df = pd.read_csv(template_path)

        results.append((dataset_name, log_lines, template_df))

    return results


# Example usage
root = 'TODO/master/test_code/master/2k_dataset'
datasets = process_logs_and_templates(root)

# For demonstration

for name, logs, templates in datasets:
    print(f"\nDataset: {name}")
    print("")
    print(f"Log lines sample:\n{logs.head(2)}")
    print("")
    print(f"Template sample:\n{templates[:5]}")
    print("")    
    print("")

    matcher = LogTemplateMatcher(templates["EventTemplate"].tolist())

    mismatch_examples = {}  # {(expected, predicted): example_log_line}
    all_matched = True

    for _, log_line in logs.iterrows():
        found_template = matcher.match(log_line["Content"])
        
        template_row = templates[templates["EventId"] == log_line["EventId"]]
        
        expected_template = template_row["EventTemplate"].values[0]
        
        if expected_template != found_template:
            key = (expected_template, found_template)
            if key not in mismatch_examples:
                mismatch_examples[key] = log_line["Content"]  # store first example
            all_matched = False
            print(f"{log_line['Content']} => {log_line['EventTemplate']}")

    if all_matched:
        print("All logs matched!")
    else:
        print("Mismatches found:")
        for (expected, actual), example in mismatch_examples.items():
            print(f"Example log: {example}")
            print(f"Expected:    {expected}")
            print(f"Actual:      {actual}")
            print("---")

    print("\n\n")

