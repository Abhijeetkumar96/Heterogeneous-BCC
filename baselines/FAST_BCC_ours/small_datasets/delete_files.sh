#!/bin/bash

# Navigate to the directory containing the files
cd txt

# Loop through all .txt files in the current directory
for file in *.txt; do
  # Read the first line of the file
  first_line=$(head -n 1 "$file")
  
  # Check if the first line is "0 0"
  if [ "$first_line" == "0 0" ]; then
    # Delete the file if the condition is met
    echo "Deleting $file..."
    rm "$file"
  else
    echo "$file does not start with '0 0' and will not be deleted."
  fi
done

echo "Process completed."
