
'''
📊 Pandas (Panel Data)
Data manipulation and analysis library
What it does:

Provides DataFrame and Series data structures
Data cleaning, transformation, and analysis
Reading/writing various file formats (CSV, Excel, JSON, SQL)

Core Data Structures:

Series: 1D labeled array (like a column)
DataFrame: 2D labeled data structure (like a spreadsheet)

Why it's essential:

Intuitive: Works like Excel but programmatically
Flexible: Handles missing data, different data types
Integration: Seamlessly works with other libraries
File I/O: Easy reading/writing of data files

Common Use Cases:

Data cleaning and preprocessing
Exploratory data analysis (EDA)
Data transformation and aggregation
Reading datasets from files
'''

import pandas as pd

# Create DataFrame
df = pd.DataFrame({
    'Name': ['Alice', 'Bob', 'Charlie'],
    'Age': [25, 30, 35],
    'City': ['NYC', 'LA', 'Chicago']
})

# Data operations
df.head()                          # View first 5 rows
df.describe()                      # Statistical summary
df[df['Age'] > 25]                # Filtering
df.groupby('City').mean()          # Grouping operations
df.fillna(0)
