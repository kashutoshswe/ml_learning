import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('kc_house_data.csv')

# Show all rows/columns
pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)

# Prevent wrapping/truncation of long values
pd.set_option('display.width', None)
pd.set_option('display.max_colwidth', None)

# Disable scientific notation globally
pd.set_option('display.float_format', '{:.6f}'.format)

# # prints the head of the data and the 1st 5 columns of the data
# print(df.head())
#
# #prints the shape of the dataframe in the format rows * columns
# print(df.shape)
#
# #prints the datatypes of the fields involved
# print(df.dtypes)
#
# #prints the number of NA elements in the data set
# print(" <-- Total Count of the NA Elements -->")
# print(df.isna().sum())
#
# #prints the statistical values of the dataset
# print(" <-- Statistical Values -->")
# print(df.describe().transpose())

#Histogram to see the price distribution
# plt.figure(figsize=(10,8))
# graph_data = sns.histplot(x='price', data=df)
# plt.show()

#Visualize the floors for the house
# plt.figure()
# sns.histplot(df['floors'])
# plt.show()
#
# #Visualize the bathrooms for the house
# plt.figure(figsize = (12,5))
# sns.countplot(df['bathrooms'])
# plt.show()
#
# #visualize the bedrooms
# plt.figure(figsize = (7,5))
# sns.countplot(df['bedrooms'])
# plt.show()

# #Co relation between the variables through heatmap
# plt.figure(figsize = (14,8))
# # Select only numeric columns
# corr = df.select_dtypes(include=['float64', 'int64']).corr()
# sns.heatmap(corr, linewidths = 0.5, annot = True)
# plt.show()

#price correlation with other variables
corr = df.select_dtypes(include=['float64', 'int64']).corr()
price_correlation_with_others = corr["price"].sort_values(ascending = False)
print(price_correlation_with_others)