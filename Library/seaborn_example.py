'''
🎨 Seaborn
Statistical data visualization
What it does:

High-level interface for attractive statistical graphics
Built on matplotlib but much simpler syntax
Great default styles and color palettes

Advantages over Matplotlib:

Simpler syntax: Less code for complex plots
Statistical focus: Built-in statistical visualizations
Better defaults: Attractive plots out-of-the-box
DataFrame integration: Works directly with pandas DataFrames

Common Plot Types:

Distribution plots (histplots, kdeplot)
Categorical plots (boxplot, violinplot, barplot)
Regression plots (regplot, lmplot)
Matrix plots (heatmap, clustermap)
'''

import seaborn as sns

# Simple, beautiful plots
sns.scatterplot(data=df, x='age', y='income', hue='gender')
sns.boxplot(data=df, x='category', y='value')
sns.heatmap(correlation_matrix, annot=True)
sns.pairplot(df)                   # Pair-wise relationships

# Statistical plots
sns.regplot(x='x', y='y', data=df) # Regression plot
sns.violinplot(x='group', y='value', data=df)
sns.catplot(x='cat', y='val', data=df, kind='bar')
