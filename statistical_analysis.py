import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from scipy import stats
from scipy.stats import ttest_ind,ttest_rel,t

import os
os.makedirs("visualizations", exist_ok=True)

customer_df = pd.read_csv("customer_churn.csv")
sales_df = pd.read_csv("sales_data.csv")

print("\nCustomer Dataset Shape")
print(customer_df.shape)
print("\nSales Dataset Shape")
print(sales_df.shape)

print("\nCustomer Dataset Information")
customer_df.info()

print("\n")

print("Sales Dataset Information")
sales_df.info()

print("\nCustomer Missing Values")
print(customer_df.isnull().sum())
print("\nSales Missing Values")
print(sales_df.isnull().sum())

print("\nDuplicate Rows")
print(customer_df.duplicated().sum())
print(sales_df.duplicated().sum())
customer_df.drop_duplicates(inplace=True)
sales_df.drop_duplicates(inplace=True)

common_columns = list(set(customer_df.columns).intersection(set(sales_df.columns)))

print("\nCommon Columns")

print(common_columns)

business_df= pd.merge(sales_df,customer_df,on="Customer_ID",how="outer")

print("\nMerged Dataset Shape")
print(business_df.shape)

# Save Business Dataset

business_df.to_csv("business_data.csv", index=False)
print("\nBusiness Dataset Saved Successfully")

# Dataset Preview

print("\nBusiness Dataset")
print(business_df.head())

# Data Types

print("\nData Types")
print(business_df.dtypes)

# Summary Statistics

print("\nSummary Statistics")
print(business_df.describe(include="all"))

# Numerical Columns

numerical_columns = business_df.select_dtypes(include=np.number).columns
print("\nNumerical Columns")
print(numerical_columns)

# Categorical Columns

categorical_columns = business_df.select_dtypes(include="object").columns
print("\nCategorical Columns")
print(categorical_columns)

# Descriptive Statistics

statistics = pd.DataFrame(index=numerical_columns)

statistics["Count"] = business_df[numerical_columns].count()
statistics["Mean"] = business_df[numerical_columns].mean()
statistics["Median"] = business_df[numerical_columns].median()
statistics["Mode"] = business_df[numerical_columns].mode().iloc[0]
statistics["Minimum"] = business_df[numerical_columns].min()
statistics["Maximum"] = business_df[numerical_columns].max()
statistics["Range"] = (
    business_df[numerical_columns].max()
    -
    business_df[numerical_columns].min()
)
statistics["Variance"] = business_df[numerical_columns].var()
statistics["Standard Deviation"] = business_df[numerical_columns].std()
statistics["25%"] = business_df[numerical_columns].quantile(0.25)
statistics["50%"] = business_df[numerical_columns].quantile(0.50)
statistics["75%"] = business_df[numerical_columns].quantile(0.75)

print("\nDescriptive Statistics")

print(statistics)

# Save Statistics

statistics.to_csv("descriptive_statistics.csv")

print("\nDescriptive Statistics Saved")

# Business Data Overview

print("\nBusiness Dataset Shape")

print(business_df.shape)

print("\nNumber of Rows")

print(len(business_df))

print("\nNumber of Columns")

print(len(business_df.columns))

print("\nTotal Missing Values")

print(business_df.isnull().sum().sum())

# Histogram with KDE

for column in numerical_columns:

    plt.figure(figsize=(8,5))

    sns.histplot(
        business_df[column],
        bins=30,
        kde=True,
        color="steelblue"
    )

    plt.title(f"Histogram of {column}")
    plt.xlabel(column)
    plt.ylabel("Frequency")

    plt.tight_layout()

    plt.savefig(f"visualizations/{column}_histogram.png")
    
    plt.show()

# Box Plot

for column in numerical_columns:

    plt.figure(figsize=(8,4))

    sns.boxplot(
        x=business_df[column],
        color="orange"
    )

    plt.title(f"Box Plot - {column}")

    plt.tight_layout()

    plt.savefig(f"visualizations/{column}_boxplot.png")

    plt.show()

# Correlation Preview

corr_matrix = business_df[
    numerical_columns
].corr()

print("\nCorrelation Matrix")

print(corr_matrix)

print("HYPOTHESIS TESTING")
# Select Numerical Columns

print("\nNumerical Columns")
print(numerical_columns)

print("HYPOTHESIS TEST 1 : INDEPENDENT T-TEST")
group_column = None

for col in business_df.columns:

    if business_df[col].dtype == "object":

        if business_df[col].nunique() == 2:

            group_column = col

            break

if group_column is not None:

    print("Grouping Column :", group_column)

    groups = business_df[group_column].unique()

    group1 = business_df[
        business_df[group_column] == groups[0]
    ][numerical_columns[0]]

    group2 = business_df[
        business_df[group_column] == groups[1]
    ][numerical_columns[0]]

    t_stat, p_value = ttest_ind(
        group1,
        group2,
        equal_var=False
    )

    print("T Statistic :", t_stat)

    print("P Value :", p_value)

    if p_value < 0.05:

        print("Reject Null Hypothesis")

    else:

        print("Fail to Reject Null Hypothesis")

else:
    print("No Binary Categorical Column Found")

# Hypothesis Test 2
# Paired T-Test

print("HYPOTHESIS TEST 2 : PAIRED T-TEST")

if len(numerical_columns) >= 2:

    sample_size = min(
        len(business_df[numerical_columns[0]]),
        len(business_df[numerical_columns[1]])
    )

    sample1 = business_df[
        numerical_columns[0]
    ].iloc[:sample_size]

    sample2 = business_df[
        numerical_columns[1]
    ].iloc[:sample_size]

    t_stat, p_value = ttest_rel(
        sample1,
        sample2
    )

    print("Variable 1 :", numerical_columns[0])

    print("Variable 2 :", numerical_columns[1])

    print("T Statistic :", t_stat)

    print("P Value :", p_value)

    if p_value < 0.05:

        print("Reject Null Hypothesis")

    else:

        print("Fail to Reject Null Hypothesis")

else:

    print("Not Enough Numerical Columns")

# Hypothesis Test 3
# One Way ANOVA

print("HYPOTHESIS TEST 3 : ONE WAY ANOVA")

anova_column = None

for col in business_df.columns:

    if business_df[col].dtype == "object":

        if business_df[col].nunique() >= 3:

            anova_column = col

            break

if anova_column is not None:

    print("Grouping Column :", anova_column)

    groups = []

    for value in business_df[anova_column].unique():

        groups.append(

            business_df[
                business_df[anova_column] == value
            ][numerical_columns[0]]

        )

    f_stat, p_value = f_oneway(*groups)

    print("F Statistic :", f_stat)

    print("P Value :", p_value)

    if p_value < 0.05:

        print("Reject Null Hypothesis")

    else:

        print("Fail to Reject Null Hypothesis")

else:

    print("No Suitable Column Found")

# Save Results

results = []

if group_column is not None:

    results.append([
        "Independent T-Test",
        t_stat,
        p_value
    ])

results_df = pd.DataFrame(

    results,

    columns=[
        "Test",
        "Statistic",
        "P_Value"
    ]

)

results_df.to_csv(
    "hypothesis_test_results.csv",
    index=False
)

with open(
    "hypothesis_tests_results.txt",
    "w"
) as file:

    file.write(
        "STATISTICAL BUSINESS ANALYSIS\n\n"
    )

    file.write(
        "Hypothesis Testing Results\n\n"
    )

    file.write(
        results_df.to_string(index=False)
    )

print("\nHypothesis Test Results Saved")

print("95% CONFIDENCE INTERVAL")

confidence_results = []

confidence = 0.95

for column in numerical_columns:

    data = business_df[column].dropna()

    n = len(data)

    mean = np.mean(data)

    std = np.std(data, ddof=1)

    standard_error = std / np.sqrt(n)

    margin_error = t.ppf(
        (1 + confidence) / 2,
        df=n - 1
    ) * standard_error

    lower = mean - margin_error

    upper = mean + margin_error

    confidence_results.append([
        column,
        mean,
        lower,
        upper,
        margin_error
    ])

    print("\nColumn :", column)
    print("Mean :", round(mean,2))
    print("95% Confidence Interval :")
    print(round(lower,2), "to", round(upper,2))
    print("Margin of Error :", round(margin_error,2))

confidence_df = pd.DataFrame(

    confidence_results,

    columns=[
        "Column",
        "Mean",
        "Lower_CI",
        "Upper_CI",
        "Margin_of_Error"
    ]

)

confidence_df.to_csv(
    "confidence_intervals.csv",
    index=False
)

# CONFIDENCE INTERVAL PLOT
# ============================================================

plt.figure(figsize=(10,6))

plt.errorbar(

    confidence_df["Column"],

    confidence_df["Mean"],

    yerr=confidence_df["Margin_of_Error"],

    fmt='o',

    capsize=5

)

plt.xticks(rotation=45)

plt.title("95% Confidence Intervals")

plt.tight_layout()

plt.savefig(
    "visualizations/confidence_intervals.png"
)

plt.show()