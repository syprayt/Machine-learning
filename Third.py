import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import math
import random as rnd

#Task 1

fuel = pd.read_csv("fuel.csv", low_memory=False)

print("First 5 rows:")
print(fuel.head())

pd.options.display.max_columns = 500

print("\nFirst 10 rows:")
print(fuel.head(10))

print("\nDataset shape (rows, columns):")
print(fuel.shape)
print(f"Number of columns: {fuel.shape[1]}")

print("\nLast 5 rows:")
print(fuel.tail())

cols = [
    'Vehicle ID', 'Year', 'Make', 'Model',
    'Class', 'Fuel Type', 'Combined MPG (FT1)'
]

fuel = pd.read_csv("fuel.csv", usecols=cols, low_memory=False)

print("\nSubset data (default index):")
print(fuel.head())
print("\nIndex info:")
print(fuel.index)

fuel = pd.read_csv(
    "fuel.csv",
    usecols=cols,
    index_col='Vehicle ID',
    low_memory=False
)

print("\nSubset data with 'Vehicle ID' as index:")
print(fuel.head())
print("\nNew index info:")
print(fuel.index)

#Task2

fuel = pd.read_csv(
    "fuel.csv",
    index_col='Vehicle ID',
    low_memory=False
)

print("First 5 rows:")
print(fuel.head())

print("Full dataset info:")
fuel.info()

print("\nData types:")
print(fuel.dtypes)

print("\nNumber of columns per data type:")
print(fuel.dtypes.value_counts())

print("\nTop 10 car manufacturers:")
print(fuel['Make'].value_counts().head(10))

print("\nIndex info:")
print(fuel.index)

print("\nColumns info:")
print(fuel.columns)

print("\nValues info:")
print(fuel.values)

print("\nAxes info:")
print(fuel.axes)

print("\nShape of DataFrame:")
print(fuel.shape)
print(f"Number of rows: {fuel.shape[0]}")
print(f"Number of columns: {fuel.shape[1]}")

print("\nCount method (non-null values per column):")
print(fuel.count())

print("\nLength of DataFrame (number of rows):")
print(len(fuel))

#Task 3

cols = [
    'Vehicle ID', 'Year', 'Make', 'Model',
    'Class', 'Fuel Type', 'Combined MPG (FT1)'
]

fuel = pd.read_csv(
    "fuel.csv",
    usecols=cols,
    index_col='Vehicle ID',
    low_memory=False
)

print("First rows of DataFrame:")
print(fuel.head())

print("\nMake column (Series):")
print(fuel['Make'].head())

print("\nTop 5 manufacturers:")
print(fuel['Make'].value_counts().head(5))

print("\nFull row for Vehicle ID 18735:")
print(fuel.loc[18735])

print("\nCombined MPG for Vehicle ID 1873:")
print(fuel.loc[1873, 'Combined MPG (FT1)'])

max_mpg = fuel['Combined MPG (FT1)'].max()
print("\nMaximum MPG:")
print(max_mpg)

max_idx = fuel['Combined MPG (FT1)'].idxmax()
print("\nVehicle ID with highest MPG:")
print(max_idx)

print("\nFull details of that vehicle:")
print(fuel.loc[max_idx])

print("\nFull details (single command):")
print(fuel.loc[fuel['Combined MPG (FT1)'].idxmax()])

shortFuel = fuel[['Make', 'Model']]

print("\nshortFuel DataFrame:")
print(shortFuel.head())

#Task 4

cols = [
    'Vehicle ID', 'Year', 'Make', 'Model',
    'Class', 'Fuel Type', 'Combined MPG (FT1)'
]

fuel = pd.read_csv(
    "fuel.csv",
    usecols=cols,
    low_memory=False
)

print(fuel.head())

print(fuel['Combined MPG (FT1)'].head())

fuel['Combined KPL'] = fuel['Combined MPG (FT1)'] * 1.609 / 3.78

print(fuel.head())

fuel.insert(5, 'liters per km', 100 / fuel['Combined KPL'])

print(fuel.head())

fuel.drop('Combined MPG (FT1)', axis=1, inplace=True)

print(fuel.head())

del fuel['Combined KPL']

print(fuel.head())

#Task 5

cols = ['Vehicle ID', 'Year', 'Make', 'Model', 'Class', 'Fuel Type', 'Combined MPG (FT1)']

fuel = pd.read_csv('fuel.csv',
    usecols= cols,
    index_col='Vehicle ID',
    low_memory=False
)

print(fuel.head())

fuel.loc[27705, 'Class'] = np.nan
fuel.loc[26561, 'Class'] = np.nan
fuel.loc[27550, 'Fuel Type'] = np.nan

print(fuel.head())

fuel.dropna()

fuel.dropna(axis=1)

print("\nAfter non-inplace cleaning (original still unchanged):")
print(fuel.head())

fuel.dropna(subset=['Class'], inplace=True)

print("\nAfter inplace removal of NaN in 'Class':")
print(fuel.head())

#Task 6

cols = ['Vehicle ID', 'Year', 'Make', 'Model', 'Class', 'Fuel Type', 'Combined MPG (FT1)']

fuel = pd.read_csv(
    'fuel.csv',
    usecols=cols,
    index_col='Vehicle ID',
    low_memory=False
)


print(fuel.head())

fuel.loc[27705, 'Class'] = np.nan
fuel.loc[26561, 'Class'] = np.nan
fuel.loc[27550, 'Fuel Type'] = np.nan
fuel.loc[27705, 'Combined MPG (FT1)'] = np.nan
fuel.loc[27681, 'Combined MPG (FT1)'] = np.nan

print(fuel.head())

fuel_all_filled = fuel.fillna(-1)
print("\nAll NaNs replaced with -1:")
print(fuel_all_filled.head())

replaceRules = {
    'Class': '---',
    'Fuel Type': '---',
    'Combined MPG (FT1)': -1
}

fuel_rules_filled = fuel.fillna(replaceRules)
print("\nAfter applying column-specific rules:")
print(fuel_rules_filled.head())

avgMPG = fuel['Combined MPG (FT1)'].mean()
print("\nAverage MPG:", avgMPG)

fuel_step8 = fuel.copy()
fuel_step8['Class'] = fuel_step8['Class'].fillna('?')
fuel_step8['Fuel Type'] = fuel_step8['Fuel Type'].fillna('?')
fuel_step8['Combined MPG (FT1)'] = fuel_step8['Combined MPG (FT1)'].fillna(avgMPG)

print("\nAfter column-wise filling:")
print(fuel_step8.head())

fuel.loc[27705, 'Class'] = np.nan
fuel.loc[26561, 'Class'] = np.nan
fuel.loc[27550, 'Fuel Type'] = np.nan
fuel.loc[27705, 'Combined MPG (FT1)'] = np.nan
fuel.loc[27681, 'Combined MPG (FT1)'] = np.nan

fuel['Combined MPG (FT1)'] = fuel['Combined MPG (FT1)'].ffill()

print("\nAfter forward fill:")
print(fuel.head())

#Task 7

cols = ['Vehicle ID', 'Year', 'Make', 'Model', 'Class', 'Fuel Type', 'Combined MPG (FT1)']

fuel = pd.read_csv(
    'fuel.csv',
    usecols=cols,
    index_col='Vehicle ID',
    low_memory=False
)

print(fuel.head())

fuel.loc[27681, 'Combined MPG (FT1)'] = np.nan

print(fuel.head())

print("\nSort by Make and Model (asc):")
print(fuel.sort_values(by=['Make', 'Model']).head())

print("\nSort by Combined MPG (desc):")
print(fuel.sort_values(by='Combined MPG (FT1)', ascending=False).head())

print("\nSort by Make asc, MPG desc:")
print(fuel.sort_values(by=['Make', 'Combined MPG (FT1)'], ascending=[True, False]).head())

print("\nSort MPG ascending (NaNs first):")
print(fuel.sort_values(by='Combined MPG (FT1)', ascending=True).head())

fuel.sort_values(by='Combined MPG (FT1)', ascending=True, inplace=True)

print("\nAfter inplace sort:")
print(fuel.head())

print("\nSort by index:")
fuel.sort_index(inplace=False)
print(fuel.head())

#Task 8

cols = ['Vehicle ID', 'Year', 'Make', 'Model', 'Class', 'Fuel Type', 'Combined MPG (FT1)']

fuel = pd.read_csv(
    'fuel.csv',
    usecols=cols,
    index_col='Vehicle ID',
    low_memory=False
)

print(fuel.head())

print("\nInitial info:")
fuel.info(memory_usage='deep')

initial_memory = fuel.memory_usage(deep=True).sum()

fuel['Year'] = fuel['Year'].astype(int)

print("\nAfter converting Year to int:")
fuel.info(memory_usage='deep')

print("\nMake value counts:")
print(fuel['Make'].value_counts())

fuel['Make'] = fuel['Make'].astype('category')

print("\nAfter converting Make to category:")
fuel.info(memory_usage='deep')

for col in ['Model', 'Class', 'Fuel Type']:
    print(f"\nValue counts for {col}:")
    print(fuel[col].value_counts())

    fuel[col] = fuel[col].astype('category')

    print(f"\nAfter converting {col} to category:")
    fuel.info(memory_usage='deep')

fuel['Combined MPG (FT1)'] = fuel['Combined MPG (FT1)'].astype(float)

print("\nAfter converting MPG to float:")
fuel.info(memory_usage='deep')

final_memory = fuel.memory_usage(deep=True).sum()

print("\nMemory usage comparison:")
print(f"Before optimization: {initial_memory} bytes")
print(f"After optimization:  {final_memory} bytes")
print(f"Reduction: {initial_memory - final_memory} bytes")
print(f"Percentage reduction: {((initial_memory - final_memory) / initial_memory) * 100:.2f}%")

#Task 9

cols = ['Rank', 'Title', 'Employees', 'Profits', 'Assets']

fortune = pd.read_csv(
    'Fortune_500_2017.csv',
    usecols=cols,
    index_col='Rank'
)

print(fortune.head())

rank_by_employees = fortune['Employees'].rank(ascending=False, method='min')

print("\nRanking by Employees:")
print(rank_by_employees.head())

fortune['RankByEmployee'] = rank_by_employees

rank_by_profits = fortune['Profits'].rank(ascending=False, method='min')

print("\nRanking by Profits:")
print(rank_by_profits.head())

fortune['RankByProfits'] = rank_by_profits

print("\nTop 3 companies by Assets:")
print(fortune.nlargest(3, 'Assets'))

print("\nBottom 3 companies by Assets:")
print(fortune.nsmallest(3, 'Assets'))

#Task 10

cols = ['Rank', 'Title', 'Employees', 'Profits', 'Assets']

fortune = pd.read_csv(
    'Fortune_500_2017.csv',
    usecols=cols,
    index_col='Rank'
)

emp_rank = fortune['Employees'].rank(ascending=False, method='min')
print(emp_rank.head())

fortune['RankByEmployee'] = emp_rank

profit_rank = fortune['Profits'].rank(ascending=False, method='min')
print("\nProfit ranking (head):")
print(profit_rank.head())

fortune['RankByProfits'] = profit_rank

isEmployeesRankFirst10 = fortune['RankByEmployee'] <= 10

isProfitRankFirst10 = fortune['RankByProfits'] <= 10

top_both = fortune[isEmployeesRankFirst10 & isProfitRankFirst10]

print("\nTop 10 by employees AND profits:")
print(top_both)

isEmployeesRankMore400 = fortune['RankByEmployee'] >= 400

bottom_emp_top_profit = fortune[isEmployeesRankMore400 & isProfitRankFirst10]

print("\nBottom 100 employees but top 10 profits:")
print(bottom_emp_top_profit)

#Task 11

animals = pd.read_csv(
    'sleep_time.csv',
    index_col='ID'
).fillna(0)

print(animals.head())

herbi = animals.where(animals['vore'] == 'herbi')

print("\nHerbivores (with NaN rows included):", len(herbi))

herbi_clean = herbi.dropna()
print("Herbivores after dropna:", len(herbi_clean))

carni = animals[animals['vore'] == 'carni']

print("\nCarnivores before cleaning:", len(carni))
carni_clean = carni.dropna()
print("Carnivores after cleaning:", len(carni_clean))

omni = animals[animals['vore'] == 'omni']

print("\nOmnivores before cleaning:", len(omni))
omni_clean = omni.dropna()
print("Omnivores after cleaning:", len(omni_clean))

print("\nAverage sleep_total:")
print("Herbi:", herbi_clean['sleep_total'].mean())
print("Carni:", carni_clean['sleep_total'].mean())
print("Omni:", omni_clean['sleep_total'].mean())

high_sleep = animals.query("sleep_total > 14")
print("\nSleep > 14 hours:")
print(high_sleep)

high_sleep_herbi = animals.query("sleep_total > 14 and vore == 'herbi'")
print("\nHerbivores sleeping > 14 hours:")
print(high_sleep_herbi)

final_query = animals.query("sleep_total > 14 and vore == 'herbi' and bodywt > 1")
print("\nHerbivores >14 sleep and bodywt > 1:")
print(final_query)

#Task 12

cols = ['Vehicle ID', 'Year', 'Make', 'Model', 'Class', 'Fuel Type', 'Combined MPG (FT1)', 'Start Stop Technology']

fuel = pd.read_csv(
    'fuel.csv',
    usecols=cols,
    low_memory=False
)

print(fuel.head())

listOfCars = ['Renault', 'Toyota', 'Ford']
isInList = fuel['Make'].isin(listOfCars)

print("\nisInList (head):")
print(isInList.head())

cars_in_list = fuel[isInList]
print("\nCars in listOfCars:")
print(cars_in_list)

isNoStartStopDefined = fuel['Start Stop Technology'].isna()

print("\nisNoStartStopDefined (head):")
print(isNoStartStopDefined.head())

no_startstop = fuel[isNoStartStopDefined]
print("\nCars with undefined Start/Stop:")
print(no_startstop)

isStartStopDefined = fuel['Start Stop Technology'].notna()

print("\nisStartStopDefined (head):")
print(isStartStopDefined.head())

startstop_defined = fuel[isStartStopDefined]
print("\nCars with Start/Stop defined:")
print(startstop_defined)

mpg50_60 = fuel['Combined MPG (FT1)'].between(50, 60)

print("\nmpg50_60 (head):")
print(mpg50_60.head())

mpg_filtered = fuel[mpg50_60]
print("\nCars with MPG 50–60:")
print(mpg_filtered)

print("\nSUMMARY:")
print("Cars in listOfCars:", isInList.sum())
print("Undefined Start/Stop:", isNoStartStopDefined.sum())
print("Defined Start/Stop:", isStartStopDefined.sum())
print("Cars with MPG 50–60:", mpg50_60.sum())

#Task 13

cols = ['Country', 'Gender', 'OperatingSystem']

surveys = pd.read_csv(
    'StackOverflowDeveloperSurvey2018.csv',
    usecols=cols,
    low_memory=False
)

print(surveys.head())

print("\nIs Country unique per row?")
print(surveys['Country'].is_unique)

countries = surveys['Country'].unique()
print("\nSome countries:")
print(countries[:10])

print("\nUnique countries (excluding NaN):")
print(surveys['Country'].nunique())

print("\nUnique countries (including NaN):")
print(surveys['Country'].nunique(dropna=False))

duplicatesKeepFirst = surveys['Country'].duplicated(keep='first')

print("\nDuplicates (keep first) head:")
print(duplicatesKeepFirst.head())

first_occurrences = surveys[~duplicatesKeepFirst]
print("\nFirst occurrence of each country:")
print(first_occurrences.head())

print("\nNumber of first occurrences:")
print(first_occurrences['Country'].nunique())

cleaned_surveys = surveys.drop_duplicates(subset=['Country', 'OperatingSystem'])

print("\nAfter removing duplicates (Country + OS):")
print(cleaned_surveys.head())

my_country = "Ukraine"
print("\nRows for my country:")
print(cleaned_surveys[cleaned_surveys['Country'] == my_country])