import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import math
import random as rnd

from numpy.ma.extras import average

#Task 1
print("Task 1\n")
weekdays = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
weekdaysSeries = pd.Series(weekdays)
print(weekdaysSeries)
freeDays = [day == 'Saturday' or day == 'Sunday' for day in weekdays]
freeDaysSeries = pd.Series(freeDays)
print(freeDaysSeries)
holidays = {}
holidays["New Year"] = "2018-01-01"
holidays["Epiphany"] = "2018-01-06"
holidays["Easter "] = "2018-04-01"
holidaysSeries = pd.Series(holidays)
print(holidaysSeries)

#Task 2

print("\nTask 2\n")

dataAsFloatList = []

for i in range(10000):
    dataAsFloatList.append(i * rnd.random())

dataAsFloatSeries = pd.Series(dataAsFloatList)
print(dataAsFloatSeries.size)
print(dataAsFloatSeries.nbytes)
print(dataAsFloatSeries.shape)
print(dataAsFloatSeries.axes)
print(dataAsFloatSeries.dtype)
print(dataAsFloatSeries.index)
print(dataAsFloatSeries.is_unique)
print(dataAsFloatSeries.is_monotonic_decreasing)
print(dataAsFloatSeries.is_monotonic_increasing)

dataAsStringList = []
for i in range(10000):
    dataAsStringList.append(str(i * rnd.random()))

dataAsStringSeries = pd.Series(dataAsStringList)
print(dataAsStringSeries.size)
print(dataAsStringSeries.nbytes)
print(dataAsStringSeries.dtype)

#You should expect the nbytes values to be different for the two Series

print(dataAsFloatSeries.memory_usage(deep=True))
print(dataAsStringSeries.memory_usage(deep=True))


#Task 3

print("\nTask 3\n")

cities = ["Shanghai", "Beijing", "Istanbul"]
population = [24183300, 20794100, 15030000]

citypop = pd.Series(population, cities)

citypop = pd.Series(data = population, index = cities)
print(citypop)

print(sum(population))
print(average(population))

print(citypop.index)
print(citypop.keys())
print(citypop.values)

#Task 4

print("\nTask 4\n")

incidents = pd.Series( data=[14, 334, 312, 5823, 9491, 7486, 4343], index=["up to 6", "7–14", "15–17", "18–24", "25–39", "40–59", "60 and above"])
print(incidents)
print(incidents.where((incidents.values > 1000))[incidents > 1000])
incident1000 = incidents.where((incidents.values > 1000))[incidents > 1000]
print(incident1000)
print(incidents)

filter_age = incidents["18–24":"40–59"]
print(filter_age)

incidents = incidents[incidents < 1000]
print(incidents)

#Task 5

print("\nTask 5")

namesList = ["Poland", "Germany", "France", "Italy", "Spain", "Netherlands", "Sweden"]

energy2020List = [3900, 6500, 7000, 5200, 5600, 6800, 13000]

energy2022List = [4200, 6200, 6800, 5000, 5400, 6600, 12500]

namesSeries = pd.Series(namesList)
energy2020Series = pd.Series(energy2020List)
energy2022Series = pd.Series(energy2022List)

print(namesSeries)
print(energy2020Series)
print(energy2022Series)

mean2020 = energy2020Series.mean()
print(mean2020)
mean2022 = energy2022Series.mean()
print(mean2022)

filterAboveMean2020 = [energy2020Series > mean2020]

filterAboveMean2022 = [energy2022Series > mean2022]

filterAboveMeanBoth = (energy2020Series > mean2020) & (energy2022Series > mean2022)
countriesAboveBoth = namesSeries[filterAboveMeanBoth]
print(countriesAboveBoth)

filterBelowMean2020 = namesSeries[energy2020Series < mean2020]
print(filterBelowMean2020)

filterAboveMeanBoth = (energy2020Series < mean2020) & (energy2022Series > mean2022)
countriesAboveBoth = namesSeries[filterAboveMeanBoth]
print(countriesAboveBoth)

#Task 6

print("\nTask 6\n")

education = pd.read_csv("StackOverflowDeveloperSurvey.csv", usecols=["FormalEducation"])
print(type(education))
print(education.head())
education = pd.read_csv("StackOverflowDeveloperSurvey.csv", usecols=["FormalEducation"])["FormalEducation"]
print(type(education))
print(education.tail(10))

allInfo = pd.read_csv("StackOverflowDeveloperSurvey.csv")
country = allInfo["Country"]
print(country.head())
filterOnlyUSA = country == "United States"
print(filterOnlyUSA.head())
print(education[country == "United States"].dropna().head(10))

#Task 8

print("\nTask 8\n")

salary = pd.read_csv("StackOverflowDeveloperSurvey.csv", usecols=["Salary"])["Salary"]
num_respondents = salary.shape[0]
minimum = salary.min()
print(minimum)
maximum = salary.max()
print(maximum)

first_five_list = salary.head(5).tolist()
print(first_five_list)

first_five_dict = salary.head(5).to_dict()
print(first_five_dict)

listSalarySorted = salary.sort_values(ascending=False).tolist()
print(listSalarySorted[:5])

salary.name = "Salary of a person"
print(salary.head())

#Task 9

print("\nTask 9\n")

salary = pd.read_csv("StackOverflowDeveloperSurvey.csv", usecols=["Salary"])["Salary"].dropna()
print(salary.head())

Sorted_descending = salary.sort_values(ascending=False)
print(Sorted_descending.head())
Sorted_ascending = salary.sort_values(ascending=True)
print(Sorted_ascending.head())
salary.sort_values(ascending=False, inplace=True)
print(salary.head(10))
salary.sort_index(ascending=False, inplace=True)
print(salary.head(10))
maxSalaries = salary.sort_values(ascending=False).head(100)
average_max = maxSalaries.mean()
minSalaries = salary.sort_values(ascending=True).head(100)
average_min = minSalaries.mean()

#Task 10

print("\nTask 10\n")

countries = pd.read_csv("StackOverflowDeveloperSurvey.csv", usecols=["Country"])["Country"].dropna()

print("Spain" in countries)
print('Spain' in countries.values)
print('Wonderland' in countries.values)

#Task 11

print("\nTask 11\n")

surveys = pd.read_csv("StackOverflowDeveloperSurvey.csv", usecols=["CompanySize"])["CompanySize"]
print(surveys.head())
print(surveys[3])
print(surveys[1:11])
print(surveys[12345])
print(surveys[12341:12351])
surveys.sort_values(inplace=True)
print(surveys[3])
print(surveys[1:11])
print(surveys[12345])
print(surveys[12341:12351])
surveys.reset_index(drop=True, inplace=True)
print(surveys[3])
print(surveys[1:11])
print(surveys[12345])
print(surveys[12341:12351])

#Task 12

print("\nTask 12\n")
countries = pd.read_csv("countries.csv", usecols=['Symbol','Name'], index_col='Symbol').squeeze()
print(countries.head(20))
print('Entry for "FR":', countries["FR"])
print("Entry at position 13:", countries.iloc[13])
nordic = ["FI", "SE", "NO"]
print(countries[nordic])

#Task 13

print("\nTask 13\n")
countries = pd.read_csv("countries.csv", usecols=['Symbol','Name'], index_col='Symbol')
countries.dropna(inplace=True)
print(countries.head(20))
toFind = ["BB", "AA", "BS"]

try:
    print(countries.loc[toFind])
except KeyError as e:
    print("KeyError encountered:", e)

print(countries.reindex(toFind))

intersection = countries.index.intersection(toFind)
print("Common elements:", intersection.tolist())

existing_countries = countries.loc[intersection]
print(existing_countries)

#Task 14

print("\nTask 14\n")

fortune500 = pd.read_csv("Fortune_500_2017.csv", usecols=['Rank','Title'], index_col='Rank')['Title']
print(fortune500.head())
print(fortune500.head(10))
print(fortune500.tail(20))
fortune500 = pd.read_csv("Fortune_500_2017.csv", usecols=['Employees','Title'], index_col='Title')['Employees']
companies_to_check = ["IBM", "Alphabet", "Facebook", "Apple"]
print(fortune500.loc[companies_to_check])
print(fortune500.loc["IBM":"Intel"])

#Task 15

print("\nTask 15\n")

surveys = pd.read_csv("StackOverflowDeveloperSurvey.csv", usecols=["Salary"])["Salary"].dropna()
num_respondents = surveys.shape[0]
print("Number of respondents reporting salary:", num_respondents)

surveysIncrease = surveys * 0.03
print(surveysIncrease.head())
surveysAfterIncrease = surveys + surveysIncrease
print(surveysAfterIncrease)

surveysTime = pd.read_csv("StackOverflowDeveloperSurvey2018.csv",usecols=["HoursOutside"],low_memory=False)["HoursOutside"].dropna()
print(surveysTime.head())

value_counts = surveysTime.value_counts()
print(value_counts)

surveysTime = surveysTime.str.lower()
print(surveysTime.head())

surveysTime = surveysTime.apply(lambda x: x.upper())
print(surveysTime.head())

def ChangeDescription(text):
    if text == 'LESS THAN 30 MINUTES':
        return 'LESS THAN HALF HOUR'
    else:
        return text

print(ChangeDescription("LESS THAN 30 MINUTES"))
print(ChangeDescription("30 MINUTES TO 1 HOUR"))

surveysTime = surveysTime.apply(ChangeDescription)
print(surveysTime.head())

#Task 16

print("\nTask 16\n")

aircraft_dict = {
    "PYT001": "Airbus 320",
    "PYT002": "Boeing 737",
    "PYT003": "Airbus 321"
}

aircrafts = pd.Series(aircraft_dict)
flightsList = []
for i in range(100):
    flightsList.append(rnd.choice(aircrafts.index))

print(flightsList[:5])

flights = pd.Series(flightsList)
print(flights.head())

flights_aircrafts = flights.map(aircrafts)
print(flights_aircrafts.head())