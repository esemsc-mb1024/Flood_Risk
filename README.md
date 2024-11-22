# Flood Risk Prediction tool

## Deadlines
-  **Code: 12pm GMT Friday 22nd November 2024**
-  **Presentation and one-page report: 4pm GMT Friday 22th November 2024**

You should update this document in the course of your work to reflect the scope and abilities of your project, as well as to provide appropriate instuctions to potential users (and markers) of your code.

### Key Requirements

Your project must provide the following:

 1. at least one analysis method to estimate a number of attributes for unlabelled postcodes extrapolated from sample data which is provided to you:
    - Flood risk from rivers & seas (on a 10 point scale).
    - Flood risk from surface water (on a 10 point scale).
    - Median house price.
 2. at least one analysis method to estimate the Local Authority & flood risks of arbitrary locations. 
 3. a process to find the rainfall and water level near a given postcode from provided rainfall, river and tide level data, or by looking online.
 4. visualization and analysis tools for the postcode, rainfall, river & tide data provided to you, ideally in a way which will identify potential areas at immediate risk of flooding by combining the data you have been given.
 
 Your code should have installation instructions and basic documentation, as docstrings for functions & class methods, as a full manual or ideally both.

![London postcode density](images/LondonPostcodeDensity.png)
![England Flood Risk](images/EnglandFloodRisk.png)
![UK soil types](images/UKSoilTypes.png)

This README file *should be updated* over the course of your group's work to represent the scope and abilities of your project.

### Assessment

 - Your code will be assessed for its speed (both at training and prediction) & predictive accuracy.
 - Your code should include tests of its functionality.
 - Additional marks will be awarded for maintaining good code quality and for a clean, well-organised repository. You should consider the kind of code you would be happy to take over from another group of students.

### AI usage

*To be written by you during the week explaining how your group used AI tools in developing your code*

### Software Installation Guide

#### Prerequisites
1. Python Version: Ensure you have Python 3.8 or above installed on your system.
2. Package Management: Install pip for managing Python packages if not already installed.
3. Environment: It is recommended to use a virtual environment (e.g., venv or conda) to avoid dependency conflicts.

#### Installation Steps
#### Via pip:
The flood risk prediction tool can be installed using [pip](https://pip.pypa.io/en/stable/):

```bash
pip install flood_tool
```

#### Via GitHub:
1. Clone [the Repository](https://github.com/ese-ada-lovelace-2024/ads-deluge-ure/tree/main)
```bash
git clone [<repository_url>](https://github.com/ese-ada-lovelace-2024/ads-deluge-ure/tree/main)
cd ads-deluge-ure
```
2. Install Required Dependencies

Install all required packages using the following command:
```bash
pip install -r requirements.txt
```


### User instructions
#### Overview
This software provides tools for:

- Predicting flood risk classifications based on geographical data.
- Estimating property values, population counts, and flood risks for specified locations.
- Imputing missing values in postcode-related datasets.
- Converting and utilizing geographical coordinate data for analysis.

#### How to Use
1. Initialize the Tool Class: Import the Tool class and initialize it with appropriate data files:
```bash
from <package_name> import Tool

tool = Tool(
    labelled_unit_data='path/to/labelled_data.csv',
    unlabelled_unit_data='path/to/unlabelled_data.csv',
    sector_data='path/to/sector_data.csv',
    district_data='path/to/district_data.csv'
)
```

2. Fit Models: Train the models using the labeled data:
```bash
tool.fit(models=["hf_Random_Forest_Classifier", "hf_XGBClassifier"])
```

3. Make Predictions:
```bash
# Predict flood risk based on postcodes:
risk_predictions = tool.predict_flood_class_from_postcode(['AB12 3CD'])
print(risk_predictions)

# Predict house prices:
house_prices = tool.predict_median_house_price(['AB12 3CD'])
print(house_prices)
```

4. Estimate Population or Economic Risk:
```bash
# Estimate population for a postcode sector:
population = tool.estimate_total_population(['AB12 3'])
print(population)

# Estimate economic flood risk:
economic_risk = tool.estimate_annual_flood_economic_risk(['AB12 3CD'])
print(economic_risk)
```

5. Handle Missing Data: Use the impute_missing_values function to handle missing data:
```bash
imputed_data = tool.impute_missing_values(dataframe)
```

6. Geographical Conversions: Convert and lookup geographical data as needed:
```bash
flood_classes = tool.predict_flood_class_from_WGS84_locations(
    longitudes=[-0.1276],
    latitudes=[51.5074]
)
print(flood_classes)
```

7. The tool can also be used to visualse outptus. An example workflow is shown below:
```python
import flood_tool as ft
import pandas as pd

tool = ft.Tool()

tool.fit()  # fit all models using default data

postcodes = ['GL6 0PY', 'GL5 1AA', 'SW1A 1AA', 'CH65 6RZ']

postcode_human_flood_risk = tool.estimate_annual_human_flood_risk(postcodes).reset_index()
postcode_economic_flood_risk = tool.estimate_annual_flood_economic_risk(postcodes)

# plot the economic flood risk
ft.variable_heatmap(postcode_economic_flood_risk, variable = 'economicRisk')
```



### Documentation

See the [`docs` folder](https://github.com/ese-ada-lovelace-2024/ads-deluge-ure/tree/main/docs) for full documentation.

### Testing

The tool includes several tests, which you can use to check its operation on your system. With [pytest](https://doc.pytest.org/en/latest) installed, these can be run with

```bash
python -m pytest --doctest-modules flood_tool
```

### Reading list

 - [A guide to coordinate systems in Great Britain](https://webarchive.nationalarchives.gov.uk/20081023180830/http://www.ordnancesurvey.co.uk/oswebsite/gps/information/coordinatesystemsinfo/guidecontents/index.html)

 - [Information on postcode validity](https://assets.publishing.service.gov.uk/government/uploads/system/uploads/attachment_data/file/283357/ILRSpecification2013_14Appendix_C_Dec2012_v1.pdf)
