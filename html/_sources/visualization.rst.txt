***************************
Visualization Tools
===================

This section describes the visualization tools available for plotting and analyzing flood data, 
rainfall, and station distributions.

---

Flood Data Visualization
------------------------

**`plot_postcode_density`**

Plots the density of postcodes on a map using their easting and northing coordinates.


**`plot_risk_map`**

Creates a heatmap of flood risk, optionally overlaying rainfall, river levels, and tidal data.

**`plot_flooding_histogram`**

Plots a histogram of flooding risk labels for a specified local authority.

---

Rainfall and Station Mapping
----------------------------

**`plot_stations`**

Displays the geographic distribution of flood monitoring stations.

**`plot_rainfall_rate`**

Visualizes the rainfall rate at monitoring stations for a specific date and hour.


**`variable_heatmap`**

Creates a density heatmap of a specified variable on a geographic map.

---

Interactive Visualizations
--------------------------

For dynamic, interactive maps, the `plotly` library is used in several functions:
- `variable_heatmap`
- `plot_stations`
- `plot_rainfall_rate`

Ensure that all required libraries (`plotly`, `pandas`, `numpy`) are installed.

