'''Analysis tools for flood data.'''

import os
import math

import numpy as np
import pandas as pd

import matplotlib
import matplotlib.pyplot as plt
from collections.abc import Sequence
import warnings

from flood_tool.tool import _data_dir
from flood_tool.geo import get_easting_northing_from_gps_lat_long
from flood_tool.visualization.live import get_stations

__all__ = ['plot_risk_map', 'plot_postcode_density', 'plot_flooding_histogram', 'plot_postcode_density']

DEFAULT_POSTCODE_FILE = os.path.join(
    _data_dir, 'postcodes_labelled.csv'
)


def plot_postcode_density(
    postcode_file=DEFAULT_POSTCODE_FILE,
    coordinate=['easting', 'northing'],
    dx=1000, cmap = 'cividis'
):
    '''Plot a postcode density map from a postcode file.'''

    if isinstance(postcode_file, str):
        pdb = pd.read_csv(postcode_file)
    elif isinstance(postcode_file, pd.DataFrame):
        pdb = postcode_file
    else:
        raise ValueError('postcode_file input should be either a filepath (str) or pandas DataFrame')

    bbox = (
        pdb[coordinate[0]].min() - 0.5 * dx,
        pdb[coordinate[0]].max() + 0.5 * dx,
        pdb[coordinate[1]].min() - 0.5 * dx,
        pdb[coordinate[1]].max() + 0.5 * dx,
    )

    nx = (
        math.ceil((bbox[1] - bbox[0]) / dx),
        math.ceil((bbox[3] - bbox[2]) / dx),
    )

    x = np.linspace(bbox[0] + 0.5 * dx, bbox[0] + (nx[0] - 0.5) * dx, nx[0])
    y = np.linspace(bbox[2] + 0.5 * dx, bbox[2] + (nx[1] - 0.5) * dx, nx[1])

    X, Y = np.meshgrid(x, y)

    Z = np.zeros(nx, int)

    for x, y in pdb[coordinate].values:
        Z[math.floor((x - bbox[0]) / dx), math.floor((y - bbox[2]) / dx)] += 1

    plt.pcolormesh(
        X, Y, np.where(Z > 0, Z, np.nan).T, norm=matplotlib.colors.LogNorm(), cmap = cmap
    )
    plt.axis('equal')
    plt.axis('off')
    plt.colorbar(label = 'postcode density')



def plot_risk_map(risk_data:pd.DataFrame, 
                  rain_data:pd.DataFrame = None, rain_plot_type:str = 'max',
                  river_data:pd.DataFrame = None, river_plot_type:str = 'high',
                  tidal_data:pd.DataFrame = None, tidal_plot_type:str = 'mean',
                  coordinates:Sequence=['easting', 'northing'], risk_col:str = 'riskLabel',
                  dx=1000, cmap = 'YlOrRd', figsize = (8,8)):
    '''
    Plot a heatmap of a given risk variable. Optionally, also plot given rainfall, river level,
    and/or sea level data. Note while all types of data can be plot on one figure, this behaviour
    is not recommended as the large number of stations mean plots become quickly crowded.

    Parameters
    ----------
    risk_data : pandas DataFrame
        DataFrame containing the data to be plot. Must contain the columns specified in `coordinates` and `risk_col`

    rain_data : pandas DataFrame (optional)
        Dataframe containing rainfall data to be plot on the same axis. Data must be associated with 
        Environment Agency rainfall stations and contain a `stationReference` column. Note rain data
        will not be indexed by time - all provided data will be plot. To plot rates, 
        see `flood_tool.plot_rainfall_rate`.
    
    rain_plot_type: str (optional)
        The type of aggregation to use on rain data, e.g. `max`, `min`, `mean`. Passed to
        DataFrame.agg(). Only has an effect if `rain_data` is provided.
    
    river_data : pandas DataFrame (optional)
        Dataframe containing river level data to be plot on the same axis. Data must be associated with 
        Environment Agency river stations and contain a `stationReference` column. The data will be plot as a scatter
        plot, with the size of the marker given by the number of measurements above the station's 
        `typicalRangeHigh` or below the station's `typicalRangeLow`, depending upon the value of `river_plot_type`

    river_plot_type : str (optional)
        The type of river data to plot. One of `high` or `low`. `high` will map the size of the marker to 
        the number of measurements above a station's `typicalRangeHigh` in the given dataset. 
        `low` maps size to the number of measurements below `typicalRangeLow`
    
    tidal_data: pandas DataFrame (optional)
        Dataframe containing sea level data to be plot on the same axis as risk. Data must be associated with 
        Environment Agency tidal stations and contain a `stationReference` column. The data will be plot as a scatter
        plot, with the size of the marker given by the displacement.
    
    tidal_plot_type: str (optional)
        The type of aggregation to use on tidal data, e.g. `max`, `min`, `mean`. Passed to
        DataFrame.agg(). Only has an effect if `tidal_data` is provided.
    
    coordinates : Squence of strs (optional)
        Sequence of columns in `risk_data` to use as the `x` and `y` coordinates of the plot. `x = coordinates[0]`, `y = coordinates[1]`

    risk_col : str (optional)
        The column in `risk_data` containing data to be mapped to the colors of the plot.

    dx : float (optional)
        The size of a pixel on the grid, in units of the given coordinates. Smaller `dx` will take longer to run.

    cmap : str or pyplot Colormap (optional)
        The colormap to use in the plot.

    figsize : tuple of floats
        Dimensions of the pyplot figure to draw the figure on. Given in the form `(width, height)`.
    '''
    
    bbox = (
        risk_data[coordinates[0]].min() - 0.5 * dx,
        risk_data[coordinates[0]].max() + 0.5 * dx,
        risk_data[coordinates[1]].min() - 0.5 * dx,
        risk_data[coordinates[1]].max() + 0.5 * dx,
    )

    nx = (
        math.ceil((bbox[1] - bbox[0]) / dx),
        math.ceil((bbox[3] - bbox[2]) / dx),
    )

    x = np.linspace(bbox[0] + 0.5 * dx, bbox[0] + (nx[0] - 0.5) * dx, nx[0])
    y = np.linspace(bbox[2] + 0.5 * dx, bbox[2] + (nx[1] - 0.5) * dx, nx[1])

    X, Y = np.meshgrid(x, y)

    Z = np.zeros(nx, float)

    for x, y, val in risk_data[coordinates + [risk_col]].values:
        if val != val:
            # skip nan values
            continue
        Z[
            math.floor((x - bbox[0]) / dx), math.floor((y - bbox[2]) / dx)
        ] += val
    plt.figure(figsize = figsize)
    plt.pcolormesh(
        X, Y, np.where(Z > 0, Z, np.nan).T, norm=matplotlib.colors.LogNorm(), cmap=cmap
    )
    plt.axis('equal')
    plt.colorbar(label = risk_col+' density')

    if isinstance(rain_data, pd.DataFrame):
        stations = get_stations()
        rain_data_wkg = rain_data.join(stations.set_index('stationReference'), on = 'stationReference')
        rain_data_wkg['easting'], rain_data_wkg['northing'] = get_easting_northing_from_gps_lat_long(rain_data_wkg['latitude'], rain_data_wkg['longitude'])

        # extract only rain data
        rain_data_wkg = rain_data_wkg[rain_data_wkg['stationName'] == 'Rainfall station']
        
        # deal with rows containing multiple measurements - strings split by '|'. Also converts dtypes to float.
        rain_data_wkg['value'] = rain_data_wkg['value'].apply(lambda x: np.array(str(x).split('|'), dtype = float).mean())
        
        rain_data_wkg = rain_data_wkg.groupby('stationReference').agg({'easting':'max', 'northing': 'max',  # dummy fns - all coords will be the same for each station
                                                                         'value':rain_plot_type})

        plt.scatter(rain_data_wkg['easting'], rain_data_wkg['northing'], s = rain_data_wkg['value'], label = rain_plot_type.capitalize()+' rainfall')
        plt.legend()
    
    if isinstance(river_data, pd.DataFrame):

        # get stations if we haven't already
        if not isinstance(rain_data, pd.DataFrame):
            stations = get_stations()
        
        river_data_wkg = river_data.join(stations.set_index('stationReference'), on = 'stationReference')
        river_data_wkg['easting'], river_data_wkg['northing'] = get_easting_northing_from_gps_lat_long(river_data_wkg['latitude'], river_data_wkg['longitude'])

        # extract only river data - these measurements have units of mASD
        if 'measure' in river_data_wkg.columns:
            # live data
            river_data_wkg = river_data_wkg.loc[river_data_wkg['measure'].str.contains('mASD')]
        elif 'unitName' in river_data.columns:
            # csv data
            river_data_wkg = river_data_wkg.loc[river_data_wkg['unitName'].str.contains('mASD')]
        else:
            warnings.warn('Unable to ensure only river data is being plot.')
        
        # deal with rows containing multiple measurements - strings split by '|'. Also converts dtypes to float.
        river_data_wkg['value'] = river_data_wkg['value'].apply(lambda x: np.array(str(x).split('|'), dtype = float).mean())
        
        if river_plot_type == 'high':
            colour = 'navy'
            river_data_wkg['count'] = river_data_wkg['value'] > river_data_wkg['typicalRangeHigh']
        elif river_plot_type == 'low':
            colour = 'peru'
            river_data_wkg['count'] = river_data_wkg['value'] < river_data_wkg['typicalRangeLow']
        else:
            raise ValueError(f'Uncrecognised river_plot_type. Expected one of "high" or "low". Got {river_plot_type}.')
        
        river_data_wkg = river_data_wkg.groupby('stationReference').agg({'easting':'max', 'northing':'max',
                                                                         'count':'sum'})

        plt.scatter(river_data_wkg['easting'], river_data_wkg['northing'], s = river_data_wkg['count'],
                    alpha=0.25, marker = '.', c = colour, label = f'{river_plot_type.capitalize()} river flow')
        
        plt.legend()
    
    if isinstance(tidal_data, pd.DataFrame):
        if (not isinstance(rain_data, pd.DataFrame)) or (not isinstance(river_data, pd.DataFrame)):
            stations = get_stations()
        
        tidal_data_wkg = tidal_data.join(stations.set_index('stationReference'), on = 'stationReference')
        tidal_data_wkg['easting'], tidal_data_wkg['northing'] = get_easting_northing_from_gps_lat_long(tidal_data_wkg['latitude'], tidal_data_wkg['longitude'])
        
        # handle multi-valued rows, and convert dtypes
        tidal_data_wkg['value'] = tidal_data_wkg['value'].apply(lambda x: np.array(str(x).split('|'), dtype = float).mean())

        tidal_data_wkg = tidal_data_wkg.groupby('stationReference').agg({'easting':'max', 'northing': 'max',  # dummy fns - all coords will be the same for each station
                                                                         'value':tidal_plot_type})
        
        tidal_data_low = tidal_data_wkg[tidal_data_wkg['value'] < 0]
        tidal_data_high = tidal_data_wkg[tidal_data_wkg['value'] > 0]

        plt.scatter(tidal_data_low['easting'], tidal_data_low['northing'], 
                    s = tidal_data_low['value'].abs(), alpha = 0.75, c = 'turquoise', label = 'Low sea level')
        plt.scatter(tidal_data_high['easting'], tidal_data_high['northing'], 
                    s = tidal_data_high['value'], alpha = 0.75, c = 'teal', label = 'High sea level')
        plt.legend()
    

    
    
        

def plot_flooding_histogram(df: pd.DataFrame, local_authority: str):
    """
    Plot a histogram of flooding events for a specific local authority.

    Parameters
    ----------
    df: pandas DataFrame
        The DataFrame containing flooding data.
    local_authority: str
        The name of the local authority to filter by.
    """

    # Filter the DataFrame for the specified local authority
    local_authority_data = df[df['localAuthority'] == local_authority]

    # Check if there are any records for the specified local authority
    if local_authority_data.empty:
        print(f"No records found for local authority: {local_authority}")
        return

    # Create a histogram of the risk labels
    plt.figure(figsize=(8, 5))
    plt.hist(local_authority_data['riskLabel'], bins=range(1, 8), color='skyblue', edgecolor='black', align='left')
    
    # Labeling
    plt.xticks(range(1, 8))
    plt.xlabel('Risk Label')
    plt.ylabel('Number of Events')
    plt.title(f'Histogram of Flooding Events in {local_authority}')
    plt.grid(axis='y')
