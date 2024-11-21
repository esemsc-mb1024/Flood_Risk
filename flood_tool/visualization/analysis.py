'''Analysis tools for flood data.'''

import os
import math

import numpy as np
import pandas as pd

import matplotlib
import matplotlib.pyplot as plt
from collections.abc import Sequence

from flood_tool.tool import _data_dir

__all__ = ['plot_risk_map', 'plot_postcode_density', 'plot_historic_flooding']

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
                  coordinates:Sequence=['easting', 'northing'], risk_col:str = 'riskLabel',
                  dx=1000, cmap = 'YlOrRd'):
    '''
    Plot a risk map.

    Parameters
    ----------
    risk_data : pandas DataFrame
        DataFrame containing the data to be plot. Must contain the columns specified in `coordinates` and `risk_col`
    coordinates : Squence of strs
        Sequence of columns in `risk_data` to use as the `x` and `y` coordinates of the plot. `x = coordinates[0]`, `y = coordinates[1]`
    risk_col : str
        The column in `risk_data` containing data to be mapped to the colors of the plot.
    dx : float
        The size of a pixel on the grid. Smaller `dx` will take longer to run.
    cmap : str or pyplot Colormap
        The colormap to use in the plot.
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

    plt.pcolormesh(
        X, Y, np.where(Z > 0, Z, np.nan).T, norm=matplotlib.colors.LogNorm(), cmap=cmap
    )
    plt.axis('equal')
    plt.colorbar(label = risk_col+' density')

def plot_historic_flooding_map(flood_data:pd.DataFrame, 
                           coordinates:Sequence=['easting', 'northing'], flood_col:str = 'historicallyFlooded',
                           dx=1000, cmap = 'Blues'):
    '''
    Plot a risk map.

    Parameters
    ----------
    flood_data : pandas DataFrame
        DataFrame containing the data to be plot. Must contain the columns specified in `coordinates` and `risk_col`
    coordinates : Squence of strs
        Sequence of columns in `flood_data` to use as the `x` and `y` coordinates of the plot. `x = coordinates[0]`, `y = coordinates[1]`
    risk_col : str
        The column in `flood_data` containing data to be mapped to the colors of the plot.
    dx : float
        The size of a pixel on the grid. Smaller `dx` will take longer to run.
    cmap : str or pyplot Colormap
        The colormap to use in the plot.
    '''

    bbox = (
        flood_data[coordinates[0]].min() - 0.5 * dx,
        flood_data[coordinates[0]].max() + 0.5 * dx,
        flood_data[coordinates[1]].min() - 0.5 * dx,
        flood_data[coordinates[1]].max() + 0.5 * dx,
    )

    nx = (
        math.ceil((bbox[1] - bbox[0]) / dx),
        math.ceil((bbox[3] - bbox[2]) / dx),
    )

    x = np.linspace(bbox[0] + 0.5 * dx, bbox[0] + (nx[0] - 0.5) * dx, nx[0])
    y = np.linspace(bbox[2] + 0.5 * dx, bbox[2] + (nx[1] - 0.5) * dx, nx[1])

    X, Y = np.meshgrid(x, y)

    Z = np.zeros(nx, int)

    for x, y, val in flood_data[coordinates + [flood_col]].values:
        if val != val:
            # skip nan values
            continue
        Z[
            math.floor((x - bbox[0]) / dx), math.floor((y - bbox[2]) / dx)
        ] += int(val)  # val is bool, so 1 if True or 0 otherwise

    plt.pcolormesh(
        X, Y, np.where(Z > 0, Z, np.nan).T, cmap=cmap
    )
    plt.axis('equal')
    plt.colorbar(label='number of flooding events')

