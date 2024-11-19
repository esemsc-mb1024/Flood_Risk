import folium
import plotly.express as px
import warnings
import pandas as pd
from flood_tool.tool import Tool
from flood_tool.geo import get_gps_lat_long_from_easting_northing

all = ['plot_circle', 'variable_heatmap']


def plot_circle(lat, lon, radius, map=None, **kwargs):
    '''
    Plot a circle on a map (creating a new folium map instance if necessary).

    Parameters
    ----------

    lat: float
        latitude of circle to plot (degrees)
    lon: float
        longitude of circle to plot (degrees)
    radius: float
        radius of circle to plot (m)
    map: folium.Map
        existing map object

    Returns
    -------

    Folium map object

    Examples
    --------

    >>> import folium
    >>> plot_circle(52.79, -2.95, 1e3, map=None) # doctest: +SKIP
    '''

    if not map:
        map = folium.Map(location=[lat, lon], control_scale=True)

    folium.Circle(
        location=[lat, lon],
        radius=radius,
        fill=True,
        fillOpacity=0.6,
        **kwargs,
    ).add_to(map)

    return map

def variable_heatmap(data, variable, plot = True,
                     radius = 5, map_style = 'basic', 
                     width = 1000, height = 750):
    '''
    Plots a plotly express heatmap of the given variable, using the data provided in data.
    
    Parameters
    ----------

    data: pd.DataFrame
        DataFrame containing the location data to be plot, alongside the target variable. Must contain 'latitude' and 'longitude'.
        If 'latitude' and 'longitude' columns are not present, but 'postcode' is, the function will attempt to lookup the latitiudes and longitudes of the given postcodes in its known database.
    variable: str
        The variable to be plot on the heatmap. Must be a column in DataFrame data containing numerical data.
    plot: bool
        if True, will show the created figure. otherwise the figure object will be returned.
    radius: float
        radius of the density map points
    map_style: string
        The style of map to plot.
    width: int
        width of the returned plot in pixels
    height: int
        height of the returned plot in pixels
    
    '''
    if not isinstance(data, pd.DataFrame):
        raise TypeError(f'data must be a pandas DataFrame. Got {type(data)} instead')
    

    if ('latitude' not in data.columns) or ('longitude' not in data.columns):
        if ('easting' in data.columns) and ('northing' in data.columns):
            data['latitude'], data['longitude'] = get_gps_lat_long_from_easting_northing(east = data['easting'], north = data['northing'])

        elif ('postcode' in data.columns):
            warnings.warn("'latitude' and/or 'longitude' columns missing from provided DataFrame.\nAttempting to look up from known postcode values")
            
            tool = Tool()
            data = data.join(tool.lookup_lat_long(data['postcode']), on = 'postcode')
            missing = data[['latitude', 'longitude']].isna().any(axis = 1).sum()

            if missing == len(data):
                raise IndexError("data must contain columns 'latitude' & 'longitude', or a postcode column to infer these columns with.\nTried looking up values, but found no matches.")
            elif missing > 0:
                warnings.warn(f'Successfully looked up {len(data) - missing} lat/lon values, but encountered {missing} postcodes with no match.')
        else:
            raise IndexError("data must contain either 'latitude' & 'longitude' columns, 'easting' & 'northing' columns, or a postcode column to use to look up lat/long values. None were found.")

    fig = px.density_map(data, lat = 'latitude', lon = 'longitude',
                         z = variable,
                         radius = radius, map_style = map_style,
                         width = width, height = height)
    
    if plot:
        fig.show()
    else:
        return fig
