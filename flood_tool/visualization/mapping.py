import folium
import plotly.express as px
import plotly.graph_objects as go
import warnings
import pandas as pd
from flood_tool.tool import Tool, _data_dir
from flood_tool.geo import get_gps_lat_long_from_easting_northing
from flood_tool.visualization.live import get_stations


all = ['plot_circle', 'variable_heatmap', 'plot_stations']

rain_class_colour = {'dry':0,
                    'slight': 10,
                    'moderate': 20,
                    'heavy': 30,
                    'violent':40}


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

def variable_heatmap(data, variable,
                     radius = 5, map_style = 'basic', 
                     width = 1000, height = 750, return_ = False):
    '''
    Plots a plotly express heatmap of the given variable, using the data provided in data.
    
    Parameters
    ----------

    data: pd.DataFrame
        DataFrame containing the location data to be plot, alongside 
        the target variable. Must contain `latitude` and `longitude`.
        If `latitude` and `longitude` columns are not present, but 
        `postcode` is, the function will attempt to lookup the 
        latitiudes and longitudes of the given postcodes in its known 
        database.
    variable: str
        The variable to be plot on the heatmap. Must be a column in 
        DataFrame `data` containing numerical data.
    radius: float (optional)
        The radius of the density map points
    map_style: string (optional)
        The style of map to plot.
    width: int (optional)
        width of the returned plot in pixels
    height: int (optional)
        height of the returned plot in pixels
    return_: bool (optional)
        if True, will return the created figure. Otherwise the figure 
        will be displayed inplace.

    Returns
    -------
    
    plotly Figure (optional)
        The created heatmap. Only returned if return_ = True.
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
    
    if return_:
        return fig
    else:
        fig.show()
    
def plot_stations(station_data = '', resolution = 'high', marker_symbol = 'x', 
                  width = 750, height = 750, return_ = False):
    '''
    Plot the locations of flood monitoring stations. 

    Parameters
    ----------

    
    
    resolution: str (optional)
        Resolution of the maps coastline. Either `high` or `low`.
    width: int (optional)
        width of the returned plot in pixels
    height: int (optional)
        height of the returned plot in pixels
    return_: bool (optional)
        if True, will return the created figure. Otherwise the figure 
        will be displayed inplace.
    
    Returns
    -------
    plotly Figure (optional)
        The created map. Only returned if return_ is True.
    '''
    if station_data == '':
        stations = pd.read_csv(_data_dir+'/stations.csv')
    else:
        stations = pd.read_csv(station_data)

    if (resolution == 'high') or (resolution == 50):
        res = 50
    elif (resolution == 'low') or (resolution == 110):
        res = 110
    else:
        raise ValueError(f"Resolution must be either 'high'/'low', or one of the equivalent plotly resolution values (50, 110). Got {resolution}.")

    fig = go.Figure(
        data = go.Scattergeo(
            lon = stations['longitude'],
            lat = stations['latitude'],
            text = stations['stationName'],
            mode = 'markers',
            marker = dict(symbol = marker_symbol)),

        layout = dict(geo = dict(resolution = res, 
                                showocean = True, 
                                showcountries = True,
                                scope = 'europe',
                                center = dict(lat = 54.5, lon = -2.5),
                                projection = dict(scale = 6)),
                        width = width, height = height)
    )
    if return_:
        return fig
    else:
        fig.show()


def get_rain_class(rainfall, time_mins = 60):
    '''
    Get the classification for rainfall in a given timeperiod. 

    Parameters
    ----------
    rainfall: float
        The total amount of rainfall in the period, in units of mm.
    time_mins: float
        The time the rain measurement corresponds to, in minutes.
    '''
    time_hrs = time_mins/60

    rain_rate = rainfall/time_hrs

    if rain_rate == 0:
        return 'dry'
    if rain_rate < 2:
        return 'slight'
    elif rain_rate < 4:
        return 'moderate'
    elif rain_rate < 50:
        return 'heavy'
    elif rain_rate >= 50:
        return 'violent'
    else:
        raise ValueError(f'Got invalid rainfall rate: {rain_rate}')


def plot_rainfall_rate(weather_data:pd.DataFrame, hour = None, date = None,
                       resolution = 'high', marker_symbol = 'x', 
                       width = 750, height = 750, return_ = False):
    '''
    Plot the rate of rainfall measured at stations over a given hour, 
    on a given day. If no day and hour are provided, the first 
    available one will be used.

    Parameters
    ----------
    weather_data: pandas DataFrame
        The data to be plot, in the format output by 
        `flood_tool.live.get_latest_rainfall_readings`
    hour: int (optional)
        The hour of data to plot (int ranging from 0 to 23). If not specified, 
        will default to the first hour available in the first day available.
    date: datetime.datetime object, or string equivalent (optional))
        The date in the data to plot. If not specified, will default
        to the first day available in the provided data.
    resolution: str (optional)
        Resolution of the maps coastline. Either `high` or `low`.
    width: int (optional)
        width of the returned plot in pixels
    height: int (optional)
        height of the returned plot in pixels
    return_: bool (optional)
        if True, will return the created figure. Otherwise the figure 
        will be displayed inplace.
    
    Returns
    -------
    plotly Figure (optional)
        The created map. Only returned if return_ is True.
    
    '''
    data_wkg = weather_data.reset_index()
    stations = get_stations()
    
    data_wkg = data_wkg.loc[data_wkg['parameter'] == 'rainfall']
    data_wkg.loc[:,'value'] = data_wkg['value'].astype(float)

    # convert to datetime
    data_wkg['hour'] = data_wkg['dateTime'].dt.hour
    data_wkg['date'] = data_wkg['dateTime'].dt.date

    # get first date if none specified
    if type(date) == type(None):
        date = data_wkg['date'].min()
    data_wkg = data_wkg[data_wkg['date'] == date]

    if type(hour) == type(None):
        hour = data_wkg['hour'].min()
    data_wkg = data_wkg[data_wkg['hour'] == hour]

    data_wkg = data_wkg.join(stations[['stationReference', 'stationName', 'latitude', 'longitude']].set_index('stationReference'), 
                                     on = 'stationReference')
    
    if len(data_wkg) == 0:
        raise ValueError(f'Tried to find data for date {date} at hour {hour}, but got no data. Check input weather data.')


    data_wkg_hourly = data_wkg.groupby(['stationReference', 'stationName', 
                                            'unitName', 'latitude', 'longitude',
                                            'date', 'hour']).agg({'value':'sum'}).reset_index()
    
    data_wkg_hourly['rainClass'] = data_wkg_hourly['value'].apply(get_rain_class)
    data_wkg_hourly['rainClassColour'] = data_wkg_hourly['rainClass'].map(rain_class_colour)

    fig = go.Figure(
            data = go.Scattergeo(
                lon = data_wkg_hourly['longitude'],
                lat = data_wkg_hourly['latitude'],
                text = round(data_wkg_hourly['value'],2).astype(str)+'mm/hr',
                mode = 'markers',
                marker = dict(size = data_wkg_hourly['value'],
                            color = data_wkg_hourly['rainClassColour'],
                            showscale = True,
                            colorscale = 'YlGnBu',
                            colorbar = dict(tickmode = 'array',
                                            tickvals = list(rain_class_colour.values()),
                                            ticktext = list(rain_class_colour.keys()),
                                            len=int(height*0.75), lenmode = 'pixels')
                            )
                ),

            layout = dict(geo = dict(resolution = 50, 
                                    showocean = True, 
                                    showcountries = True,
                                    scope = 'europe',
                                    center = dict(lat = 54.5, lon = -2.5),
                                    projection = dict(scale = 6)
                                    ),
                            width = width, height = height
                            )
        )
    
    if return_:
        return fig
    else:
        fig.show()


