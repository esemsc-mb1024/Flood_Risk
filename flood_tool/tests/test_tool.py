"""Test flood tool."""

import numpy as np
import pandas as pd
from pytest import mark

import flood_tool.tool as tool

test_tool = tool.Tool()

test_postcode = "RH16 2QE"
def test_lookup_easting_northing():
    """Checks easting and northing for a given postcode."""

    data = test_tool.lookup_easting_northing(['RH16 2QE'])

    assert len(data.index) == 1
    assert 'RH16 2QE' in data.index

    assert np.isclose(data.loc['RH16 2QE', 'easting'], 535295).all()
    assert np.isclose(data.loc['RH16 2QE', 'northing'], 123643).all()


def test_lookup_lat_long():
    """Checks latitude and longitude lookup for a given postcode."""

    data = test_tool.lookup_lat_long(["RH16 2QE"])

    assert len(data.index) == 1
    assert 'RH16 2QE' in data.index

    assert np.isclose(data.loc['RH16 2QE', 'latitude'], 50.99628511, rtol=1.0e-3).all()
    assert np.isclose(data.loc['RH16 2QE', 'longitude'], -0.07339579, rtol=1.0e-3).all()

def test_lookup_postcode():
    """Checks postcode lookup for given eastings and northings."""

    test_tool._postcodedb = pd.DataFrame({
        'postcode': ['RH16 2QE', 'BA1 1AN'],
        'easting': [535295, 375116],
        'northing': [123643, 164500]
    })

    result = test_tool.lookup_postcode([535295, 375116, 999999], [123643, 164500, 999999])

    assert result[0] == 'RH16 2QE'  
    assert result[1] == 'BA1 1AN'  
    assert pd.isna(result[2])       

def test_estimate_total_population():
    """Checks population estimates for postcode sectors using real data."""

    test_tool.sector_data = pd.DataFrame({
        'postcodeSector': ['AL1 1', 'AL1 2'],
        'households': [2546, 2642],
        'numberOfPostcodeUnits': [311, 236],
        'headcount': [6080, 6942]
    })

    sectors = ['AL1 1', 'AL1 2']
    result_sectors = test_tool.estimate_total_population(sectors)

    assert len(result_sectors) == 2  # Two sectors in the result
    assert result_sectors.loc['AL1 1', 'population'] == 6080 
    assert result_sectors.loc['AL1 2', 'population'] == 6942  

def test_predict_flood_class_from_postcode():
    """Checks flood class predictions for given postcodes."""

    postcodes = ['BA1 1AL', 'BA1 1AN']
    result = test_tool.predict_flood_class_from_postcode(postcodes, method='all_zero_risk')

    assert len(result) == 2  # Ensure two results are returned
    assert all(result == 1)  # All predictions are 1 for 'all_zero_risk'

if __name__ == "__main__":
    test_lookup_easting_northing()
    test_lookup_lat_long()
    test_lookup_postcode
    test_estimate_total_population
    test_predict_flood_class_from_postcode
    