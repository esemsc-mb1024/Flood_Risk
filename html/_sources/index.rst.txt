################################
The Team Ure Flood Prediction Tool
################################

This package implements a flood risk prediction and visualization tool.

Installation Instructions
-------------------------

Required packages:
matplotlib
numpy
pandas
scikit-learn
scipy
xgboost
plotly
ipywidgets
pytest
pytest-cov
pytest-timeout


Quick Usage guide
-----------------

Train the specified models with a labeled dataset and generate predictions on the test data.
The method will update the labeled dataset if a new one is provided, training the models of 
your choice using this data. It also allows for optional updates to the hyperparameters 
during the training process.

Further Documentation
---------------------

.. toctree::
   :maxdepth: 2

   data_formats
   models
   coordinates
   visualization


Function APIs
-------------

.. automodule:: flood_tool
  :members:
  :imported-members:

