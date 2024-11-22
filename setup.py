#!/usr/bin/env python

from setuptools import setup

setup(
    name="Flood Tool",
    version="1.0",
    description="Flood Risk Analysis Tool",
    author="ACDS project Team Ure",
    packages=["flood_tool"], 
    install_requires=[
        "matplotlib",
        "numpy",
        "pandas",
        "scikit-learn",
        "scipy",
        "xgboost",
        "plotly",
        "xgboost",
        "ipywidgets",
        "pytest",
        "pytest-cov",
        "pytest-cov"
    ],
)
