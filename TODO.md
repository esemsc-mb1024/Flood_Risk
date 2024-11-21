# Flood Tool

See the [GitHub documentation](https://docs.github.com/en/get-started/writing-on-github/getting-started-with-writing-and-formatting-on-github/basic-writing-and-formatting-syntax#task-lists) for the task list syntax if you choose to use this.

## Description

Flood prediction tool using machine learning for UK [Environment Agency](https://www.gov.uk/government/organisations/environment-agency) data.

### Flood Risk Tool

#### Prediction Models
- [x] **Imputation**
  - [x] `soilType`
  - [x] `elevation`
  - [x] `nearestWatercourse`
  - [x] `distanceToWatercourse`
  - [x] `localAuthority`
- [ ] **Create models**
  - [x] Flood probability classifier
    - Postcode -> risk class (1 (<=0.1%) to 7 (>=5%))
  - [ ] Median house price regressor
    - Postcode -> median house price
  - [x] Historic flooding
    - Postcode -> has experienced flooding? (True/False)
  - [ ] Local Authority classifier
    - OSGB36 coords -> Local authority name
      - We can likely just do this algorithmically. [The ONS has data on local authority locations](https://geoportal.statistics.gov.uk/datasets/ons::local-authority-districts-may-2024-boundaries-uk-bfc-2/api), which we can either query as an API or download.
        - Note local authoritiy boundaries change all the time (last revised in 2024), so API is the most sustainable way to go.

> ##### Extension
> - [ ] Example workflow (`.ipynb`, `.py` or example command line arguments)
>   - [ ] Document usage

#### Visualisation
- [ ] Analyse files
- [ ] Display data
  - [ ] Flood probability
  - [ ] Median house price
  - [ ] Historic flooding boolean
  - [ ] Local authorities
- [ ] Access live files
  - [X] Get data for a date

> ##### Extension
> - [ ] Ability to interact with live rain data (online mode)
> - [ ] Additional data sources


#### Coordinate translation
- [X] Convert from lat/long to OSGB36

#### Packaging
- [ ] README documentation
  - [ ] Software Installation Guide
  - [ ] User instructions
- [ ] License
- [ ] Requirements