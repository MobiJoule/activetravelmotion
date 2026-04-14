# GNSS Active Travel Motion Analysis & Modelling
This repository contains a framework for modelling active travel motion on a map-matched transport network using GNSS
waypoint data from smartphones and similar devices. It is a work in progress.

## Setup

### Versions
This repository has been developed with Python 3.13. The map-matching code works on Java 24 and 25.

### Map-matching
The map-matching algorithm is written in Java and requires a JRE or JDK and the compiled .jar file.
The Java source code and instructions are in the repository: https://github.com/MobiJoule/MapMatching

#### Map-matching scripts
Scripts related to map-matching are at script/matching/. They include the following:

##### matching.py
Matches storyline geometries to the network using a map-matching algorithm based on a hidden Markov model.
The _map_match_trips_ method inputs storyline data with unmatched geometries and returns the same storyline data with matched geometries.

##### results.py
Methods for post-processing map-matching results including offroad and loop identification.

#### Environment variables for map-matching
_JAVA_HOME:_ Path to your JRE or JDK. Required for map-matching (script/matching/matching.py)

_MATCHING_JAR:_ Path to the map-matching .jar file.

_MATCHING_NETWORK:_ Path to the network used for map-matching

_MATCHING_NETWORK_BOUNDARY:_ Path to the network boundary used for map-matching (this is _also_ required for script/preprocess.py)

_MATCHING_BIKE_WEIGHTS:_ Path to text file containing bike weights for specified link types

## Folder structure overview

**data**: Contains raw and processed data. Recommend creating this data folder as a symbolic directory link to a secure storage location. Ignored by git.

**result**: Contains results and outputs. Ignored by git.

**script**: All scripts and methods, as described in the following section

## Key scripts

### database/database.py
Used for loading pre-processed data, storing in memory, and querying.

### maps.py
Various functions for writing geospatial data for visualisation (e.g., subsets of storyline and waypoint data).
GIS data outputs are stored in result/gis/ and can be loaded into GIS software.

### clean.py
Cleans waypoint data by combining simultaneous waypoints from the same user and identifying erroneous waypoints.

## Example analysis scripts
The scripts in script/examples demonstrate how this repository can be used for analysing GNSS active travel data including 
cleaning, filtering, smoothing, and map-matching waypoints. Many examples save GIS data to result/gis for visualisation
(e.g., in QGIS)

## Kalman filtering scripts
Scripts related to Kalman filtering and smoothing are at script/filter/.
Technical details for these given in script/filter/README.md.
