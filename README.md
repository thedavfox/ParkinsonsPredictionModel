# Overview

## article

Contains documents related to the final article. This work was mostly migrated to a Google docs.

### images

Folder containing any figures used in the article as well as any additional figures.

## code

- `GNDE_.ipynb`: main colab notebook containing the preprocessing and training of the GNDE model and experiments related to the model.
    - Packages required/used for this notebook and their versions are listed in `requirements.txt`.
- `illustrations.ipynb`: notebook used to generate some of the figures in the article. This code was left out of the main colab to avoid visual clutter as well as package incompatibilities. 
    - The package `netplotbrain` requires numpy<2.0 to run reliably. The packages needed to run this notebook, along with their versions, can be found in `requirements_illustrations.txt`. 

## dataPrep

Work on data preprocessing. This work was later incorporated into the main colab. 

## src

### encoder

Initial work related to the encoder model. 