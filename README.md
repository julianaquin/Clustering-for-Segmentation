# Clustering for Segmentation (Airbnb, Retail, Wine):

This project analizes clustering techniques for segmentation using different real datasets.
Two main algorithms are compared:

-KMeans (distance-based clustering)

-Gaussian Mixture Models (GMM) (probabilistic clustering)

The goal is to understand how different clustering approaches behave depending on the data and the segmentation objective.

## Datasets:

-Airbnb Listings – market segmentation of listings download in:
https://insideairbnb.com/get-the-data/ 

it's the `listings.csv.gz` , I chose the one in Paris.

-Online Retail (UK) – customer segmentation using RFM features

-Wine Dataset – wine segmentation

## Methods:

Numerical features are standardized

Categorical features are encoded, Text features are processed using TF-IDF (These are only used on the first dataset. The other two datasets are just numerical).

KMeans is evaluated using only silhouette score

GMM is evaluated using BIC and silhouette score


## From the project root just run:

`python main.py`


Notes:

This project was made for comparing and learning.
