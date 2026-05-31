import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from scipy.cluster.herarchy import dendrogram, linkage, fcluster
from sklearn.metrics import silhoutte_score, davies_bouldin_score
import warnings



data=pd.read_csv('C:\\Users\\user\\OneDrive\\Desktop\\KAmya_Satyam\\Real_Estate_Project.csv')
data.head()
