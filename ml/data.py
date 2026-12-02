import datetime
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

def create_classification(n_samples=1000,      # number of samples
                          n_classes=2,         # number of classes 
                          f_missing=0.1,       # fraction of missing values
                          f_outliers=0.1,      # fraction of outliers
                          f_duplicate=0.1,     # fraction of duplicate values
                          f_labels=0.3,        # fraction of labels
                          seed=42):
    """
    Make an artificial classificaiton dataset with the following 
    characteristics.
    - Number of samples: n_samples
    - Number of classes: n_classes
    - Number of features: 7
        - 2 float, 2 int, 1 categorical, 1 datetime
        - 3 informative, 2 redundant, 2 random
    - Fraction of missing values: f_missing
    - Fraction of outliers: f_outliers
    - Fraction of duplicate values: f_duplicate
    - Scales: mixed
    
    Don't worry some much how the dataset is generated.
    """ 
    state = np.random.RandomState(seed)
    
    n_informative = 3
    n_redundant = 2
    
    weights = f_labels
    if isinstance(f_labels, float):
        if n_classes == 2:
            weights = [1-f_labels, f_labels]
        else:
            import warnings
            msg = "'f_labels' should be a list of length 'n_classes'."
            warnings.warn(msg)
            weights = None
        
    # Create a classification dataset (numerical features)
    n_features = n_informative + n_redundant
    scales = state.randint(1, 1000, size=n_features)
    shift = None
    #scales[:] = 1
    X, y = make_classification(n_samples=n_samples, 
                               n_features=n_features, 
                               n_informative=n_informative, 
                               n_redundant=n_redundant,
                               n_clusters_per_class=1, 
                               n_classes=n_classes,
                               shift=shift,
                               scale=scales,
                               weights=weights,
                               random_state=state)
    
    # Convert the dataset to a pandas dataframe.
    names = ["timestamp", "level", "x0", "x1", "x2"]
    df = pd.DataFrame(X, columns=names)
    
    # Convert "level" to a categorical feature.
    df["level"] = pd.cut(df["level"], bins=3, labels=["red", "yellow", "green"])
    
    # Convert "timestamp" to a datetime feature.
    time_span = 3*365*24*60*60  # 3 years, in seconds
    start_date = datetime.datetime(2020, 1, 1)
    df["timestamp"] = df["timestamp"]/df["timestamp"].abs().max() * time_span
    df["timestamp"] = df["timestamp"] + start_date.timestamp()
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s")
    
    # Add some random features
    for i in (3, 4):
        scale = state.randn()*100
        df[f'x{i}'] = state.randn(n_samples)*scale
    
    # Add some missing values
    n_missing = int(n_samples * n_features * f_missing)
    for i in range(n_missing):
        # col: randomly choose feature col, except for x2 and x4
        # Reason: features x2 and x4 have dtype int, which do not support NaN
        col = state.choice(list(set(df.columns)-{"x2", "x4"}))
        row = state.randint(0, n_samples)
        df.loc[row, col] = np.nan
        
    # Convert x2 and x4 to int.
    df["x2"] = df["x2"].astype(int)
    df["x4"] = df["x4"].astype(int)
        
    # Add some duplicate values.
    n_duplicate = int(n_samples * f_duplicate)
    for i in range(n_duplicate):
        idx = state.randint(0, n_samples)
        df.iloc[idx] = df.iloc[idx - 1]
        
    # Add some outliers
    n_outliers = int(n_samples * f_outliers)
    for i in range(n_outliers):
        row = state.randint(0, n_samples)
        # Exclude the categorical and datetime features
        col = state.randint(2, n_features)
        scale = scales[col]
        value = state.randint(scale*100, scale*1000)
        df.iloc[row, col] = value
        
    y = pd.Series(y, name="target")
    y = y.map({0: "yes", 1: "no"})
        
    return df, y
