import pandas as pd
import numpy as np
from scipy.sparse.linalg import svds

# Load dataset
df = pd.read_csv('music_data.csv')

# Create matrix
matrix = df.pivot(index='user_id', columns='song_name', values='rating').fillna(0)

# Convert to numpy array
R = matrix.values

# Apply SVD
U, sigma, Vt = svds(R, k=2)

# Convert sigma to diagonal matrix
sigma = np.diag(sigma)

# Reconstruct predicted matrix
R_pred = np.dot(np.dot(U, sigma), Vt)

# Convert back to DataFrame
pred_df = pd.DataFrame(R_pred, columns=matrix.columns, index=matrix.index)

print(pred_df)

def recommend_songs(user):
    if user not in matrix.index:
        return []

    user_ratings = matrix.loc[user]
    predictions = pred_df.loc[user]

    not_rated = user_ratings[user_ratings == 0].index

    recommended = predictions[not_rated].sort_values(ascending=False)

    return recommended.head(3)