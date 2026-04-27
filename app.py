from flask import Flask, render_template, request
import pandas as pd
import numpy as np
from scipy.sparse.linalg import svds

app = Flask(__name__)

# Load dataset
df = pd.read_csv('music_data.csv')

# Clean column names
df.columns = df.columns.str.strip()

# Create User-Song Matrix
matrix = df.pivot(index='user_id', columns='song_name', values='rating').fillna(0)

# Apply SVD
U, sigma, Vt = svds(matrix.values, k=2)
sigma = np.diag(sigma)

# Predict ratings
R_pred = np.dot(np.dot(U, sigma), Vt)

# Convert to DataFrame
pred_df = pd.DataFrame(R_pred, columns=matrix.columns, index=matrix.index)


# 🎯 Recommendation Function
def recommend_songs(user):
    if user not in matrix.index:
        return pd.Series(dtype=float)

    user_ratings = matrix.loc[user]
    predictions = pred_df.loc[user]

    # Already rated songs
    rated_songs = user_ratings[user_ratings > 0].index

    # Find favorite genre
    user_data = df[df['user_id'] == user]
    fav_genre = user_data.groupby('genre')['rating'].mean().idxmax()

    # Filter songs of that genre
    genre_songs = df[df['genre'] == fav_genre]['song_name'].unique()

    # Remove already rated songs
    not_rated = [song for song in genre_songs if song not in rated_songs]

    # Get predictions
    recommended = predictions[not_rated].sort_values(ascending=False).head(3)

    if len(recommended) == 0:
        return pd.Series(dtype=float)

    # ⭐ Scale ratings between 3.5 and 5
    min_val = recommended.min()
    max_val = recommended.max()

    if max_val == min_val:
        scaled = pd.Series([4.5]*len(recommended), index=recommended.index)
    else:
        scaled = 3.5 + (recommended - min_val) * 1.5 / (max_val - min_val)

    return scaled.round(2)


# 🌐 Flask Route
@app.route('/', methods=['GET', 'POST'])
def home():
    recommendations = None

    # ✅ SORT USERS PROPERLY
    users = sorted(matrix.index, key=lambda x: int(x[1:]))

    if request.method == 'POST':
        user = request.form.get('user')

        if user:
            recommendations = recommend_songs(user)

    return render_template('index.html', users=users, recs=recommendations)


# 🚀 Run App
if __name__ == '__main__':
    app.run(debug=True)
    