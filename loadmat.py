from scipy.io import loadmat

data = loadmat('data/raw/imdb_crop/imdb.mat')

print("Top-level keys:", data.keys())

root = data['imdb'][0, 0]

print("Available fields:", root.dtype.names)