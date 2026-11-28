# Unsupervised Learning

Unsupervised learning finds structure in data that has no labels. The two most common tasks are clustering and dimensionality reduction.

K-means clustering partitions data into k clusters. It starts with k initial centroids, assigns each point to its nearest centroid, recomputes each centroid as the mean of its assigned points, and repeats until assignments stop changing. The number of clusters k must be chosen in advance; the elbow method and the silhouette score are common ways to choose it. K-means assumes roughly spherical clusters of similar size and is sensitive to feature scaling, so features are usually standardised first.

Hierarchical clustering builds a tree of clusters called a dendrogram. Agglomerative clustering starts with every point as its own cluster and repeatedly merges the two closest clusters. DBSCAN is a density-based method that groups points in dense regions and labels points in sparse regions as noise; it does not require k and can find clusters of arbitrary shape.

Principal Component Analysis (PCA) is a linear dimensionality reduction technique. It finds orthogonal directions, called principal components, that capture the maximum variance in the data. The first principal component captures the most variance, the second captures the most remaining variance while being orthogonal to the first, and so on. PCA is computed from the eigenvectors of the covariance matrix or via singular value decomposition. The explained variance ratio tells how much information each component retains.

t-SNE and UMAP are non-linear techniques mainly used to visualise high-dimensional data in two or three dimensions. They preserve local neighbourhoods well but distances between far-apart clusters in their plots should not be interpreted literally.
