import kagglehub

# Download the latest version of the dataset
path = kagglehub.dataset_download(
    "mwahyuadin/dataset-of-fertile-and-infertile-chicken-eggs"
)

print("Path to dataset files:", path)
