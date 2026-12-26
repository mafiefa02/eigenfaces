import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import urllib.request
import zipfile

# Configuration Constants
NUM_SUBJECTS = 6
TRAIN_SIZE_PER_SUBJECT = 4
TEST_SIZE_PER_SUBJECT = 4
K_VALUES = [12, 24]
IMAGE_HEIGHT = 112
IMAGE_WIDTH = 92

DATASET_URL = "https://www.cl.cam.ac.uk/research/dtg/attarchive/pub/data/att_faces.zip"
DATASET_DIR = "datasets"
ZIP_FILE_NAME = "att_faces.zip"
IMAGES_DIR = "reports/images"

def download_and_extract_dataset():
    """Downloads and extracts the dataset if the datasets directory does not exist."""
    if not os.path.exists(DATASET_DIR):
        print(f"'{DATASET_DIR}' directory not found. Downloading dataset...")
        urllib.request.urlretrieve(DATASET_URL, ZIP_FILE_NAME)
        with zipfile.ZipFile(ZIP_FILE_NAME, 'r') as zip_ref:
            zip_ref.extractall(DATASET_DIR)
        os.remove(ZIP_FILE_NAME)
        print("Dataset downloaded and extracted successfully.")
    else:
        print(f"'{DATASET_DIR}' directory already exists. Skipping download.")

def load_images(path):
    """Loads PGM images from the specified path and extracts labels."""
    images = []
    labels = []
    for subdir, dirs, files in os.walk(path):
        # Disk order differs between computers and would change the train/test split.
        for file in sorted(files, key=lambda name: (len(name), name)):
            if file.endswith(".pgm"):
                img_path = os.path.join(subdir, file)
                img = Image.open(img_path)
                images.append(np.array(img).flatten())
                labels.append(int(os.path.basename(subdir).replace("s", "")))
    return np.array(images), np.array(labels)

def split_data(images, labels, train_size, test_size):
    """Splits the dataset into training and testing sets per subject."""
    train_images, test_images = [], []
    train_labels, test_labels = [], []
    for label in np.unique(labels):
        label_indices = np.where(labels == label)[0]
        train_indices = label_indices[:train_size]
        test_indices = label_indices[train_size:train_size + test_size]
        train_images.extend(images[train_indices])
        test_images.extend(images[test_indices])
        train_labels.extend(labels[train_indices])
        test_labels.extend(labels[test_indices])
    return np.array(train_images), np.array(train_labels), np.array(test_images), np.array(test_labels)

def nearest_neighbor(projections, test_projection):
    """Finds the nearest neighbor in the projection space."""
    distances = np.linalg.norm(projections - test_projection, axis=1)
    return np.argmin(distances)

def main():
    """Main function to perform Eigenfaces recognition and reconstruction."""
    download_and_extract_dataset()
    os.makedirs(IMAGES_DIR, exist_ok=True)
    images, labels = load_images(DATASET_DIR)

    # Filter subjects based on configuration
    subjects_to_use = list(range(1, NUM_SUBJECTS + 1))
    indices_to_use = [i for i, label in enumerate(labels) if label in subjects_to_use]
    images = images[indices_to_use]
    labels = labels[indices_to_use]

    train_images, train_labels, test_images, test_labels = split_data(images, labels, TRAIN_SIZE_PER_SUBJECT, TEST_SIZE_PER_SUBJECT)

    mean_face = np.mean(train_images, axis=0)
    centered_data = train_images - mean_face

    U, S, Vt = np.linalg.svd(centered_data.T, full_matrices=False)

    for k in K_VALUES:
        Uk = U[:, :k]
        train_projections = np.dot(centered_data, Uk)

        centered_test_data = test_images - mean_face
        test_projections = np.dot(centered_test_data, Uk)

        correct = 0
        for i, test_projection in enumerate(test_projections):
            predicted_index = nearest_neighbor(train_projections, test_projection)
            if train_labels[predicted_index] == test_labels[i]:
                correct += 1

        accuracy = correct / len(test_labels)
        print(f"Accuracy for k={k}: {accuracy:.2f}")

    # Reconstruct one test image for each k
    test_image_index = 0
    for k in K_VALUES:
        Uk = U[:, :k]
        centered_test_image = test_images[test_image_index] - mean_face
        test_projection = np.dot(centered_test_image, Uk)
        reconstructed_centered_image = np.dot(test_projection, Uk.T)
        reconstructed_image = reconstructed_centered_image + mean_face

        fig, axes = plt.subplots(1, 2)
        axes[0].imshow(test_images[test_image_index].reshape(IMAGE_HEIGHT, IMAGE_WIDTH), cmap='gray')
        axes[0].set_title("Original")
        axes[1].imshow(reconstructed_image.reshape(IMAGE_HEIGHT, IMAGE_WIDTH), cmap='gray')
        axes[1].set_title(f"Reconstructed (k={k})")
        for ax in axes:
            ax.axis("off")
        plt.savefig(f"{IMAGES_DIR}/reconstruction_k{k}.png")

    # Visualize the first 6 eigenfaces
    fig, axes = plt.subplots(2, 3, figsize=(10, 6))
    for i, ax in enumerate(axes.flat):
        ax.imshow(U[:, i].reshape(IMAGE_HEIGHT, IMAGE_WIDTH), cmap='gray')
        ax.set_title(f"Eigenface {i+1}")
        ax.axis("off")
    plt.savefig(f"{IMAGES_DIR}/eigenfaces.png")


if __name__ == "__main__":
    main()
