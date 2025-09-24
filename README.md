# YOLOv8 Egg Sexing

This project provides a **YOLOv8-based pipeline** to classify chicken eggs as **fertile** or **infertile**. It automatically prepares the dataset, generates YOLO labels, and trains a YOLOv8-nano model for CPU usage.

## Features

- Fully automatic dataset preparation from a Kaggle egg dataset.  
- Recursive scanning of images in nested folders.  
- Automatic train/validation split.  
- YOLOv8 label file generation.  
- CPU-friendly YOLOv8-nano training.  
- Saved trained model ready for inference.  

## Dataset

The project uses the **Dataset of Fertile and Infertile Chicken Eggs** from Kaggle:

[Kaggle Dataset Link](https://www.kaggle.com/datasets/mwahyuadin/dataset-of-fertile-and-infertile-chicken-eggs)

**Note:** Images should be named containing `fertile` or `infertile` for automatic labeling.

## Installation

1. Clone or download the repository.  
2. Create a Python virtual environment (recommended):

```bash
python -m venv venv
venv\Scripts\activate   # Windows
source venv/bin/activate  # Linux / Mac
Install dependencies:

bash
Copy code
pip install -r requirements.txt
Usage
Download the Kaggle dataset:

python
Copy code
import kagglehub
path = kagglehub.dataset_download("mwahyuadin/dataset-of-fertile-and-infertile-chicken-eggs")
print("Dataset path:", path)
Update all_images_dir in the script to point to the downloaded folder.

Run the training script:

bash
Copy code
python ovo_eggsexing.py
Trains YOLOv8-nano on CPU.

Saves the trained model as egg_sexing_yolov8n.pt in yolo_dataset.

Folder Structure
kotlin
Copy code
eggsexing/
├─ ovo_eggsexing.py
├─ yolo_dataset/
│  ├─ images/
│  │  ├─ train/
│  │  └─ val/
│  └─ labels/
│     ├─ train/
│     └─ val/
├─ requirements.txt
└─ README.md
Inference
Once trained, you can perform predictions using YOLOv8:

python
Copy code
from ultralytics import YOLO
model = YOLO("yolo_dataset/egg_sexing_yolov8n.pt")
results = model.predict("path_to_new_egg_image.jpg")
results.show()
Notes
CPU training is slower than GPU. Reduce batch size if needed.

Ensure image filenames include fertile or infertile for automatic labeling.

Adjust epochs for better accuracy depending on dataset size.