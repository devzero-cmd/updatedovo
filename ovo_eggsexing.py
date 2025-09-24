import os
import shutil
from sklearn.model_selection import train_test_split
from ultralytics import YOLO

all_images_dir = r"C:\Users\LLED\.cache\kagglehub\datasets\mwahyuadin\dataset-of-fertile-and-infertile-chicken-eggs\versions\1"
dataset_dir = r"C:\Users\LLED\Documents\eggsexing\yolo_dataset"

train_img_dir = os.path.join(dataset_dir, "images/train")
val_img_dir = os.path.join(dataset_dir, "images/val")
train_label_dir = os.path.join(dataset_dir, "labels/train")
val_label_dir = os.path.join(dataset_dir, "labels/val")

for d in [train_img_dir, val_img_dir, train_label_dir, val_label_dir]:
    os.makedirs(d, exist_ok=True)

images = []
for root, dirs, files in os.walk(all_images_dir):
    for f in files:
        if f.lower().endswith((".jpg", ".png")):
            images.append(os.path.join(root, f))

if len(images) == 0:
    raise ValueError(f"No images found in {all_images_dir}")

labels = [
    "fertile" if "fertile" in os.path.basename(img).lower() else "infertile"
    for img in images
]

train_imgs, val_imgs, train_labels, val_labels = train_test_split(
    images, labels, test_size=0.2, random_state=42, stratify=labels
)

class_map = {"infertile": 0, "fertile": 1}


def create_yolo_labels(img_list, lbl_list, img_dest, lbl_dest):
    for img_path, lbl in zip(img_list, lbl_list):
        shutil.copy(img_path, os.path.join(img_dest, os.path.basename(img_path)))
        label_file = os.path.join(
            lbl_dest, os.path.basename(img_path).rsplit(".", 1)[0] + ".txt"
        )
        with open(label_file, "w") as f:
            f.write(f"{class_map[lbl]} 0.5 0.5 1.0 1.0\n")


create_yolo_labels(train_imgs, train_labels, train_img_dir, train_label_dir)
create_yolo_labels(val_imgs, val_labels, val_img_dir, val_label_dir)

data_yaml = f"""
train: {train_img_dir}
val: {val_img_dir}
nc: 2
names: ['infertile','fertile']
"""

yaml_path = os.path.join(dataset_dir, "data.yaml")
with open(yaml_path, "w") as f:
    f.write(data_yaml)

model = YOLO("yolov8n.pt")
model.train(data=yaml_path, epochs=50, imgsz=224, batch=8)
model.save(os.path.join(dataset_dir, "egg_sexing_yolov8n.pt"))

print("YOLO model trained and saved!")
