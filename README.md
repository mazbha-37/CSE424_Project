# Smart Road Safety System: Motorcycle Rider & Helmet Detection Using YOLOv8

> **CSE424: Pattern Recognition** — BRAC University  
> **Author:** Mazbha Ul Haque (ID: 22101514)

---

## Overview

This project implements a real-time **Smart Road Safety System** that detects motorcycle riders and determines whether they are wearing helmets using the **YOLOv8 object detection model**. The system is designed to enhance traffic enforcement and road safety by automatically identifying helmetless riders from traffic camera feeds.

---

## Problem Statement

Motorcycle accidents are a leading cause of road fatalities, particularly in South and Southeast Asia. A significant portion of these fatalities involve riders not wearing helmets. Manual enforcement is labor-intensive and inconsistent. This project addresses the problem by building an automated detection pipeline that can:

- Detect motorcycle riders in real-time video/image feeds
- Classify whether each rider is wearing a helmet
- Output annotated frames with bounding boxes and confidence scores

---

## Methodology

| Stage                         | Description                                                                           |
| ----------------------------- | ------------------------------------------------------------------------------------- |
| **Data Collection**           | Curated dataset of annotated motorcycle rider images with helmet/no-helmet labels     |
| **Exploratory Data Analysis** | Statistical analysis of class distributions, image dimensions, and annotation quality |
| **Model Training**            | Fine-tuned YOLOv8 on the custom dataset with optimized hyperparameters                |
| **Evaluation**                | Assessed performance using Precision, Recall, mAP\@0.5, and mAP\@0.5:0.95             |
| **Prediction & Testing**      | Ran inference on unseen test images and real-world traffic scenes                     |

---

## Project Structure

```
CSE424_Project/
├── Dataset/                  # Training and validation image data with annotations
├── EDA Reports/              # Exploratory Data Analysis reports and visualizations
├── Ipynb Files/              # Jupyter notebooks for training, evaluation, and EDA
├── Models/                   # Trained YOLOv8 model weights (.pt files)
├── Prediction Tests/         # Test images and prediction output samples
├── Presentation Slides/      # Final project presentation
└── README.md
```

---

## Tech Stack

- **Model:** YOLOv8 (Ultralytics)
- **Language:** Python 3.x
- **Libraries:** PyTorch, OpenCV, Matplotlib, Pandas, NumPy, Ultralytics
- **Environment:** Jupyter Notebook / Google Colab
- **Annotation Format:** YOLO format (`.txt` label files)

---

## Key Results

- The model successfully detects **motorcycle riders** and classifies **helmet usage** with high confidence scores (0.79–0.92 as shown in test outputs).
- Bounding boxes clearly distinguish between `driver` and `helmet` classes.
- The system performs well under varied real-world traffic conditions including occlusion and multiple riders per frame.

---

## How to Run

1. **Clone the repository**

   ```bash
   git clone https://github.com/mazbha-37/CSE424_Project.git
   cd CSE424_Project
   ```

2. **Install dependencies**

   ```bash
   pip install ultralytics opencv-python matplotlib pandas
   ```

3. **Run inference**

   ```python
   from ultralytics import YOLO

   model = YOLO("Models/best.pt")
   results = model.predict(source="Prediction Tests/", save=True, conf=0.5)
   ```

4. **Open the notebooks** in `Ipynb Files/` to explore training, EDA, and evaluation steps.

---

## Course Information

|                |                             |
| -------------- | --------------------------- |
| **Course**     | CSE424: Pattern Recognition |
| **University** | BRAC University             |
| **Student**    | Mazbha Ul Haque             |
| **Student ID** | 22101514                    |

---

## License

This project is developed for academic purposes as part of the CSE424 coursework at BRAC University.
