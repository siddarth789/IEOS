# ROMEO-EO: Intelligent Edge AI System for Satellite Image Analysis and Adaptive Data Transmission

## Project Overview

ROMEO-EO is a software prototype that demonstrates how Edge AI techniques can be used for intelligent satellite image analysis and bandwidth-aware data transmission.

The system processes large RGB satellite or aerial images by dividing them into smaller tiles. It uses deep learning models to identify important land and water-related events, including fire and flood-related regions, and applies a rule-based decision engine to determine which image tiles should receive priority during a simulated bandwidth-constrained transmission process.

The objective is to reduce unnecessary data transmission while prioritizing potentially important environmental events.

**Important:** This project is a software simulation and prototype. It does not run on a physical satellite, connect to an actual ground station, or perform real satellite downlink transmission. Bandwidth and transmission decisions are simulated.

## Key Features

| Feature | Description |
|---|---|
| Multi-class classification | Identifies Fire, Flood, Water, Cloud, and Land |
| Image tiling | Divides large scenes into smaller image tiles |
| Deep learning models | Uses a MobileNetV2 classifier and U-Net segmentation model |
| Water segmentation | Generates masks and estimates the segmented water area |
| Decision engine | Assigns transmission priorities based on classification results |
| Adaptive compression | Uses JPEG encoding to reduce image size |
| Bandwidth simulation | Simulates tile selection under a limited transmission budget |
| Performance evaluation | Includes classification metrics, robustness tests, and policy evaluation |
| Visualization | Displays predictions, segmentation masks, and decision results |
| Dashboard | Provides an interactive Streamlit interface |

## System Architecture

```text
              Input Satellite / Aerial Image
                          |
                          v
                 Image Preprocessing
                          |
                          v
                  Image Tiling
                          |
                          v
               MobileNetV2 Classifier
                          |
                          v
                 Class Probabilities
                          |
                          v
                  Decision Engine
                          |
           +--------------+--------------+
           |              |              |
           v              v              v
      SEND_PRIORITY     COMPRESS        IGNORE
           |              |              |
           +--------------+--------------+
                          |
                          v
              U-Net Water Segmentation
              (Selected Relevant Tiles)
                          |
                          v
                Segmentation Mask
                          |
                          v
                Adaptive Compression
                          |
                          v
              Simulated Bandwidth Budget
                          |
                          v
              Selected Tiles for Sending
                          |
                          v
                 Results and Dashboard
```

## Technology Stack

- **Programming Language:** Python
- **Deep Learning:** TensorFlow / Keras
- **Classification:** MobileNetV2
- **Segmentation:** U-Net
- **Image Processing:** OpenCV
- **Numerical Processing:** NumPy
- **Evaluation:** Scikit-learn, Matplotlib
- **Dashboard:** Streamlit
- **Testing:** Pytest
- **Model Export:** TensorFlow Lite

## Project Structure

```text
romeo_eo/
│
├── app.py
├── README.md
├── requirements.txt
│
├── eo/
│   ├── config.py
│   ├── data.py
│   ├── decision.py
│   ├── models.py
│   └── pipeline.py
│
├── outputs/
│   ├── satellite_cls.keras
│   ├── water_unet.keras
│   ├── cls_meta.json
│   ├── seg_meta.json
│   └── demo_inputs/
│
├── results/
│   ├── REPORT.md
│   ├── results.json
│   └── evaluation figures
│
├── tests/
│   ├── test_decision.py
│   └── test_pipeline.py
│
├── train_cls.py
├── train_seg.py
├── evaluate.py
├── export_edge.py
├── run_pipeline.py
├── gradcam.py
└── make_synthetic.py
```

The training datasets and backup folders are not included in the GitHub repository. The trained model files and selected evaluation outputs are included.

## How the System Works

### 1. Image Preprocessing

The input image is loaded and prepared using OpenCV. The preprocessing pipeline handles image resizing, normalization, and tile generation.

Large images are divided into smaller tiles so that each region can be processed independently.

### 2. Image Classification

A MobileNetV2-based classification model predicts one of five classes:

- Fire
- Flood
- Water
- Cloud
- Land

The model produces class probabilities that are passed to the decision engine.

### 3. Water Segmentation

A U-Net-based segmentation model generates a mask for selected relevant image tiles.

The mask can be used to estimate the segmented water area as a proportion of the image region.

The segmentation output depends on the training data and should not automatically be interpreted as a verified flood boundary.

### 4. Intelligent Decision Engine

The decision engine uses classification results and predefined rules to assign actions.

| Decision | Purpose |
|---|---|
| SEND_PRIORITY | Prioritize potentially important disaster-related imagery |
| SEND | Select an image tile for transmission |
| COMPRESS | Retain a tile at reduced image quality |
| IGNORE | Exclude a low-priority tile from the simulated transmission |

These decisions are software-based rules, not commands sent to an actual satellite.

### 5. Adaptive Compression and Transmission Simulation

The system uses image encoding to calculate the resulting data size and applies a simulated bandwidth budget to select image tiles.

This demonstrates how important imagery can receive higher priority when the available transmission capacity is limited.

The simulation does not measure actual satellite communication bandwidth or radio transmission energy.

### 6. Dashboard and Visualization

The Streamlit dashboard provides an interface for examining image predictions, class probabilities, segmentation outputs, decision results, and transmission-related information.

## Installation and Execution

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd romeo_eo
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the dashboard

```bash
streamlit run app.py
```

### Other Project Commands

```bash
python train_cls.py
python train_seg.py
python evaluate.py
python export_edge.py
python gradcam.py some_image.jpg
python run_pipeline.py big_scene.jpg --budget-kb 400
```

Training commands require the appropriate datasets and directory structure. Model evaluation and inference require the corresponding trained models.

## Evaluation and Testing

The project includes scripts and outputs for:

- Classification performance evaluation
- Confusion matrix analysis
- Training and validation curves
- Segmentation performance analysis
- Per-image segmentation metrics
- Robustness and threshold analysis
- Decision policy evaluation
- Simulated transmission budget analysis
- Unit tests for decision and pipeline functionality

Run the available tests using:

```bash
python -m pytest tests
```

Refer to the `results/` and `outputs/` directories for the generated evaluation reports and diagnostic visualizations.

## Limitations

The following limitations are important when interpreting the results:

1. **Software prototype:** The system has not been deployed on an actual satellite or physical Edge AI hardware.
2. **Simulated transmission:** Bandwidth-constrained tile selection and transmission are simulated.
3. **RGB imagery:** The current pipeline uses RGB imagery rather than multispectral, hyperspectral, or SAR data.
4. **Dataset limitations:** Model performance depends on the quality, diversity, and labeling accuracy of the training data.
5. **Fire imagery:** Ground-level fire photographs in the training data may introduce a domain mismatch when predicting satellite imagery.
6. **Hardware performance:** Execution time measured on a computer does not represent satellite onboard processing latency.
7. **Generalization:** Results on one dataset do not guarantee reliable performance across different geographical regions, seasons, and satellite sensors.

## Future Enhancements

- Deployment and benchmarking on actual Edge AI hardware.
- Integration of multispectral and SAR satellite imagery.
- Improved flood segmentation using diverse flood-specific datasets and masks.
- More robust disaster detection across different geographical regions.
- Energy consumption measurement on physical hardware.
- Realistic communication-channel and downlink simulation.
- Integration with actual satellite data sources and ground-station infrastructure.

## Conclusion

ROMEO-EO demonstrates an integrated software approach to satellite image analysis using deep learning, image segmentation, intelligent decision-making, adaptive compression, and simulated bandwidth-aware data selection.

By combining classification and segmentation with a rule-based prioritization mechanism, the prototype explores how intelligent processing can help reduce unnecessary image data transmission while prioritizing potentially important environmental events.
