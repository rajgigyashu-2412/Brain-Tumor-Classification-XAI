# 🧠 Brain Tumor MRI Classifier with Explainable AI

**Classify brain MRI slices into four tumor types and see *why* the model decided, entirely in your browser.**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Vercel-000000?logo=vercel&logoColor=white)](https://brain-tumor-classification-xai.vercel.app)
[![Model](https://img.shields.io/badge/Model-Hugging%20Face-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/rajgigyashu12/brain-tumor-resnet50-onnx)
![PyTorch](https://img.shields.io/badge/PyTorch-ResNet50-EE4C2C?logo=pytorch&logoColor=white)
![ONNX Runtime Web](https://img.shields.io/badge/ONNX%20Runtime-Web-005CED?logo=onnx&logoColor=white)
![React](https://img.shields.io/badge/React-Vite-61DAFB?logo=react&logoColor=black)
![Test accuracy](https://img.shields.io/badge/Test%20accuracy-95.06%25-2ea44f)

🔗 **Live demo:** https://brain-tumor-classification-xai.vercel.app

<!-- Add a screenshot of the live site at docs/screenshot.png -->
![Screenshot of the web app](docs/screenshot.png)

> ⚠️ **Research demonstration only.** This tool is not a medical device and must not be used for diagnosis or treatment decisions.

---

## Table of contents

- [Overview](#overview)
- [Features](#features)
- [How it works](#how-it-works)
- [Model](#model)
- [Explainability](#explainability)
- [Key technical decisions](#key-technical-decisions)
- [Tech stack](#tech-stack)
- [Project structure](#project-structure)
- [Run locally](#run-locally)
- [Deploy your own copy](#deploy-your-own-copy)
- [Reproduce the model](#reproduce-the-model)
- [Limitations](#limitations)
- [Future work](#future-work)
- [Acknowledgements](#acknowledgements)
- [Author](#author)

---

## Overview

This project takes a deep-learning model from training to a free, public web app:

1. A **ResNet50** is fine-tuned on brain MRI slices to recognise **glioma, meningioma, pituitary tumor and no tumor**.
2. Its decisions are explained with **Grad-CAM, Integrated Gradients, GradientSHAP and Occlusion** (Captum).
3. The model is exported to **ONNX** with Grad-CAM built into the graph.
4. A **React** website runs the model **in the visitor's browser** with ONNX Runtime Web, so no server is needed and **the image never leaves the user's device**.

## Features

- 📤 Drag-and-drop upload of a brain MRI slice (JPG or PNG)
- 🏷️ Predicted tumor type with probabilities for all four classes
- 🔥 Grad-CAM heatmap showing which regions drove the prediction
- 🔒 Private by design: inference runs locally in the browser; nothing is uploaded
- ⚡ Model downloads once with a progress bar, then loads instantly from the browser cache
- 🚫 Colour images (photos, drawings, screenshots) are rejected before the model runs
- ⚠️ Low-confidence warning when the top class is below 60%
- 📱 Responsive layout for desktop and mobile

## How it works

```mermaid
flowchart LR
    subgraph Training["Training (Kaggle GPU)"]
        A[Brain Tumor MRI Dataset] --> B[ResNet50 fine-tuning<br/>PyTorch]
        B --> C[XAI analysis<br/>Captum]
        B --> D[Export to ONNX<br/>+ built-in Grad-CAM]
    end
    D --> E[(Hugging Face<br/>model repository)]
    subgraph Browser["User's browser"]
        F[React app<br/>served by Vercel] --> G[ONNX Runtime Web<br/>WebAssembly]
        E -- "downloaded once, then cached" --> G
        H[MRI image] --> F
        G --> I[Prediction +<br/>Grad-CAM heatmap]
    end
```

1. The website (static files) is served by **Vercel**, rebuilt automatically on every push to `main`.
2. On first use, the browser downloads the ONNX model (~94 MB) from **Hugging Face** and stores it with the Cache API.
3. The image is resized to 224 × 224 and normalised exactly as during training.
4. **ONNX Runtime Web** runs the model and returns class probabilities and Grad-CAM maps.
5. The Grad-CAM map for the predicted class is upsampled, coloured and blended over the image.

## Model

| | |
| --- | --- |
| Architecture | ResNet50 (ImageNet-pretrained), head replaced with `Dropout(0.5) → Linear(2048 → 4)` |
| Input | 224 × 224 RGB, ImageNet mean/std normalisation |
| Classes | Glioma, Meningioma, No tumor, Pituitary |
| Dataset | [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) (Figshare + SARTAJ + Br35H) |
| Split | 5,600 training / 1,600 test images (1,400 / 400 per class) |
| Training | Two-stage fine-tuning: (1) new head only, backbone frozen; (2) all layers, lower learning rate for the backbone (1e-5) than the head (1e-4) |
| **Test accuracy** | **95.06%** on 1,600 held-out images |
| Format | ONNX (opset 17), 94 MB |

Glioma is the hardest class; most errors are gliomas predicted as meningioma or no tumor. Full per-class metrics and confusion matrices are in the training notebook.

## Explainability

| Method | What it shows | Where it runs |
| --- | --- | --- |
| **Grad-CAM** | Coarse map of the regions in the last convolutional block that drove the prediction | Website (live) and notebook |
| Integrated Gradients | Pixel-level attribution relative to a black baseline | Notebook |
| GradientSHAP | Pixel-level attribution averaged over noisy baselines | Notebook |
| Occlusion | Drop in the score when each image patch is hidden | Notebook |

Comparing several methods matters: they do not always agree, and a single heatmap can be misleading.

## Key technical decisions

**1. Run the model in the browser instead of on a server.**
Free hosting for Python model servers (e.g. Gradio Spaces) became paid during the project. Running the model client-side with ONNX Runtime Web made hosting completely free, removed server cold starts, and means medical images never leave the user's device.

**2. Grad-CAM without gradients.**
Browser runtimes perform inference only and cannot compute gradients. In ResNet50, `layer4` is followed only by global average pooling and the linear layer, so the Grad-CAM weight for feature map $k$ and class $c$ is simply the linear-layer weight divided by the map size:

$$\alpha_k^c = \frac{1}{Z}\sum_{i,j}\frac{\partial y^c}{\partial A^k_{ij}} = \frac{w_{c,k}}{Z}
\qquad\Rightarrow\qquad
L^c_{\text{Grad-CAM}} = \mathrm{ReLU}\Big(\sum_k \alpha_k^c A^k\Big) \propto \mathrm{ReLU}\Big(\sum_k w_{c,k} A^k\Big)$$

This product was built into the exported ONNX graph, so the browser gets an exact Grad-CAM map for every class from a single forward pass.

**3. Verified parity between PyTorch and the deployed model.**
The export notebook checks, on test images, that ONNX probabilities match PyTorch (difference below 1e-4) and that the built-in Grad-CAM matches gradient-based Grad-CAM (correlation 1.0000). It also re-measures the accuracy of the exact file that is deployed.

**4. Identical preprocessing in Python and JavaScript.**
`src/api.js` reproduces `Resize((224, 224)) → ToTensor() → Normalize(mean, std)` and the channel-first layout used during training, because a silent mismatch here would degrade accuracy without any error.

**5. Large model, fast repeat visits.**
The 94 MB model is downloaded once with a progress bar and stored with the browser Cache API, so later visits start instantly.

**6. Guarding against non-MRI input.**
A four-class model always picks a class, even for a cartoon. MRI slices are grayscale, so images with more than 5% clearly coloured pixels are rejected before inference.

## Tech stack

| Area | Tools |
| --- | --- |
| Training | Python, PyTorch, torchvision, scikit-learn, Kaggle (GPU) |
| Explainability | Captum (Integrated Gradients, GradientSHAP, Occlusion), Grad-CAM |
| Model export | ONNX, ONNX Runtime (parity checks) |
| Frontend | React 18, Vite, plain CSS |
| In-browser inference | ONNX Runtime Web (WebAssembly) |
| Hosting | Vercel (website), Hugging Face (model file), GitHub (code) |

## Project structure

```
├── index.html          # Page shell; loads ONNX Runtime Web from a CDN
├── public/
│   └── favicon.svg
├── src/
│   ├── main.jsx        # React entry point
│   ├── App.jsx         # UI: upload, results, Grad-CAM view, states
│   ├── App.css         # Styles
│   └── api.js          # Model download + cache, input check, preprocessing,
│                       # inference and Grad-CAM overlay
├── .env.example        # Template for VITE_MODEL_URL
├── package.json
└── vite.config.js
```

## Run locally

Requirements: [Node.js](https://nodejs.org) (LTS).

```bash
git clone https://github.com/rajgigyashu-2412/Brain-Tumor-Classification-XAI.git
cd Brain-Tumor-Classification-XAI
npm install
```

Create a `.env` file (copy `.env.example`) with the address of the ONNX model:

```env
VITE_MODEL_URL=https://huggingface.co/rajgigyashu12/brain-tumor-resnet50-onnx/resolve/main/brain_tumor_resnet50.onnx
```

Start the development server:

```bash
npm run dev
```

Open the printed link (usually http://localhost:5173). Without `VITE_MODEL_URL`, the app runs in **demo mode** with example results.

## Deploy your own copy

1. Fork this repository.
2. Import it into [Vercel](https://vercel.com) (**Add New → Project**). Vercel detects Vite automatically.
3. Add the environment variable `VITE_MODEL_URL` (type: Config) with the model address.
4. Deploy. Every push to `main` redeploys automatically.

## Reproduce the model

The model was trained in a Kaggle notebook (GPU):

1. Fine-tune ResNet50 on the [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) and run the XAI analyses.
2. **Export cell 26:** saves weights only, writes `model_config.json` (class order, normalisation, accuracy) and reference predictions.
3. **Export cell 27:** exports `brain_tumor_resnet50.onnx` with built-in Grad-CAM and runs the parity checks.
4. Upload the `.onnx` file to a public Hugging Face model repository.

<!-- Add the notebook to this repository (e.g. notebooks/) or link its Kaggle page here. -->

## Limitations

- **Not a diagnostic tool.** Trained and tested on one public dataset; accuracy on scans from other hospitals or scanners may be lower.
- **Out-of-distribution input.** The colour check blocks obvious non-MRI images, but a grayscale image of something else still receives a (meaningless) prediction.
- **Grad-CAM is coarse.** It comes from a 7 × 7 feature map and shows where the model looked, not a tumor outline.
- **Single 2D slices.** The model classifies one image at a time, not full 3D MRI volumes.
- **First visit downloads ~94 MB.**

## Future work

- Out-of-distribution detection (a "not an MRI" class or feature-similarity checks)
- Quantised model (FP16/INT8) to reduce the download size
- Integrated Gradients and Occlusion in the browser via WebGPU
- Brain tumor sub-region segmentation (BraTS2020) as a second tool

## Acknowledgements

- Dataset: M. Nickparvar, [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset), Kaggle, compiled from:
  - J. Cheng et al., "Enhanced performance of brain tumor classification via tumor region augmentation and partition," *PLoS ONE*, 2015 ([Figshare dataset](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427))
  - [SARTAJ dataset](https://www.kaggle.com/sartajbhuvaji/brain-tumor-classification-mri) and [Br35H dataset](https://www.kaggle.com/datasets/ahmedhamada0/brain-tumor-detection)
- K. He et al., "Deep Residual Learning for Image Recognition," *CVPR*, 2016
- R. R. Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization," *ICCV*, 2017
- N. Kokhlikyan et al., "Captum: A unified and generic model interpretability library for PyTorch," 2020
- [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/)

## Author

**Gigyashu Raj**, B.Tech Biotechnology, National Institute of Technology Andhra Pradesh
Guide: Dr. Nisha Amarnath Jonniya

GitHub: [@rajgigyashu-2412](https://github.com/rajgigyashu-2412) · Model: [Hugging Face](https://huggingface.co/rajgigyashu12/brain-tumor-resnet50-onnx)

<!-- Add a license (GitHub: Add file → Create new file → name it LICENSE → Choose a license template, e.g. MIT) and mention it here. -->
