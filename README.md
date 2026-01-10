---
title: DeBlurred
emoji: 🚀
colorFrom: gray
colorTo: pink
sdk: gradio
sdk_version: 5.28.0
app_file: app.py
pinned: false
short_description: This project is part of the coursework for the Image Process
---


# Image Deblurring using Fine-Tuned Restormer

This project is part of the coursework for the *Image Processing and Computer Vision* class. It implements an image deblurring system using a fine-tuned **Restormer** model, which is known for its transformer-based architecture tailored to image restoration tasks.

The web application is built using **Gradio** to allow users to upload a blurry image and receive a deblurred version as output.

---

## 🚀 Features

- Transformer-based Restormer model
- Supports any RGB blurry image
- Simple drag-and-drop interface via Gradio
- Fast inference on CPU

---

## 🧠 Model

The underlying model is **Restormer**, fine-tuned on a motion blur dataset. It is capable of restoring fine details and textures from degraded images.

- Architecture: Restormer
- Framework: PyTorch
- File: `restormer_finetuned.pth`

---

## 🛠️ How to Use (on Hugging Face Spaces)

1. Upload a blurry image in `.png`, `.jpg`, or `.jpeg` format.
2. The model will automatically process and return a deblurred image.
3. View side-by-side comparison of input vs output.

---

## 📁 Project Structure

| File                      | Description                                |
|---------------------------|--------------------------------------------|
| `app.py`                  | Gradio frontend for model inference        |
| `restormer_arch.py`       | Definition of the Restormer architecture   |
| `restormer_finetuned.pth` | Fine-tuned model weights                 |
| `requirements.txt`        | List of Python dependencies                |
| `README.md`               | Project overview and usage instructions    |

---

## 📚 Course Information

- **Course:** Image Processing and Computer Vision  
- **Semester:** 2 
- **Instructor:** Dr. Deepak Kumar Singh  
- **Institution:** Indian Institute of Information Technology, Lucknow 

---

## ✏️ Credits

- Based on the [Restormer](https://github.com/swz30/Restormer) architecture
- Fine-tuned and deployed as part of the course project by Abhijit Bhalekar [MCS24003], Saurabh Kumar Prajapati[MCS24004], Vaibhav Agrawal[MCS24007]

---
