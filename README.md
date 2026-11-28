# Realistic Face Generation from Text Descriptions Using Fully Trained GANs

A deep learning desktop application that generates realistic human face images from natural language text descriptions by jointly training a **Bidirectional LSTM (Bi-LSTM)** text encoder and a **Generative Adversarial Network (GAN)** image decoder.

---

## Overview
Generating accurate human faces from text descriptions has high-impact applications in public safety and forensic investigation—such as automating suspect sketch creation from eyewitness accounts. Unlike traditional approaches that train the text encoder and image generator separately, this system trains both components together on paired face images and descriptions from the **CelebA / Face2Text** dataset to preserve facial identity and semantic alignment.

## Key Features & Results
* **End-to-End Desktop GUI:** Built with Tkinter to handle dataset loading, GAN training, and text-to-face generation in three steps.
* **Joint Text-Image Architecture:** Combines TF-IDF vectorization and a **Bi-LSTM** text encoder with a **DCGAN** (Generator & Discriminator) trained on `32×32×3` RGB face representations.
* **Dataset:** Trained and evaluated on **3,608 paired CelebA face images and JSONL text descriptions** (`raw_2.0.jsonl`).
* **Evaluation Metrics:**
  * Achieved an **FID score of 42.62** and an **FSD score of 1.118**.
  * Sample inference (`"woman with white skin and blue eyes and blonde hair"`) achieved a cosine similarity prediction score of **0.758**.

## Tech Stack
* **Language:** Python 3.7
* **Deep Learning:** TensorFlow 1.14.0, Keras 2.3.1 (GAN, Bi-LSTM)
* **NLP & ML:** Scikit-learn (`TfidfVectorizer`), NumPy, Pandas
* **Computer Vision & Visualization:** OpenCV (`opencv-python`), Matplotlib
* **GUI:** Tkinter

## Screenshots / Demo
*(Upload your unzipped screenshots into an `assets/` folder and update the filenames below, or paste your video link here)*
https://github.com/user-attachments/assets/3c357513-4ace-492b-94aa-c5ed35924a42

| Application Interface | Generated Face Output |
| :---: | :---: |
| ![Home UI](assets/home_ui.png) | ![Generated Output](assets/generated_face.png) |

## Project Structure
```text
Text-to-Face-using-GAN/
├── assets/                  # UI screenshots, architecture & flow diagrams
├── data/                    # Sample raw_2.0.jsonl (link to full CelebA dataset)
├── model/                   # Saved model weights (.h5), TF-IDF vectorizer (gitignored if >100MB)
├── Main.py                  # Main Tkinter GUI, GAN + Bi-LSTM training & inference
├── requirements.txt         # Python dependencies
└── README.md
```

## Getting Started

1. **Clone the repository**
   ```bash
   git clone [https://github.com/Vanitelu/Text-to-Face-using-GAN.git](https://github.com/Vanitelu/Text-to-Face-using-GAN.git)
   cd Text-to-Face-using-GAN
   ```

2. **Create a Python 3.7 virtual environment & install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Prepare the Dataset**
   * Download the [CelebA Dataset](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) and place images in `Dataset/img_align_celeba/`.
   * Ensure `raw_2.0.jsonl` (Face2Text descriptions) is in the project root directory.

4. **Run the Application**
   ```bash
   python Main.py
   ```

5. **Usage Workflow**
   1. Click **Upload CelebA Dataset** and select your `Dataset` folder.
   2. Click **Generate Fully Trained GAN Model** to load or train the GAN.
   3. Enter a facial description (e.g., *"woman with white skin and blue eyes and blonde hair"*) and click **Generate Image from Text**.

## Future Enhancements
* Integrate transformer-based encoders (**BERT / GPT**) for richer semantic understanding.
* Upgrade the generator to **StyleGAN / Progressive GAN** for higher-resolution outputs.
* Support multi-output diversity, pose/expression control, and real-time inference.

## Author
**Vani Telu**  
[Portfolio](https://vanitelu.github.io/Portfolio/) | [LinkedIn](https://www.linkedin.com/in/vanitelu/) | [GitHub](https://github.com/Vanitelu)
````[cite: 1, 2, 7, 9, 28, 31, 49, 51, 52, 53, 54, 55, 58]
