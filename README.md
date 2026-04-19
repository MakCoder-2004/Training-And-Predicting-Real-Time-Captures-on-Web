# Real-Time Web Image Classifier

A browser-based machine learning application that uses your webcam to train and predict custom image categories in real-time. Built entirely with vanilla JavaScript, HTML, CSS, and **TensorFlow.js**.

## 🌟 Features

- **Real-Time Data Collection**: Capture image samples directly from your webcam.
- **Dynamic Categories**: Create custom, on-the-fly labels for different objects, gestures, or faces.
- **In-Browser Transfer Learning**: Leverages a pre-trained MobileNet model and trains a custom classification head on top of it, completely client-side.
- **Live Predictions**: See the neural network classify your webcam feed in real-time.
- **Model Export**: Download the trained model weights and topology to use later.
- **Dark Sci-Fi UI**: A polished, responsive, and futuristic interface.

## 🚀 How to Use (The 3 Phases)

### Phase 1: Video & Data Collection
1. **Grant Camera Access**: When you open the app, allow your browser to use your webcam.
2. **Add Categories**: Type a label (e.g., "Rock", "Paper", "Scissors" or "Subject A", "Subject B") and click **+ Add**.
3. **Capture Samples**: Click **Capture [Name]** to take a burst of 35 images for that category. Make sure to move the object slightly to capture different angles and lighting. *Note: You must collect at least 35 samples for every category before training.*

### Phase 2: Train Network
Once you have enough samples for your categories, click **Train Network**. The app will use TensorFlow.js to optimize the model. You can monitor the loss decreasing in your browser's developer console.

### Phase 3: Predict & Export
1. **Predict**: Click **Predict** to start the continuous classification loop. The app will output what it thinks it sees based on your trained categories.
2. **Stop**: Halt the prediction loop to save resources.
3. **Export**: Click **Export** to download your custom trained model (`my_model.json` and `.weights.bin` files).

## 🛠️ Technology Stack

- **HTML5 & CSS3**: Custom responsive styling with CSS Grid, Flexbox, and Animations.
- **Vanilla JavaScript (ES6)**: Logic, DOM manipulation, and asynchronous operations.
- **TensorFlow.js**: 
  - `mobilenet_v1` for feature extraction (base model).
  - Custom `tf.sequential` dense layers for categorization.
  - Adam Optimizer for training.

## 💻 Running the Project Locally

Because browsers restrict webcam access (getUserMedia) on local `file://` protocols for security reasons, it is highly recommended to run this project through a local web server.

1. Clone or download the repository.
2. Open the project folder in your code editor (e.g., VS Code).
3. Use an extension like **Live Server** to spin up a local development server.
4. The app will launch in your browser at `http://127.0.0.1:5500`.

## 📜 License

This project is open-source and available under the MIT License. Feel free to use, modify, and build upon it!