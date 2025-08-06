# DeepFake Video Detection

A real-time deep learning application for detecting deepfake videos using a custom neural network model built with PyTorch and Streamlit.

## 🎯 Overview

This project implements a deep learning-based system for detecting deepfake videos. The application uses a custom neural network architecture that combines ResNeXt-50 with LSTM layers to analyze video frames and classify them as either real or fake.

## 🚀 Features

- **Real-time Video Analysis**: Upload and analyze video files (MP4, AVI, MOV)
- **Face Detection**: Automatically detects and crops faces from video frames
- **Deep Learning Model**: Uses a pre-trained ResNeXt-50 + LSTM architecture
- **Confidence Scoring**: Provides prediction confidence percentages
- **Web Interface**: User-friendly Streamlit web application
- **GPU/CPU Support**: Compatible with both CPU and GPU inference

## 🏗️ Architecture

### Model Architecture
- **Backbone**: ResNeXt-50 (pre-trained on ImageNet)
- **Temporal Modeling**: LSTM layers for sequence analysis
- **Classification**: Fully connected layers with dropout
- **Output**: Binary classification (Real/Fake) with confidence scores

### Key Components
- **Frame Extraction**: Extracts frames from uploaded videos
- **Face Detection**: Uses `face_recognition` library to detect and crop faces
- **Preprocessing**: Normalizes frames to 112x112 pixels with ImageNet statistics
- **Sequence Processing**: Processes 20-frame sequences through the model

## 📁 Project Structure

```
DeepFakeVideoDetection/
├── app.py              # Main Streamlit application
├── model/
│   └── df_model.pt     # Pre-trained model weights (216MB)
├── uploads/            # Directory for uploaded videos
└── README.md          # This file
```

## 🛠️ Installation

### Prerequisites
- Python 3.7+
- CUDA (optional, for GPU acceleration)

### Dependencies

Create a `requirements.txt` file with the following dependencies:

```txt
streamlit>=1.28.0
torch>=1.13.0
torchvision>=0.14.0
numpy>=1.21.0
opencv-python>=4.6.0
face-recognition>=1.3.0
Pillow>=9.0.0
```

### Installation Steps

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd DeepFakeVideoDetection
   ```

2. **Create a virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Download the model** (if not included):
   - The pre-trained model `df_model.pt` should be placed in the `model/` directory
   - Model size: ~216MB

## 🚀 Usage

### Running the Application

1. **Start the Streamlit app**:
   ```bash
   streamlit run app.py
   ```

2. **Access the web interface**:
   - Open your browser and navigate to `http://localhost:8501`
   - The application will load automatically

### Using the Application

1. **Upload a Video**:
   - Click "Browse files" to upload a video
   - Supported formats: MP4, AVI, MOV
   - The video will be displayed in the interface

2. **Analysis**:
   - The system automatically processes the video
   - Face detection and cropping is performed
   - Frames are analyzed through the deep learning model

3. **Results**:
   - **Prediction**: Shows "REAL" or "FAKE"
   - **Confidence**: Displays confidence percentage
   - Results appear below the video player

## 🔧 Technical Details

### Model Specifications
- **Input**: 20-frame video sequences
- **Frame Size**: 112x112 pixels (RGB)
- **Face Detection**: Automatic cropping of detected faces
- **Normalization**: ImageNet mean/std values
- **Architecture**: ResNeXt-50 + LSTM + Classification layers

### Processing Pipeline
1. **Video Upload**: File validation and temporary storage
2. **Frame Extraction**: OpenCV-based frame reading
3. **Face Detection**: `face_recognition` library for face localization
4. **Preprocessing**: Resize, normalize, and tensor conversion
5. **Model Inference**: Forward pass through the neural network
6. **Post-processing**: Softmax activation and confidence calculation

### Performance Considerations
- **Memory Usage**: Model requires ~216MB for weights
- **Processing Time**: Depends on video length and hardware
- **GPU Acceleration**: Automatic if CUDA is available
- **Face Detection**: May take time for videos with many faces

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **ResNeXt-50**: Pre-trained backbone from torchvision
- **Face Recognition**: Face detection capabilities
- **Streamlit**: Web application framework
- **PyTorch**: Deep learning framework

## ⚠️ Disclaimer

This tool is for educational and research purposes. The accuracy of deepfake detection may vary depending on the quality and type of deepfake videos. Always use this tool responsibly and in conjunction with other verification methods.

## 📞 Support

For questions, issues, or contributions, please:
- Open an issue on GitHub
- Contact the development team
- Check the documentation for common solutions

---

**Note**: This application requires the pre-trained model file (`df_model.pt`) to function properly. Ensure the model file is present in the `model/` directory before running the application. 