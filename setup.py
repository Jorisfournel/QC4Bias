"""
Backward-compatible setup.py for older Python / pip versions.

    pip install -e .                 # core uniquement
    pip install -e ".[tf]"           # core + TensorFlow GPU (tensorflow[and-cuda])
    pip install -e ".[pytorch]"      # core + PyTorch + SMP 0.5 + timm
    pip install -e ".[medsam]"       # core + PyTorch + segment-anything
                                     #   puis: wget -O Weights/medsam_vit_b.pth \\
                                     #     https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
    pip install -e ".[dinov2]"       # core + PyTorch + timm (poids DINOv2 auto via HuggingFace)
    pip install -e ".[all]"          # tout
"""

from setuptools import setup, find_packages

setup(
    name="qc4bias",
    version="0.1.0",
    description="Quality Control for Bias detection and mitigation in cardiac MRI segmentation",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.18",
        "pandas>=0.25",
        "opencv-python>=4.1",
        "matplotlib>=3.1",
        "scipy>=1.4",
        "scikit-image>=0.17",
        "natsort>=6.0",
        "imgaug>=0.4",
        "medpy>=0.4",
        "tqdm>=4.46",
        "Pillow>=6.1",
        "plotly>=4.14",
        "kaleido",
        "nibabel>=3.1",
        "SimpleITK>=2.0",
        "scikit-learn",
        "nibabel",
    ],
    extras_require={
        # TensorFlow + support GPU (CUDA via nvidia wheels)
        "tf": [
            "tensorflow[and-cuda]>=2.12",
        ],
        # PyTorch + SMP 0.5 (timm inclus comme dépendance de SMP)
        "pytorch": [
            "torch>=2.0",
            "torchvision>=0.15",
            "segmentation-models-pytorch>=0.5",
            "timm>=0.9",
        ],
        # MedSAM : PyTorch + segment-anything
        # Poids à télécharger manuellement :
        #   wget -O Weights/medsam_vit_b.pth
        #     https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
        "medsam": [
            "torch>=2.0",
            "torchvision>=0.15",
            "segment-anything",
        ],
        # DINOv2 via timm (poids téléchargés automatiquement depuis HuggingFace)
        "dinov2": [
            "torch>=2.0",
            "torchvision>=0.15",
            "timm>=0.9",
        ],
        # Tout
        "all": [
            "tensorflow[and-cuda]>=2.12",
            "torch>=2.0",
            "torchvision>=0.15",
            "segmentation-models-pytorch>=0.5",
            "timm>=0.9",
            "segment-anything",
        ],
        # nnU-Net v2 : planification d'architecture et preprocessing
        # Requiert torch (installer via le extra "pytorch" en premier)
        "nnunet": [
            "nnunetv2",
        ],
        "dev": [
            "pytest",
            "flake8",
        ],
    },
)
