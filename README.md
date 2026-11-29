# AIEMG
AIEMG is an MCTS-based (Monte Carlo Tree Search) molecular design framework that combines Pareto optimization with activity cliff detection and intrinsic-extrinsic reward mechanisms for de novo drug design.


---

## (i) Computational Environment

### Hardware Requirements
- **CPU**: Multi-core processor recommended for parallel docking
- **GPU**: NVIDIA GPU with CUDA 11.x support (optional, for faster training)
- **Memory**: 16GB RAM minimum, 32GB recommended
- **Storage**: 10GB free space for datasets and outputs

### Software Versions
| Component | Version | Notes |
|-----------|---------|-------|
| Python | 3.7 | Tested on 3.7.x |
| TensorFlow | 2.9.1 | Deep learning framework |
| Keras | 2.9.0 | Neural network API |
| RDKit | 2022.09.5 | Molecular chemistry toolkit |
| AutoDock Vina | 1.2.7 | Molecular docking |
| Open Babel | 2.9.1 | File format conversion |
| pygmo | 2.9 | Hypervolume calculation |
| NumPy | 1.21.5 | Numerical computing |
| Pandas | 1.2.4 | Data manipulation |

---

## (ii) Installation and Setup

### Step 1: Create Environment
```bash
# Using conda
conda create -n AIEMG python=3.7
conda activate AIEMG

### Step 2: Install Python Dependencies
```bash
# Clone the repository
git clone https://github.com/your-repo/AIEMG.git
cd AIEMG

### Step 3: Install RDKit (via conda, recommended)
```bash
conda install -c rdkit rdkit
```

### Step 4: Install TensorFlow with GPU Support
```bash
pip install tensorflow==2.9.1
# For GPU acceleration:
pip install tensorflow-gpu==2.9.1
```
# Install core dependencies
pip install -r requirements.txt
```

### Step 5: Verify Installation
```bash
python -c "import rdkit; import tensorflow; import pygmo; print('All dependencies OK')"
```
## Add vina and openbabel to the system PATH:


---

## (v) Pretrained Model

## training

In this instance, the generator will not be retrained or replaced. Should retraining be required:

~~~powershell
python /AIEMG_single_target/train_RNN/train_RNN.py --output-dir model_training_new
~~~

### Loading the Pretrained GRU Molecular Generator
```
model/model_AIEMG.h5
model/model.json
```

### For details on the generation of single- and dual-target molecules, as well as their usage and expected results, please refer to the respective subfolders. These are the 'AIEMG_single_target' and 'AIEMG_dual_target' folders.

### The main figures and tables in the article, together with their corresponding data, can be found in the 'Tables_and_pictures' folder.


---

## License

This package is distributed under the **GPL License**. See `LICENSE` for details.

---

