#!/bin/bash
set -e  # exit on error

# Ensure conda commands are available in this script
# This works across Linux, macOS, and Windows Git Bash
source "$(conda info --base)/etc/profile.d/conda.sh"

# Print the current active conda environment (before activation)
echo "Before activation, active conda environment: $(conda info --envs | grep '*' | awk '{print $1}')"

# Create the environment and install python 3.10
conda create --name mycroft python=3.10 -y

# Activate the environment
conda activate mycroft

# Check if the environment was activated successfully
if [ "$CONDA_DEFAULT_ENV" != "mycroft" ]; then
    echo "Error: Failed to activate the 'mycroft' environment. Exiting..."
    exit 1
fi

# Print the environment after activation
echo "After activation, active conda environment: $CONDA_DEFAULT_ENV"

# Install required packages with conda
conda install pandas -y
conda install pyyaml -y
conda install matplotlib -y

# Install torch with pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# Continue conda installs
conda install -c conda-forge dotmap -y
conda install scikit-learn -y
conda install -c conda-forge datasets -y
conda install -c conda-forge numba -y
conda install -c conda-forge h5py -y

# Install other pip packages
pip install sentence-transformers
pip install timm==0.9.10

# Print installed packages
echo "Packages installed in the environment:"
conda list

echo "Package installation complete"
