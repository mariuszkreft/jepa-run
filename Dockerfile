FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    MUJOCO_GL=egl \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl ca-certificates build-essential pkg-config \
    libegl1 libgl1 libglib2.0-0 libosmesa6 libglvnd0 libgles2 libglew2.2 libglfw3 \
    libegl-dev libgl-dev libx11-dev libxext-dev \
 && rm -rf /var/lib/apt/lists/*

RUN python -c "import torch, torchvision; print('torch', torch.__version__, 'torchvision', torchvision.__version__)"

RUN pip install --no-cache-dir \
    "numpy==1.26.4" \
    "mujoco==2.3.7" \
    "robosuite==1.4.0" \
    "bddl==1.0.1" \
    easydict future cloudpickle "gym==0.25.2" "robomimic==0.2.0" \
    "h5py>=3.10" einops Pillow matplotlib \
    huggingface_hub "timm>=1.0.20" "transformers>=4.48.0"

RUN pip install --no-cache-dir --no-deps git+https://github.com/Lifelong-Robot-Learning/LIBERO.git

RUN git clone --depth 1 https://github.com/vanwayplus/open_solved_jepa.git /opt/open_solved_jepa \
 && git clone --depth 1 https://github.com/zju3dv/SADL.git /opt/open_solved_jepa/third_party/SADL

COPY fetch_data.py /opt/jepa/fetch_data.py
WORKDIR /work