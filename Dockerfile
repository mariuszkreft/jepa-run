FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    MUJOCO_GL=egl \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/opt/LIBERO \
    LIBERO_CONFIG_PATH=/work/.libero_cfg

RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl ca-certificates build-essential pkg-config \
    libegl1 libgl1 libglib2.0-0 libosmesa6 libglvnd0 libgles2 libglew2.2 libglfw3 \
    libegl-dev libgl-dev libx11-dev libxext-dev \
 && rm -rf /var/lib/apt/lists/*

RUN python -c "import torch, torchvision; print('torch', torch.__version__, 'torchvision', torchvision.__version__)"

# transformers pinned to 4.x: 5.x requires torch >= 2.6 and pulls an incompatible `kernels` package
RUN pip install --no-cache-dir \
    "numpy==1.26.4" \
    "mujoco==2.3.7" \
    "robosuite==1.4.0" \
    "bddl==1.0.1" \
    easydict future cloudpickle "gym==0.25.2" "robomimic==0.2.0" \
    "h5py>=3.10" einops Pillow matplotlib \
    huggingface_hub "timm>=1.0.20" "transformers==4.55.2" \
    sentencepiece protobuf

# LIBERO source on PYTHONPATH (its pip package installs no importable package)
RUN curl -sL https://codeload.github.com/Lifelong-Robot-Learning/LIBERO/tar.gz/refs/heads/master -o /tmp/libero.tgz \
 && mkdir -p /opt/LIBERO && tar xzf /tmp/libero.tgz -C /opt/LIBERO --strip-components=1 \
 && rm /tmp/libero.tgz

RUN git clone --depth 1 https://github.com/vanwayplus/open_solved_jepa.git /opt/open_solved_jepa \
 && git clone --depth 1 https://github.com/zju3dv/SADL.git /opt/open_solved_jepa/third_party/SADL

COPY fetch_data.py /opt/jepa/fetch_data.py
WORKDIR /work