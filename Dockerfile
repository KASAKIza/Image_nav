# Build only the runtime. Bind the source and the LFS assets at launch.
ARG BASE_IMAGE=ubuntu:22.04
FROM ${BASE_IMAGE}
ENV LANG=C.UTF-8 LC_ALL=C.UTF-8 PYTHONUNBUFFERED=1 \
    MUJOCO_GL=osmesa GS_NAV_PYTHON=/opt/venv/bin/python GS_NAV_CUDA_HOME=/opt/cuda
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    ca-certificates python3 python3-venv python3-dev python3-tk build-essential ninja-build cmake \
    libosmesa6 libgl1 libglib2.0-0 libgomp1 xvfb xauth x11vnc novnc python3-websockify \
    openbox xdotool wmctrl x11-utils fonts-dejavu-core fonts-wqy-microhei \
    && rm -rf /var/lib/apt/lists/*
COPY requirements-repro.txt /tmp/
RUN python3 -m venv /opt/venv \
    && grep -v '^gsplat' /tmp/requirements-repro.txt > /tmp/go2-runtime.txt \
    && /opt/venv/bin/python -m pip install --no-cache-dir -r /tmp/go2-runtime.txt
COPY scripts/install_cuda.py /opt/go2-toolkit/scripts/
RUN python3 /opt/go2-toolkit/scripts/install_cuda.py \
    && ln -s /opt/go2-toolkit/.cuda /opt/cuda && /opt/cuda/bin/nvcc --version
COPY docker/novnc-index.html /usr/share/novnc/index.html
COPY docker/display.sh /opt/go2-display.sh
WORKDIR /workspace/go2_gs_image_nav
EXPOSE 6080
ENTRYPOINT ["/bin/bash", "/opt/go2-display.sh"]
