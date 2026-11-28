FROM ogarcia/archlinux:latest

WORKDIR /app

RUN pacman -Syu --noconfirm && \
    pacman -S --noconfirm --needed \
        python \
        python-pip \
        git \
        mesa \
        libglvnd \
        libegl \
        libgles \
        glib2 \
        && pacman -Scc --noconfirm

COPY requirements.txt /app/

RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --upgrade pip --break-system-packages && \
    python -m pip install --break-system-packages \
        torch torchvision torchaudio \
        --index-url https://download.pytorch.org/whl/cpu && \
    python -m pip install --break-system-packages -r requirements.txt && \
    python -m pip list | grep -E 'torch|nvidia|triton|onnxruntime' && \
    echo "Installation verified"

COPY . /app

CMD ["fastapi", "run", "main.py", "--proxy-headers", "--host", "0.0.0.0", "--port", "8000"]