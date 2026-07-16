FROM python:3.12-slim

ARG PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    JUPYTER_CONFIG_DIR=/home/jupyter/.jupyter \
    JUPYTER_DATA_DIR=/home/jupyter/.local/share/jupyter \
    JUPYTER_RUNTIME_DIR=/tmp/jupyter-runtime

WORKDIR /workspace

COPY requirements-base.txt /tmp/requirements-base.txt
RUN python -m pip install --index-url "$PIP_INDEX_URL" \
        --retries 10 --timeout 60 -r /tmp/requirements-base.txt

RUN python -m pip install --index-url https://download.pytorch.org/whl/cpu \
        --extra-index-url "$PIP_INDEX_URL" --retries 10 --timeout 60 \
        torch==2.9.1+cpu torchvision==0.24.1

RUN useradd --create-home --uid 1000 jupyter \
    && mkdir -p /tmp/matplotlib /tmp/jupyter-runtime \
    && chown -R jupyter:jupyter /home/jupyter /tmp/matplotlib /tmp/jupyter-runtime

USER jupyter

EXPOSE 8888

CMD ["sh", "-c", "exec jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --ServerApp.root_dir=/workspace --IdentityProvider.token=\"${JUPYTER_TOKEN:-phase2-local}\""]
