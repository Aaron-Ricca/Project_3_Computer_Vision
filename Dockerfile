FROM nvcr.io/nvidia/pytorch:25.03-py3

ARG DOCKER_USER=appuser
ARG DOCKER_UID=1000
ARG DOCKER_GID=1000

ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /workspace
ENV PYTHONPATH=/workspace/src

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    git \
    vim \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/requirements.txt
RUN pip3 install --no-cache-dir -r /tmp/requirements.txt

RUN groupadd -o --gid ${DOCKER_GID} ${DOCKER_USER} && \
    useradd -o --uid ${DOCKER_UID} --gid ${DOCKER_GID} -m ${DOCKER_USER}

COPY . /workspace
RUN chown -R ${DOCKER_USER}:${DOCKER_USER} /workspace

USER ${DOCKER_USER}

CMD ["python", "-m", "training.train_cnn"]
