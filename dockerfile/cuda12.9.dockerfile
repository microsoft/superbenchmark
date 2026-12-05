FROM nvcr.io/nvidia/pytorch:25.05-py3

# OS:
#   - Ubuntu: 24.04
#   - OpenMPI: 4.1.7+
#   - Docker Client: 29.10.1 (client only)
# NVIDIA:
#   - CUDA: 12.9.0.43
#   - cuDNN: 9.10.1.3
#   - cuBLAS: 12.9.0.13
#   - NCCL: v2.26.5
#   - TransformerEngine: v2.3
#   - torch: 2.8.0a0+5228986c39
# Mellanox:
#   - MOFED_VERSION; 5.4-rdmacore39.0
#   - HPC-X: v2.23
# Intel:
#   - mlc: v3.13

LABEL maintainer="SuperBench"

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    autoconf \
    automake \
    bc \
    build-essential \
    curl \
    dmidecode \
    ffmpeg \
    git \
    iproute2 \
    jq \
    libaio-dev \
    libavcodec-dev \
    libavformat-dev \
    libavutil-dev \
    libboost-program-options-dev \
    libcap2 \
    libcurl4-openssl-dev \
    libnuma-dev \
    libpci-dev \
    libswresample-dev \
    libncurses-dev \
    libtool \
    lshw \
    python3-mpi4py \
    net-tools \
    nlohmann-json3-dev \
    openssh-client \
    openssh-server \
    pciutils \
    sudo \
    util-linux \
    vim \
    wget \
    rsync \
    && \
    apt-get autoremove && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/* /tmp/*

# Install CMake 3.30.4 for nvbench compatibility
RUN apt-get update && \
    apt-get remove -y cmake cmake-data && \
    apt-get autoremove -y && \
    cd /tmp && \
    ARCH=$(uname -m) && \
    case ${ARCH} in \
        "aarch64"|"arm64") CMAKE_ARCH="aarch64"; CMAKE_SHA256="510537b32f8ae82100a2eb25e422575477e994a033754d3c8091ca66698bca29" ;; \
        "x86_64") CMAKE_ARCH="x86_64"; CMAKE_SHA256="c959e6d15714f798424960cd296632634f3ef57c2712559a7945170f0bcad205" ;; \
        *) echo "Unsupported architecture: ${ARCH}"; exit 1 ;; \
    esac && \
    echo "Detected architecture: ${ARCH}, using CMAKE_ARCH: ${CMAKE_ARCH}" && \
    wget -q https://github.com/Kitware/CMake/releases/download/v3.30.4/cmake-3.30.4-linux-${CMAKE_ARCH}.tar.gz && \
    echo "${CMAKE_SHA256}  cmake-3.30.4-linux-${CMAKE_ARCH}.tar.gz" | sha256sum -c - && \
    tar -xzf cmake-3.30.4-linux-${CMAKE_ARCH}.tar.gz && \
    mv cmake-3.30.4-linux-${CMAKE_ARCH} /opt/cmake && \
    ln -sf /opt/cmake/bin/* /usr/local/bin/ && \
    rm -rf cmake-3.30.4-linux-${CMAKE_ARCH}* && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*


ARG NUM_MAKE_JOBS=
ARG TARGETPLATFORM
ARG TARGETARCH

# Install the Docker CLI client only (go1.27.4) and remove unused base-image Go binaries.
ENV DOCKER_VERSION=29.10.1 \
    PIP_NO_CACHE_DIR=1
RUN TARGETARCH_HW=$(uname -m) && \
    case "${TARGETARCH_HW}" in \
        aarch64) DOCKER_SHA256="866fd254309313bf714eb8116f8ea058ada51401d2d183e7670b00bef2f2d941" ;; \
        x86_64) DOCKER_SHA256="27f08878ebbe062e4cf32f2b7c14f7a40b0fb93b92570fcd750c75de77a2fcaa" ;; \
        *) echo "Unsupported architecture: ${TARGETARCH_HW}" >&2; exit 1 ;; \
    esac && \
    cd /tmp && \
    wget -q "https://download.docker.com/linux/static/stable/${TARGETARCH_HW}/docker-cli_${DOCKER_VERSION}.tgz" -O docker-cli.tgz && \
    echo "${DOCKER_SHA256}  docker-cli.tgz" | sha256sum -c - && \
    tar --extract --file docker-cli.tgz --strip-components 1 --directory /usr/local/bin/ bin/docker && \
    rm -f docker-cli.tgz \
        /usr/local/cuda*/NsightSystems-cli-*/target-*/plugins/efa_metrics/nic_sampler \
        /opt/nvidia/nsight-systems/*/target-*/plugins/efa_metrics/nic_sampler && \
    if python3 -m pip show wandb >/dev/null 2>&1; then python3 -m pip uninstall -y wandb; fi

# Update system config
RUN mkdir -p /root/.ssh && \
    touch /root/.ssh/authorized_keys && \
    mkdir -p /var/run/sshd && \
    sed -i "s/[# ]*PermitRootLogin prohibit-password/PermitRootLogin yes/" /etc/ssh/sshd_config && \
    sed -i "s/[# ]*PermitUserEnvironment no/PermitUserEnvironment yes/" /etc/ssh/sshd_config && \
    sed -i "s/[# ]*Port.*/Port 22/" /etc/ssh/sshd_config && \
    echo "* soft nofile 1048576\n* hard nofile 1048576" >> /etc/security/limits.conf && \
    echo "root soft nofile 1048576\nroot hard nofile 1048576" >> /etc/security/limits.conf

# Install OFED
ENV OFED_VERSION=24.10-1.1.4.0
RUN TARGETARCH_HW=$(uname -m) && \
    cd /tmp && \
    wget -q https://content.mellanox.com/ofed/MLNX_OFED-${OFED_VERSION}/MLNX_OFED_LINUX-${OFED_VERSION}-ubuntu24.04-${TARGETARCH_HW}.tgz && \
    tar xzf MLNX_OFED_LINUX-${OFED_VERSION}-ubuntu24.04-${TARGETARCH_HW}.tgz && \
    MLNX_OFED_LINUX-${OFED_VERSION}-ubuntu24.04-${TARGETARCH_HW}/mlnxofedinstall --user-space-only --without-fw-update --without-ucx-cuda --force --all && \
    rm -rf /tmp/MLNX_OFED_LINUX-${OFED_VERSION}*

# Install HPC-X
ENV HPCX_VERSION=v2.23
RUN TARGETARCH_HW=$(uname -m) && \
    cd /opt && \
    rm -rf hpcx && \
    wget https://content.mellanox.com/hpc/hpc-x/${HPCX_VERSION}/hpcx-${HPCX_VERSION}-gcc-doca_ofed-ubuntu24.04-cuda12-${TARGETARCH_HW}.tbz -O hpcx.tbz && \
    tar xf hpcx.tbz && \
    mv hpcx-${HPCX_VERSION}-gcc-doca_ofed-ubuntu24.04-cuda12-${TARGETARCH_HW} hpcx && \
    rm hpcx.tbz

# Installs specific to amd64 platform
RUN if [ "$TARGETARCH" = "amd64" ]; then \
    # Install Intel MLC
    cd /tmp && \
    wget -q https://downloadmirror.intel.com/926327/mlc_v3.13.tgz -O mlc.tgz && \
    echo "a8537e8ff3fad626d75a383fabc224ccc4cc98a0111c9989f7fb26b639f12019  mlc.tgz" | sha256sum -c - && \
    tar xzf mlc.tgz Linux/mlc && \
    install -m 755 ./Linux/mlc /usr/local/bin/ && \
    rm -rf ./Linux mlc.tgz && \
    # Install AOCC compiler
    wget https://download.amd.com/developer/eula/aocc-compiler/aocc-compiler-4.0.0_1_amd64.deb && \
    apt install -y ./aocc-compiler-4.0.0_1_amd64.deb && \
    rm -rf aocc-compiler-4.0.0_1_amd64.deb && \
    # Install AMD BLIS
    wget https://download.amd.com/developer/eula/blis/blis-4-0/aocl-blis-linux-aocc-4.0.tar.gz && \
    tar xzf aocl-blis-linux-aocc-4.0.tar.gz && \
    mv amd-blis /opt/AMD && \
    rm -rf aocl-blis-linux-aocc-4.0.tar.gz; \
    else \
    echo "Skipping Intel MLC, AOCC and AMD Bliss installations for non-amd64 architecture: $TARGETARCH"; \
    fi

# Install NCCL 2.26.3
RUN cd /tmp && \
    git clone -b v2.26.3-1 https://github.com/NVIDIA/nccl.git && \
    cd nccl && \
    make -j ${NUM_MAKE_JOBS} src.build \
    NVCC_GENCODE="-gencode=arch=compute_100,code=sm_100 \
    -gencode=arch=compute_90,code=sm_90 \
    -gencode=arch=compute_80,code=sm_80" && \
    make install && \
    rm -rf /tmp/nccl

# Install UCX with multi-threading support
ENV UCX_VERSION=1.18.0
RUN cd /tmp && \
    wget https://github.com/openucx/ucx/releases/download/v${UCX_VERSION}-rc1/ucx-${UCX_VERSION}.tar.gz && \
    tar xzf ucx-${UCX_VERSION}.tar.gz && \
    cd ucx-${UCX_VERSION} && \
    ./contrib/configure-release-mt --prefix=/usr/local && \
    make -j ${NUM_MAKE_JOBS} && \
    make install && \
    cd / && \
    rm -rf /tmp/ucx-${UCX_VERSION}*

ENV PATH="${PATH}" \
    LD_LIBRARY_PATH="/usr/local/lib:/usr/local/mpi/lib:${LD_LIBRARY_PATH}" \
    SB_HOME=/opt/superbench \
    SB_MICRO_PATH=/opt/superbench \
    ANSIBLE_DEPRECATION_WARNINGS=FALSE \
    ANSIBLE_COLLECTIONS_PATH=/usr/share/ansible/collections

RUN echo PATH="$PATH" > /etc/environment && \
    echo LD_LIBRARY_PATH="$LD_LIBRARY_PATH" >> /etc/environment && \
    echo SB_MICRO_PATH="$SB_MICRO_PATH" >> /etc/environment && \
    echo "source /opt/hpcx/hpcx-init.sh && hpcx_load" | tee -a /etc/bash.bashrc >> /etc/profile.d/10-hpcx.sh

# Add config files
ADD dockerfile/etc /opt/microsoft/

WORKDIR ${SB_HOME}

ADD third_party third_party
RUN make -C third_party cuda_with_msccl

ADD . .
RUN python3 -m pip install --upgrade setuptools==78.1.0 && \
    python3 -m pip install --no-cache-dir .[nvworker] && \
    make cppbuild && \
    make postinstall && \
    rm -rf .git
