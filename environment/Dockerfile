# NGC PyTorch base: CUDA, NCCL, Transformer Engine, Apex preinstalled.
# Change NGC_TAG and MEGATRON_REF together: check the Megatron-LM release notes
# for the container version each release was tested against.
ARG NGC_TAG=25.04-py3
FROM nvcr.io/nvidia/pytorch:${NGC_TAG}

ARG MEGATRON_REF=core_r0.12.0
RUN git clone https://github.com/NVIDIA/Megatron-LM.git /opt/Megatron-LM \
 && cd /opt/Megatron-LM \
 && git checkout ${MEGATRON_REF} \
 && pip install --no-cache-dir --no-deps -e .

# pretrain_gpt.py and tools/preprocess_data.py live in the repo root.
ENV PYTHONPATH=/opt/Megatron-LM:${PYTHONPATH}
WORKDIR /opt/Megatron-LM
