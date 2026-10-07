# ── DocuShield AI — Lambda Container Image ────────────────────────────────
# Base: AWS Lambda Python 3.12 (ECR public)
FROM public.ecr.aws/lambda/python:3.12

# Install system dependencies for OpenCV, PDF processing, and Tesseract OCR
RUN dnf update -y && \
    dnf install -y \
        gcc \
        gcc-c++ \
        make \
        freetype-devel \
        poppler-utils \
        libgomp \
        mesa-libGL \
        glib2 \
    && rpm --import https://dl.fedoraproject.org/pub/epel/RPM-GPG-KEY-EPEL-9 \
    && rpm -ivh --nodeps https://dl.fedoraproject.org/pub/epel/epel-release-latest-9.noarch.rpm \
    && printf '[crb]\nname=CRB\nbaseurl=https://dl.rockylinux.org/pub/rocky/9/CRB/x86_64/os/\nenabled=1\ngpgcheck=0\n' \
       > /etc/yum.repos.d/crb.repo \
    && dnf install -y \
        tesseract \
        tesseract-langpack-eng \
    && dnf clean all

# Set working directory to Lambda task root
WORKDIR ${LAMBDA_TASK_ROOT}

# Copy requirements first (layer-cache friendly)
COPY requirements-lambda.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements-lambda.txt

# Copy application source
COPY api/          ./api/
COPY core/         ./core/
COPY detectors/    ./detectors/
COPY services/     ./services/
COPY utils/        ./utils/
COPY models/       ./models/
COPY lambda_handler.py .
COPY __init__.py   .

# Lambda handler entry point
CMD [ "lambda_handler.lambda_handler" ]
