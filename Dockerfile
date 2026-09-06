# Reproduce the paper's tables, figures and PDF from the shipped results/ in one container.
#
#     docker build -t mpinsde .
#     docker run --rm mpinsde                      # = bash reproduce.sh (about 4 min on 2 cores)
#     docker run --rm -v "$PWD/paper:/app/paper" mpinsde   # keep the regenerated paper/ on the host
#
# CPU only. TeX Live is installed for the PDF; build with --build-arg WITH_TEX=0 to skip it
# (reproduce.sh then regenerates the artefacts and skips the PDF).
FROM python:3.12-slim

ARG WITH_TEX=1
RUN apt-get update && apt-get install -y --no-install-recommends git \
    && if [ "$WITH_TEX" = "1" ]; then apt-get install -y --no-install-recommends \
         latexmk texlive-latex-base texlive-latex-recommended texlive-latex-extra \
         texlive-fonts-recommended texlive-pictures poppler-utils; fi \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# Dependencies first so source edits do not invalidate the (large) install layer.
COPY requirements-lock.txt pyproject.toml ./
RUN python -m venv .venv \
    && .venv/bin/pip install --no-cache-dir torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu \
    && .venv/bin/pip install --no-cache-dir -r requirements-lock.txt

COPY . .
RUN .venv/bin/pip install --no-cache-dir -e . --no-deps

ENV OMP_NUM_THREADS=2
CMD ["bash", "reproduce.sh"]
